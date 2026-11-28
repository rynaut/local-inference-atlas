"""Fit Check queue tests (T117a, written first, 20 Nov 2026). Predicted stage only: no weights are downloaded."""
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fitcheck_queue as fq  # noqa: E402

NOW = datetime(2026, 11, 20, 18, 0, tzinfo=timezone.utc)


def sel(rows, now, **kw):
    kw.setdefault("makers", None)   # the older tests check the other filters, with the maker filter off
    return fq.select_candidates(rows, now, **kw)


def m(id, created, params, **kw):
    d = {"id": id, "createdAt": created, "safetensors": {"total": params}, "sha": "a" * 40, "gated": False, "downloads": 10, "likes": 1}
    d.update(kw)
    return d


class Select(unittest.TestCase):
    def test_keeps_recent_small_enough(self):
        out = sel([m("a/ok", "2026-11-18T00:00:00.000Z", 8_000_000_000)], NOW)
        self.assertEqual([x["id"] for x in out], ["a/ok"])

    def test_drops_older_than_7_days(self):
        self.assertEqual(sel([m("a/old", "2026-11-10T00:00:00.000Z", 1_000_000_000)], NOW), [])

    def test_drops_over_14b_and_unknown_size(self):
        rows = [m("a/big", "2026-11-19T00:00:00.000Z", 15_000_000_000), {"id": "a/nosize", "createdAt": "2026-11-19T00:00:00.000Z", "sha": "b" * 40}]
        self.assertEqual(sel(rows, NOW), [])

    def test_boundary_14b_is_kept(self):
        self.assertEqual(len(sel([m("a/b", "2026-11-19T00:00:00.000Z", 14_000_000_000)], NOW)), 1)

    def test_drops_gated_and_missing_sha(self):
        rows = [m("a/gated", "2026-11-19T00:00:00.000Z", 1_000_000_000, gated="auto"), m("a/nosha", "2026-11-19T00:00:00.000Z", 1_000_000_000, sha=None)]
        self.assertEqual(sel(rows, NOW), [])

    def test_drops_adapters_and_gguf_repos_by_name_hint(self):
        rows = [m("a/x-lora", "2026-11-19T00:00:00.000Z", 1_000_000_000), m("a/x-GGUF", "2026-11-19T00:00:00.000Z", 1_000_000_000)]
        self.assertEqual(sel(rows, NOW), [])

    def test_ranked_by_downloads_then_likes_and_capped(self):
        rows = [m("a/%d" % i, "2026-11-19T00:00:00.000Z", 1_000_000_000, downloads=i) for i in range(10)]
        out = sel(rows, NOW, cap=3)
        self.assertEqual([x["id"] for x in out], ["a/9", "a/8", "a/7"])


class OfficialMakers(unittest.TestCase):
    """T129 (21 Nov 2026): only official makers, ranked by downloads. Junk with downloads is still junk."""
    def test_default_keeps_official_drops_others(self):
        rows = [m("Qwen/Qwen3-X", "2026-11-19T00:00:00.000Z", 4_000_000_000, downloads=100),
                m("random-user/qwen-finetune", "2026-11-19T00:00:00.000Z", 4_000_000_000, downloads=9_000_000)]
        out = fq.select_candidates(rows, NOW)
        self.assertEqual([x["id"] for x in out], ["Qwen/Qwen3-X"])

    def test_the_ten_named_makers_are_official(self):
        for org in ("Qwen", "meta-llama", "google", "openai", "deepseek-ai", "zai-org", "ibm-granite", "microsoft", "mistralai", "moonshotai"):
            self.assertIn(org, fq.OFFICIAL_MAKERS)

    def test_maker_match_is_case_exact_on_the_org_segment(self):
        rows = [m("qwen-fake/Qwen3-X", "2026-11-19T00:00:00.000Z", 1_000_000_000), m("Qwen-clone/x", "2026-11-19T00:00:00.000Z", 1_000_000_000)]
        self.assertEqual(fq.select_candidates(rows, NOW), [])

    def test_ranked_by_downloads_and_capped(self):
        rows = [m("Qwen/m%d" % i, "2026-11-19T00:00:00.000Z", 1_000_000_000, downloads=i) for i in range(10)]
        self.assertEqual([x["id"] for x in fq.select_candidates(rows, NOW, cap=2)], ["Qwen/m9", "Qwen/m8"])

    def test_min_downloads_floor(self):
        rows = [m("Qwen/low", "2026-11-19T00:00:00.000Z", 1_000_000_000, downloads=3)]
        self.assertEqual(fq.select_candidates(rows, NOW, min_downloads=100), [])


class Verdict(unittest.TestCase):
    def test_weights_from_params_and_bpw(self):
        self.assertAlmostEqual(fq.weights_mib(8_030_000_000, 4.9), 8_030_000_000 * 4.9 / 8 / 1024 ** 2, places=3)

    def test_clear_fit(self):
        self.assertEqual(fq.verdict(2000.0, 500.0, 6144), "fits")

    def test_clear_exceeds(self):
        self.assertEqual(fq.verdict(5000.0, 3000.0, 6144), "exceeds")

    def test_borderline_band_is_10_percent_of_vram(self):
        self.assertEqual(fq.verdict(5800.0, 500.0, 6144), "borderline")   # 6300 is within 10% above 6144
        self.assertEqual(fq.verdict(5100.0, 500.0, 6144), "borderline")   # 5600 within 10% below 6144 (compute buffer not modelled)
        self.assertEqual(fq.verdict(4900.0, 500.0, 6144), "fits")

    def test_blank_kv_gives_blank_verdict(self):
        self.assertIsNone(fq.verdict(2000.0, None, 6144))

    def test_slug(self):
        self.assertEqual(fq.slug("Org/Model.Name-7B"), "Org__Model.Name-7B")


class Record(unittest.TestCase):
    def test_record_marks_predicted_stage_and_pins_commit(self):
        cfg = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096, "model_type": "llama"}
        rec = fq.build_record(m("a/ok", "2026-11-18T00:00:00.000Z", 8_000_000_000), cfg, "c" * 64, 4.9, NOW)
        self.assertEqual(rec["stage"], "predicted-only")
        self.assertEqual(rec["commit"], "a" * 40)
        self.assertEqual(rec["kv_bytes_per_token_fp16"], 131072)
        self.assertEqual(set(rec["verdicts"]), {"6144", "8192", "12288", "24576"})
        self.assertIn("4k_f16", rec["verdicts"]["6144"])
        self.assertTrue(rec["measured"] is None)
        self.assertIn("estimate", rec["weights_basis"])


if __name__ == "__main__":
    unittest.main()
