"""Atlas tests (written first, 20 Nov 2026). Run from the repo root:  python -X utf8 -m unittest discover -s tests
The data tests read data/models.json and data/measurements.jsonl; they fail if the build is missing or inconsistent."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_stats as st  # noqa: E402
import fit_table as ft  # noqa: E402


class Stats(unittest.TestCase):
    def test_summary_fields(self):
        s = st.summarize([344.16, 879.18, 1170.66, 1244.46, 1269.76])
        self.assertEqual(s, {"n": 5, "median": 1170.66, "min": 344.16, "max": 1269.76})

    def test_none_and_strings_handled(self):
        s = st.summarize(["127.99", None, 130.97, ""])
        self.assertEqual((s["n"], s["min"], s["max"]), (2, 127.99, 130.97))

    def test_empty_is_blank_not_zero(self):
        self.assertEqual(st.summarize([]), {"n": 0, "median": None, "min": None, "max": None})

    def test_single_run_is_n1(self):
        self.assertEqual(st.summarize([3.5])["n"], 1)


class Prediction(unittest.TestCase):
    def test_kv_mib_f16(self):
        # Qwen2.5-1.5B: 28,672 bytes/token at fp16, 131,072 tokens = 3,584 MiB
        self.assertAlmostEqual(ft.kv_mib(28672, 131072, "f16"), 3584.0)

    def test_kv_mib_q8_0_is_34_over_64(self):
        self.assertAlmostEqual(ft.kv_mib(28672, 131072, "q8_0"), 3584.0 * 34 / 64)

    def test_verdict_fits_and_exceeds(self):
        self.assertEqual(ft.predict(1000.0, 500.0, 6144), "fits")
        self.assertEqual(ft.predict(5000.0, 2000.0, 6144), "exceeds")

    def test_agreement_rules(self):
        self.assertTrue(ft.agrees("fits", "fits"))
        self.assertTrue(ft.agrees("exceeds", "spills"))
        self.assertTrue(ft.agrees("exceeds", "OOM"))
        self.assertFalse(ft.agrees("fits", "spills"))
        self.assertFalse(ft.agrees("exceeds", "fits"))

    def test_blank_when_no_kv_figure(self):
        row = {"model_id": "x", "ctx": 4096, "kv": "f16", "status": "fits", "gguf_file_mib": 1000.0}
        out = ft.table_rows([row], {"x": {"kv_bytes_per_token_fp16": None, "full_attention_upper_bound_bytes_per_token_fp16": None}}, 6144)
        self.assertIsNone(out[0]["predicted"])


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = json.loads((ROOT / "data" / "models.json").read_text(encoding="utf-8"))["models"]
        cls.rows = [json.loads(l) for l in (ROOT / "data" / "measurements.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    def test_at_least_the_original_70_models_with_commit_and_hash(self):
        self.assertGreaterEqual(len(self.models), 70)
        for m in self.models:
            self.assertEqual(len(m["commit"]), 40, m["id"])
            self.assertEqual(len(m["config_sha256"]), 64, m["id"])

    def test_no_row_claims_zero_kv_bytes(self):
        for m in self.models:
            self.assertTrue(m["kv_bytes_per_token_fp16"] is None or m["kv_bytes_per_token_fp16"] > 0, m["id"])

    def test_matrix_has_30_cells(self):
        cells = [r for r in self.rows if r["experiment"] == "matrix-6gb-2026-11-14"]
        self.assertEqual(len(cells), 30)
        self.assertEqual({r["status"] for r in cells}, {"fits", "spills", "OOM"})
        self.assertEqual(sum(r["status"] == "fits" for r in cells), 14)
        self.assertEqual(sum(r["status"] == "spills" for r in cells), 5)
        self.assertEqual(sum(r["status"] == "OOM" for r in cells), 11)

    def test_control_is_n5_per_window_with_published_medians(self):
        ctl = {r["ctx"]: r for r in self.rows if r["experiment"] == "control-spill-2026-11-14"}
        self.assertEqual(set(ctl), {4096, 32768})
        self.assertEqual(ctl[4096]["prompt_tok_s"], {"n": 5, "median": 1170.66, "min": 344.16, "max": 1269.76})
        self.assertEqual(ctl[32768]["prompt_tok_s"], {"n": 5, "median": 127.99, "min": 126.66, "max": 136.03})

    def test_cache_prompt_rows(self):
        c = [r for r in self.rows if r["experiment"] == "cache-prompt-2026-11-20"]
        self.assertEqual(len(c), 4)
        on2 = [r for r in c if r["cache_prompt"] and r["request"] == 2][0]
        self.assertEqual(on2["ttft_s"]["n"], 5)
        self.assertEqual(on2["cache_n"]["median"], 3401)

    def test_every_row_names_runtime_and_hardware_and_log(self):
        for r in self.rows:
            self.assertTrue(r.get("runtime") and r.get("hardware") and r.get("source"), r.get("experiment"))

    def test_no_unmeasured_number_is_zero_filled(self):
        for r in self.rows:
            if r["experiment"] == "matrix-6gb-2026-11-14" and r["status"] == "OOM":
                self.assertTrue(r["prompt_tok_s"]["n"] == 0 and r["prompt_tok_s"]["median"] is None)


if __name__ == "__main__":
    unittest.main()
