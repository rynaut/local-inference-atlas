"""T129 (21 Nov 2026): official releases added to the Atlas with a release date; NEW = released in the last 90 days. Written first."""
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import official_models as om  # noqa: E402

NOW = datetime(2026, 11, 21, 12, 0, tzinfo=timezone.utc)


class IsNew(unittest.TestCase):
    def test_inside_90_days(self):
        self.assertTrue(om.is_new("2026-09-10", NOW))

    def test_exactly_90_days_is_new_and_91_is_not(self):
        self.assertTrue(om.is_new("2026-08-23", NOW))
        self.assertFalse(om.is_new("2026-08-22", NOW))

    def test_old_and_blank_are_not_new(self):
        self.assertFalse(om.is_new("2025-08-04", NOW))
        self.assertFalse(om.is_new(None, NOW))
        self.assertFalse(om.is_new("", NOW))

    def test_future_date_is_not_new(self):
        self.assertFalse(om.is_new("2027-01-01", NOW))


class Helpers(unittest.TestCase):
    def test_release_date_from_created_at(self):
        self.assertEqual(om.release_date("2026-10-17T08:15:00.000Z"), "2026-10-17")
        self.assertIsNone(om.release_date(None))

    def test_merge_keeps_existing_and_adds_new_once(self):
        old = [{"id": "a/x", "released_on": None}]
        new = [{"id": "a/x", "released_on": "2026-01-01"}, {"id": "b/y", "released_on": "2026-02-02"}]
        out = om.merge(old, new)
        self.assertEqual([r["id"] for r in out], ["a/x", "b/y"])
        self.assertEqual(out[0]["released_on"], "2026-01-01")   # a release date fills a blank, never overwrites a value

    def test_merge_does_not_overwrite_existing_date(self):
        out = om.merge([{"id": "a/x", "released_on": "2025-05-05"}], [{"id": "a/x", "released_on": "2026-01-01"}])
        self.assertEqual(out[0]["released_on"], "2025-05-05")

    def test_the_ten_makers_each_have_a_release_listed(self):
        makers = {r.split("/")[0] for r in om.RELEASES}
        for org in ("Qwen", "meta-llama", "google", "openai", "deepseek-ai", "zai-org", "ibm-granite", "microsoft", "mistralai", "moonshotai"):
            self.assertIn(org, makers)


class Cleaning(unittest.TestCase):
    def test_zero_kv_becomes_blank_with_note(self):
        r = om.clean_row({"id": "a/b", "kv_bytes_per_token_fp16": 0, "notes": ""})
        self.assertIsNone(r["kv_bytes_per_token_fp16"])
        self.assertIn("0", r["notes"])

    def test_positive_kv_untouched(self):
        self.assertEqual(om.clean_row({"id": "a/b", "kv_bytes_per_token_fp16": 5, "notes": ""})["kv_bytes_per_token_fp16"], 5)

    def test_moe_needs_more_than_one_expert(self):
        self.assertTrue(om.is_moe({"num_experts": 8}))
        self.assertFalse(om.is_moe({"num_experts": 0}))
        self.assertFalse(om.is_moe({"num_experts": 1}))
        self.assertFalse(om.is_moe({"hidden_size": 4}))


class TableData(unittest.TestCase):
    def test_row_for_table_has_badge_flag_and_params(self):
        r = {"id": "Qwen/Qwen3.8-27B", "kv_bytes_per_token_fp16": 1, "attention": "gqa", "notes": "", "config_url": "u", "license": "apache-2.0",
             "released_on": "2026-09-10", "params_b": 27.78}
        t = om.table_row(r, NOW)
        self.assertTrue(t["new"])
        self.assertEqual(t["rel"], "2026-09-10")
        self.assertEqual(t["fam"], "Qwen")
        self.assertEqual(t["p"], 27.78)
        self.assertEqual(t["b"], 1)

    def test_off_flag_marks_official_makers_only(self):
        base = {"kv_bytes_per_token_fp16": 1, "released_on": "2026-10-01", "params_b": 1.0, "notes": "", "config_url": "u"}
        self.assertTrue(om.table_row({**base, "id": "Qwen/x"}, NOW)["off"])
        self.assertTrue(om.table_row({**base, "id": "ibm-granite/x"}, NOW)["off"])
        self.assertFalse(om.table_row({**base, "id": "NousResearch/x"}, NOW)["off"])
        self.assertFalse(om.table_row({**base, "id": "tencent/x"}, NOW)["off"])

    def test_old_row_is_not_new(self):
        r = {"id": "openai/gpt-oss-20b", "kv_bytes_per_token_fp16": 2, "released_on": "2025-08-04", "params_b": 20.91, "notes": "", "config_url": "u"}
        self.assertFalse(om.table_row(r, NOW)["new"])


if __name__ == "__main__":
    unittest.main()
