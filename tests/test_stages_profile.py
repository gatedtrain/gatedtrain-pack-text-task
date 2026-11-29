import shutil
import tempfile
import unittest
from pathlib import Path

from gatedtrain.ainative.project import create_project
from gatedtrain.ainative.stage import StageContext
from gatedtrain.ainative.trust_stages import SCHEMA_TRAIN_PART
from gatedtrain.errors import Refused

from gatedtrain_pack_text_task.stages import SCHEMA_PROFILE, ProfileData


class ProfileDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        data = self.tmp / "data.jsonl"
        data.write_text("{}\n")
        self.proj = create_project(self.tmp / "proj", goal="g", data=data, pipeline="p.yaml",
                                   budget={"gpu_hours": 0, "llm_usd": 0})

    def ctx(self, rows):
        rec = {"schema": SCHEMA_TRAIN_PART, "schema_version": 1, "n": len(rows), "rows": rows}
        ref = self.proj.write_artifact("intake_seal", "train_part", rec, SCHEMA_TRAIN_PART)
        return StageContext(self.proj, {"train_part": ref}, {}, None, None, stage="profile_data")

    def test_profile_data_counts_and_fits(self):
        rows = [{"input": "x" * n, "label": lab} for n, lab in
                [(10, "billing"), (20, "login"), (30, "login"), (40, "Login"), (50, "other")]]
        stage, ctx = ProfileData(), self.ctx(rows)
        self.assertEqual(stage.name, "task_profile_data")
        prop = stage.plan(ctx)
        self.assertEqual(prop.estimate, {"n": 5})
        self.assertIn("suggested scorer: normalised_match", prop.summary)
        out = stage.run(ctx, {})
        self.assertEqual(out["profile"].schema, SCHEMA_PROFILE)
        p = self.proj.read_artifact(out["profile"])
        self.assertEqual((p["n"], p["n_distinct_labels"]), (5, 4))
        self.assertEqual(p["label_counts_top"], {"login": 2, "Login": 1, "billing": 1, "other": 1})
        self.assertEqual(p["fits"], {"exact_match": 5, "normalised_match": 5, "numeric_match": 0})
        self.assertEqual(p["scorers_all_rows_fit"], ["exact_match", "normalised_match"])
        self.assertEqual(p["suggested_scorer"], "normalised_match")
        self.assertEqual(p["input_chars"], {"min": 10, "max": 50, "p50": 30, "p90": 50, "p99": 50})
        self.assertEqual(stage.check(ctx, out), [])

    def test_numeric_labels_suggest_the_numeric_scorer(self):
        ctx = self.ctx([{"input": f"q{i}", "label": float(i)} for i in range(6)])
        p = self.proj.read_artifact(ProfileData().run(ctx, {})["profile"])
        self.assertEqual((p["suggested_scorer"], p["scorers_all_rows_fit"]), ("numeric_match", ["numeric_match"]))
        self.assertEqual(p["label_counts_top"]["2"], 1)       # canonical JSON writes 2.0 as 2

    def test_mixed_labels_fit_no_single_scorer_but_each_fits_one(self):
        ctx = self.ctx([{"input": "a", "label": "x"}, {"input": "b", "label": 3}])
        p = self.proj.read_artifact(ProfileData().run(ctx, {})["profile"])
        self.assertEqual(p["scorers_all_rows_fit"], [])

    def test_bad_label_refused_by_index_without_echo(self):
        rows = [{"input": "SECRETQ", "label": "ok"}, {"input": "y", "label": "SECRET\nL"}, {"input": "z", "label": ""}]
        ctx = self.ctx(rows)
        with self.assertRaises(Refused) as cm:
            ProfileData().run(ctx, {})
        text = str(cm.exception) + repr(cm.exception.problems)
        self.assertEqual(cm.exception.problems[0].rule, "TASK-1")
        self.assertIn("row indexes from 0: 1, 2", text)
        self.assertNotIn("SECRET", text)
        with self.assertRaises(Refused):
            ProfileData().plan(ctx)

    def test_many_bad_rows_list_at_most_ten_indexes(self):
        ctx = self.ctx([{"input": f"q{i}", "label": ""} for i in range(30)])
        with self.assertRaises(Refused) as cm:
            ProfileData().plan(ctx)
        self.assertIn("30 of 30", str(cm.exception))
        self.assertIn("9, ...", str(cm.exception))
        self.assertNotIn("10,", str(cm.exception))

    def test_empty_or_malformed_train_part_refused(self):
        for rows in ([], [{"input": "", "label": "a"}], [{"label": "a"}], ["x"]):
            with self.subTest(rows=rows), self.assertRaises(Refused):
                ProfileData().plan(self.ctx(rows))


if __name__ == "__main__":
    unittest.main()
