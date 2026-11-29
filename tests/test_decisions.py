"""Decision schemas (B1): enumerations only, validated by the stage before anything runs (rule TASK-3)."""

import unittest

from gatedtrain.errors import Refused

from gatedtrain_pack_text_task import decisions
from gatedtrain_pack_text_task.decisions import REQUIRED, Field, describe, validate

SCHEMA = {"method": Field(("grpo", "sft"), REQUIRED), "learning_rate": Field((1e-5, 2e-5), 1e-5),
          "epochs": Field((1, 2, 3), 2)}


def refusal(decision, schema=SCHEMA) -> Refused:
    with unittest.TestCase().assertRaises(Refused) as ctx:
        validate(decision, schema)
    return ctx.exception


class ValidateTest(unittest.TestCase):
    def test_defaults_fill_in_schema_order(self) -> None:
        got = validate({"method": "sft"}, SCHEMA)
        self.assertEqual(list(got.items()), [("method", "sft"), ("learning_rate", 1e-5), ("epochs", 2)])

    def test_a_required_field_is_not_defaulted(self) -> None:
        for decision in (None, {}, {"epochs": 3}):
            exc = refusal(decision)
            self.assertEqual([p.rule for p in exc.problems], ["TASK-3"])
            self.assertIn("method", exc.problems[0].field)

    def test_exact_values_pass(self) -> None:
        got = validate({"method": "grpo", "learning_rate": 2e-5, "epochs": 3}, SCHEMA)
        self.assertEqual(got, {"method": "grpo", "learning_rate": 2e-5, "epochs": 3})

    def test_refused_inputs(self) -> None:
        bad = [{"method": "sft", "extra": 1},                        # an unknown key
               {"method": "SFT"}, {"method": "sft; rm -rf /"}, {"method": ["sft"]}, {"method": None},
               {"method": "sft", "epochs": True},                    # a bool is not 1
               {"method": "sft", "epochs": 1.0},                     # a float is not the int 1
               {"method": "sft", "epochs": "2"}, {"method": "sft", "epochs": 4},
               {"method": "sft", "learning_rate": "1e-5"}, {"method": "sft", "learning_rate": 1},
               {"method": "sft", "learning_rate": float("nan")},
               {"method": "sft", "learning_rate": {"x": 1}},
               {"method": "sft", "metric_confirmed": True},          # trust-stage keys never reach a pack stage
               {"method": "sft", "accept_inconclusive": True},
               "sft", ["method"], 3]
        for decision in bad:
            with self.subTest(decision=decision):
                exc = refusal(decision)
                self.assertTrue(all(p.rule == "TASK-3" for p in exc.problems))

    def test_the_refusal_does_not_echo_a_long_value(self) -> None:
        exc = refusal({"method": "x" * 5000})
        self.assertLess(len(str(exc)), 1500)

    def test_rerun_belongs_to_the_framework_and_is_dropped(self) -> None:
        got = validate({"method": "sft", "rerun": True}, SCHEMA)
        self.assertNotIn("rerun", got)

    def test_empty_schema_accepts_only_nothing(self) -> None:
        self.assertEqual(validate(None, {}), {})
        self.assertEqual(validate({}, {}), {})
        refusal({"a": 1}, {})

    def test_describe_is_canonical_json_clean(self) -> None:
        import json
        doc = describe(SCHEMA)
        self.assertEqual(doc["method"], {"type": "enum", "values": ["grpo", "sft"], "default": None, "required": True})
        self.assertEqual(doc["epochs"], {"type": "enum", "values": [1, 2, 3], "default": 2, "required": False})
        json.dumps(doc, allow_nan=False)

    def test_a_default_outside_the_values_is_a_programming_error(self) -> None:
        with self.assertRaises(ValueError):
            Field(("a",), "b")
        with self.assertRaises(ValueError):
            Field((), REQUIRED)
        with self.assertRaises(ValueError):
            Field(("a", "a"), "a")


if __name__ == "__main__":
    unittest.main()
