"""The owner-curated base list: a lock file with provenance; adding a base is a recorded owner-side act."""

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from gatedtrain.errors import Refused

from gatedtrain_pack_text_task import decisions

SOURCES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")


class ShippedLockTest(unittest.TestCase):
    def test_the_shipped_lock_holds_exactly_qwen3_0_6b(self) -> None:
        bases = decisions.load_bases()
        self.assertEqual(list(bases), ["qwen3-0.6b"])               # owner decision Q-M1-1
        b = bases["qwen3-0.6b"]
        self.assertEqual((b.hub_repo, b.architecture, b.enabled), ("Qwen/Qwen3-0.6B", "Qwen3ForCausalLM", True))
        self.assertEqual(b.commit, "c1899de289a04d12100db370d81485cdf75e47ca")
        self.assertEqual(sorted(b.files), sorted(SOURCES))
        self.assertTrue(b.provenance and b.added_by and b.added_on)
        self.assertEqual(decisions.enabled_base_ids(), ("qwen3-0.6b",))


class LockValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="tmp-lock-", dir=Path(__file__).resolve().parent))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.good = json.loads(decisions.LOCK_FILE.read_text())

    def load(self, doc) -> dict:
        path = self.tmp / "lock.json"
        path.write_text(doc if isinstance(doc, str) else json.dumps(doc))
        return decisions.load_bases(path)

    def refused(self, doc) -> None:
        with self.assertRaises(Refused) as ctx:
            self.load(doc)
        self.assertEqual({p.rule for p in ctx.exception.problems}, {"TASK-2"})

    def mutate(self, fn):
        doc = copy.deepcopy(self.good)
        fn(doc["bases"][0])
        return doc

    def test_valid_copy_loads(self) -> None:
        self.assertEqual(list(self.load(self.good)), ["qwen3-0.6b"])

    def test_malformed_locks_are_refused(self) -> None:
        cases = {
            "not json": "{",
            "wrong schema version": {**self.good, "schema_version": 2},
            "no bases": {"schema_version": 1, "bases": []},
            "short commit": self.mutate(lambda b: b.update(commit="c1899de")),
            "upper-case commit": self.mutate(lambda b: b.update(commit="C" * 40)),
            "bad id": self.mutate(lambda b: b.update(id="Qwen 3")),
            "long id": self.mutate(lambda b: b.update(id="a" * 33)),
            "short file hash": self.mutate(lambda b: b["files"].update({"config.json": "ab12"})),
            "path in file name": self.mutate(lambda b: b["files"].update({"../x": "0" * 64})),
            "missing source file": self.mutate(lambda b: b["files"].pop("model.safetensors")),
            "enabled not bool": self.mutate(lambda b: b.update(enabled="yes")),
            "no provenance": self.mutate(lambda b: b.update(provenance="")),
            "no architecture": self.mutate(lambda b: b.pop("architecture")),
            "unknown key": self.mutate(lambda b: b.update(extra=1)),
        }
        for name, doc in cases.items():
            with self.subTest(name):
                self.refused(doc)

    def test_duplicate_ids_are_refused(self) -> None:
        doc = copy.deepcopy(self.good)
        doc["bases"].append(copy.deepcopy(doc["bases"][0]))
        self.refused(doc)

    def test_a_disabled_base_is_listed_but_not_enabled(self) -> None:
        doc = copy.deepcopy(self.good)
        second = copy.deepcopy(doc["bases"][0])
        second.update(id="other", enabled=False)
        doc["bases"].append(second)
        bases = self.load(doc)
        self.assertEqual(sorted(bases), ["other", "qwen3-0.6b"])
        self.assertEqual(decisions.enabled_base_ids(bases), ("qwen3-0.6b",))


if __name__ == "__main__":
    unittest.main()
