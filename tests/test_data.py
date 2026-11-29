"""The user-data check: counts and row indexes only, never row content (the data may be sealed later)."""

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from gatedtrain_pack_text_task import data


class CheckTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="tmp-data-", dir=Path(__file__).resolve().parent))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def write(self, rows: list, name: str = "d.jsonl") -> Path:
        path = self.tmp / name
        path.write_bytes("".join((r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)) + "\n"
                                 for r in rows).encode("utf-8"))
        return path

    def test_clean_file(self) -> None:
        path = self.write([{"input": f"q{i}", "label": "a" if i % 2 else "b"} for i in range(10)])
        got = data.check(path)
        self.assertEqual((got["rows"], got["bad"], got["problem"]), (10, [], None))
        self.assertEqual(got["labels"], {"a": 5, "b": 5})
        self.assertEqual(got["fits"], {"exact_match": 10, "normalised_match": 10, "numeric_match": 0})

    def test_numeric_labels_fit_numeric_only(self) -> None:
        path = self.write([{"input": f"q{i}", "label": i} for i in range(4)])
        got = data.check(path)
        self.assertEqual(got["fits"], {"exact_match": 0, "normalised_match": 0, "numeric_match": 4})
        self.assertEqual(got["bad"], [])

    def test_bad_rows_are_listed_by_index_only(self) -> None:
        rows = [{"input": "ok", "label": "a"}, "not json{", {"input": 3, "label": "a"}, {"input": "x", "label": ""},
                {"input": "x", "label": "a\nb"}, {"input": "x", "label": "p<answer>q"}, {"input": "x"},
                ["list"], {"input": "", "label": "a"}, {"input": "fine", "label": "b"}]
        got = data.check(self.write(rows))
        self.assertEqual(got["rows"], 10)
        self.assertEqual(got["bad"], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertNotIn("not json", json.dumps(got))

    def test_scorer_given_decides_bad(self) -> None:
        path = self.write([{"input": "a", "label": "x"}, {"input": "b", "label": 3}])
        self.assertEqual(data.check(path, "normalised_match")["bad"], [1])
        self.assertEqual(data.check(path, "numeric_match")["bad"], [0])
        self.assertEqual(data.check(path, "set_f1")["problem"], "scorer")

    def test_duplicates_are_counted_not_refused(self) -> None:
        path = self.write([{"input": "same", "label": "a"}, {"input": "same", "label": "a"}, {"input": "o", "label": "b"}])
        got = data.check(path)
        self.assertEqual((got["duplicates"], got["bad"]), (1, []))

    def test_bad_bytes_and_missing_file(self) -> None:
        path = self.tmp / "raw.jsonl"
        path.write_bytes(b"\xff\xfe\n")
        self.assertEqual(data.check(path)["problem"], "unreadable")
        self.assertEqual(data.check(self.tmp / "absent")["problem"], "unreadable")
        empty = self.tmp / "empty.jsonl"
        empty.write_bytes(b"")
        self.assertEqual(data.check(empty)["problem"], "empty")

    def test_over_the_cap_says_how_many_rows_fit(self) -> None:
        path = self.write([{"input": "x" * 90, "label": "a"} for _ in range(10)])
        with mock.patch.object(data, "MAX_DATA_BYTES", 500):
            got = data.check(path)
        self.assertEqual(got["problem"], "too_large")
        self.assertEqual(got["rows_that_fit"], 4)

    def test_line_separator_inside_a_row_does_not_split_it(self) -> None:
        path = self.write([{"input": "a b", "label": "x"}])
        self.assertEqual(data.check(path)["rows"], 1)


class MainTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="tmp-data-", dir=Path(__file__).resolve().parent))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def run_main(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = data.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_exit_codes_and_no_content(self) -> None:
        good = self.tmp / "g.jsonl"
        good.write_text('{"input":"SECRET-1","label":"a"}\n')
        code, out, _ = self.run_main(str(good))
        self.assertEqual(code, 0)
        self.assertNotIn("SECRET", out)
        bad = self.tmp / "b.jsonl"
        bad.write_text('{"input":"SECRET-2","label":""}\n')
        code, out, err = self.run_main(str(bad))
        self.assertEqual(code, 3)
        self.assertNotIn("SECRET", out + err)
        self.assertIn("0", out)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["b.jsonl", "g.jsonl"])     # writes nothing


if __name__ == "__main__":
    unittest.main()
