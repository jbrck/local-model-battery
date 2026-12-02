"""The offline regrade tool: classifies replies, regrades saved cases, counts per tier."""
import json
import tempfile
import unittest
from pathlib import Path

try:
    from scripts.tools.regrade_math500 import (
        KIND_ANSWERED,
        KIND_CAP_HIT,
        KIND_EMPTY,
        KIND_REPETITION,
        classify,
        main,
        regrade_case,
        summarize,
    )
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(f"the regrade tool needs sympy: {exc}") from exc

ITEMS = [
    {"problem": "p0", "answer": "42"},
    {"problem": "p1", "answer": "7"},
    {"problem": "p2", "answer": "9"},
    {"problem": "p3", "answer": "5"},
]
# (reply, finish_reason, recorded correct) per case index
REPLIES = [
    (r"The answer is \(42\)", "stop", True),
    ("42 inches would be wrong; the answer is 7.", "stop", False),
    ("", "length", False),
    ("It kept repeating itself", "stop", False),
]


def save_case(directory: Path, index: int, content: str, finish: str, correct: bool) -> None:
    record = {
        "case": f"{index:05d}",
        "correct": correct,
        "payload": {
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"completion_tokens": 10},
        },
    }
    (directory / f"{index:05d}.json").write_text(json.dumps(record))


class RegradeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run_dir = Path(self.tmp.name) / "run"
        cases = self.run_dir / "legs" / "cases" / "math500"
        cases.mkdir(parents=True)
        for index, (content, finish, correct) in enumerate(REPLIES):
            save_case(cases, index, content, finish, correct)
        self.items = Path(self.tmp.name) / "items.json"
        self.items.write_text(json.dumps(ITEMS))

    def test_classify_separates_a_cap_hit_from_an_answer(self) -> None:
        self.assertEqual(classify("", "length"), KIND_CAP_HIT)
        self.assertEqual(classify("  ", "stop"), KIND_EMPTY)
        self.assertEqual(classify("x kept repeating itself", "stop"), KIND_REPETITION)
        self.assertEqual(classify("7", "stop"), KIND_ANSWERED)

    def test_a_case_is_graded_as_written_strict_and_current(self) -> None:
        row = regrade_case(self.run_dir / "legs/cases/math500/00001.json", ITEMS)
        self.assertEqual((row["as_written"], row["strict"], row["current"]), (0, 0, 1))
        self.assertEqual(row["rescued_by"], "last-line")

    def test_a_non_answer_is_never_credited(self) -> None:
        row = regrade_case(self.run_dir / "legs/cases/math500/00002.json", ITEMS)
        self.assertEqual((row["kind"], row["current"]), (KIND_CAP_HIT, 0))

    def test_main_writes_csv_and_summary_with_per_tier_counts(self) -> None:
        out = Path(self.tmp.name) / "out"
        summary = main([str(self.run_dir), "--items", str(self.items), "--out", str(out)])
        self.assertTrue((out / "math500-regrade-cases.csv").exists())
        self.assertEqual(json.loads((out / "math500-regrade-summary.json").read_text()), summary)
        self.assertEqual(summary["cases"], 4)
        self.assertEqual(summary["answered"], 2)
        self.assertEqual(summary["non_answers"][KIND_CAP_HIT], 1)
        self.assertEqual(summary["as_written"]["correct"], 1)
        self.assertEqual(summary["current"]["correct"], 2)
        self.assertEqual(summary["current_rescued_by"]["strict"], 1)
        self.assertEqual(summary["current_rescued_by"]["last-line"], 1)

    def test_an_empty_run_directory_stops_with_a_message(self) -> None:
        with self.assertRaises(SystemExit):
            main([str(Path(self.tmp.name) / "none"), "--items", str(self.items)])

    def test_summarize_of_no_answers_does_not_divide_by_zero(self) -> None:
        row = {"kind": KIND_CAP_HIT, "as_written": 0, "strict": 0, "current": 0, "rescued_by": ""}
        self.assertEqual(summarize([row])["current"]["pct_of_answered"], 0.0)


if __name__ == "__main__":
    unittest.main()
