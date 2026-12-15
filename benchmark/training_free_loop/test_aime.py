import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmark.training_free_loop import aime


def response(text, reasoning, finish="stop"):
    return {
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": {"completion_tokens": 48, "reasoning_tokens": reasoning},
    }


class TestProbe(unittest.TestCase):
    def test_paired_run(self):
        args = SimpleNamespace(
            url="http://localhost",
            dataset="aime25",
            seeds=[0, 1],
            model="toy",
            temperature=0.6,
            top_p=0.95,
            max_tokens=100,
            baseline=None,
        )
        problems = [
            dict(row=0, ground_truth="5", chat_input=[dict(role="user", content="2+3")])
        ]
        hit = response(r"\boxed{005}", 20)
        miss = response(None, 0, "length")
        with patch.object(
            aime, "request", side_effect=[{"training_free_loop": None}, hit, miss]
        ):
            baseline = aime.run(args, problems)
        self.assertEqual(baseline["summary"]["accuracy"], 0.5)
        self.assertEqual(baseline["summary"]["truncated_fraction"], 0.5)
        args.baseline = Mock()
        args.baseline.read_text.return_value = json.dumps(baseline)
        info = {"training_free_loop": '{"start":2,"end":4}'}
        with patch.object(aime, "request", side_effect=[info, hit, hit]):
            result = aime.run(args, problems)
        self.assertEqual(result["delta_vs_baseline"]["accuracy"], 0.5)
        self.assertEqual(result["summary"]["median_reasoning_tokens"], 20)
        self.assertEqual(result["summary"]["mean_completion_tokens"], 48)
        with patch.object(aime, "request", return_value=info):
            args.max_tokens = 200
            with self.assertRaisesRegex(ValueError, "matching"):
                aime.run(args, problems)

    def test_missing_reasoning_and_wrong_server(self):
        row = aime.grade(response(r"\boxed{5}</think> no answer", 0), 5)
        self.assertFalse(row["correct"])
        self.assertIsNone(
            aime.summarize([dict(row, seconds=1)])["mean_reasoning_tokens"]
        )
        with patch.object(aime, "request", return_value={"training_free_loop": None}):
            with self.assertRaisesRegex(ValueError, "loop-enabled"):
                aime.run(SimpleNamespace(url="http://localhost", baseline="base"), [])
