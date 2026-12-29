"""All data in these tests, including the simulated measured branch, is fake."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import unittest

if __package__:
    from . import score
else:
    import score


EXAMPLE = Path(__file__).with_name("synthetic.jsonl")


def example():
    return [json.loads(line) for line in EXAMPLE.read_bytes().splitlines()]


def screen(objects):
    return score.score(json.dumps(obj).encode() + b"\n" for obj in objects)


def simulated_run():
    """Exercise the qualifying branch in memory. Six blocks, both cases 1.25x."""
    plan, *samples = example()
    plan.update(source="measured", repeats=12, host="test-host", revision="ab" * 20,
                vllm_build="build-a", candidate_build="build-b")
    objects = [plan]
    for case in plan["cases"]:
        for repeat in range(plan["repeats"]):
            for sample in samples[repeat % 2 * 2:repeat % 2 * 2 + 2]:
                row = deepcopy(sample)
                row.update(case=case["id"], repeat=repeat, output_sha256=case["expected_sha256"],
                           prompt_sha256=case["prompt_sha256"], prefix_tokens=case["prefix_tokens"])
                delta = len(objects) * 200_000_000 - row["start_ns"]
                for key in ("start_ns", "first_ns", "last_ns", "done_ns"):
                    row[key] += delta
                if row["trace"]:
                    row["trace"]["drained_ns"] += delta
                objects.append(row)
    return objects


class PairedTests(unittest.TestCase):
    def test_cli_example_counts_drain(self):
        proc = subprocess.run([sys.executable, "-B", score.__file__, EXAMPLE], capture_output=True)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertFalse(report["review_eligible"])
        case = report["results"]["call"]
        self.assertIsNone(case["median_lower_95"])
        self.assertEqual(case["candidate"]["ttft_p95_ms"], 20)
        self.assertEqual(case["candidate"]["after_first_tokens_per_s"], 125)
        self.assertEqual(case["candidate"]["post_last_ns"], 88_000_000)
        self.assertAlmostEqual(case["aggregate_speedup"], 100 / 120)

    def test_criteria_and_source(self):
        run = simulated_run()
        report = screen(run)
        self.assertTrue(report["review_eligible"])
        self.assertEqual(report["results"]["plain"]["median_lower_95"], 1.25)
        run[0]["source"] = "synthetic"
        self.assertEqual(screen(run)["reasons"], ["synthetic data"])

    def test_missing_tool_coverage(self):
        run = simulated_run()
        run[0]["cases"].pop()
        self.assertEqual(screen(run[:25])["reasons"], ["missing warm tool workload"])

    def test_one_slow_block_fails_even_with_aggregate_gain(self):
        run = simulated_run()
        run[2]["done_ns"] += 50_000_000
        report = screen(run)
        self.assertFalse(report["review_eligible"])
        plain = report["results"]["plain"]
        self.assertGreater(plain["aggregate_speedup"], 1)
        self.assertLess(plain["median_lower_95"], 1)

    def test_binomial_rank(self):
        self.assertIsNone(score.lower_bound([1] * 4))
        self.assertEqual(score.lower_bound(range(7)), 0)
        self.assertEqual(score.lower_bound(range(8)), 1)

    def test_bad_plan(self):
        for key, value in (("scope", "kernel"), ("sampling", "sample"),
                           ("device", "cpu"), ("repeats", 3), ("revision", "main")):
            run = example()
            run[0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "line 1:"):
                screen(run)

    def test_truncated_extra_and_reordered(self):
        run = example()
        for changed in (run[:-1], run + [run[-1]], run[:1] + [run[2], run[1]] + run[3:]):
            with self.assertRaises(ValueError):
                screen(changed)
        run[1]["trace"] = run[2]["trace"]
        with self.assertRaisesRegex(ValueError, "baseline"):
            screen(run)

    def test_mismatched_rows(self):
        for key, value in (("case", "call"), ("repeat", False), ("prompt_sha256", "f"*64),
                           ("prompt_tokens", 32), ("decode_tokens", 9), ("prefix_tokens", 1),
                           ("output_sha256", "0"*64), ("ok", 1), ("start_ns", 1),
                           ("first_ns", 0), ("last_ns", 0), ("done_ns", 278_000_000),
                           ("trace", None), ("extra", None)):
            run = example()
            run[2][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "line 3:"):
                screen(run)

    def test_trace_contract(self):
        for key, value in (("verified", False), ("produced", 7), ("consumed", 9),
                           ("dropped", 1), ("bytes", 8 * 814060 - 1), ("drained_ns", 0)):
            run = example()
            run[2]["trace"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "line 3:"):
                screen(run)

    def test_duplicate_key(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            score.score([b'{"repeats":2,"repeats":4}'])


if __name__ == "__main__":
    unittest.main()
