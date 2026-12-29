"""All data in these tests, including the simulated measured branch, is fake."""

from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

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


def forced_run():
    run = simulated_run()
    plan = run[0]
    plan.update(schema="trepannink.paired.v2", scope="teacher_forced_end_to_end",
                boundary="in_process", oracle_build="independent-fp32",
                tolerances=dict(max_tv=0.02, max_regret=0.01))
    cases = {case["id"]: case for case in plan["cases"]}
    for index, case in enumerate(cases.values()):
        del case["expected_sha256"]
        prompt = index.to_bytes(4, "little") * case["prompt_tokens"]
        inputs = (index + 2).to_bytes(4, "little") * (case["decode_tokens"] - 1)
        case["prompt_sha256"] = sha256(prompt).hexdigest()
        case["trajectory_sha256"] = sha256(prompt + inputs).hexdigest()
        case["oracle_sha256"] = sha256(case["id"].encode()).hexdigest()
    for row in run[1:]:
        case = cases[row["case"]]
        row.update(boundary=plan["boundary"], prompt_sha256=case["prompt_sha256"],
                   incremental_calls=row["decode_tokens"] - 1,
                   trajectory_sha256=case["trajectory_sha256"], oracle_sha256=case["oracle_sha256"],
                   checked_steps=row["decode_tokens"], errors=dict(max_tv=0.02, max_regret=0.005),
                   output_sha256=("a" if row["arm"] == "candidate" else "b") * 64)
    return run


class ExactServiceTests(unittest.TestCase):
    def test_first_token_is_separate_from_whole_request(self):
        data = simulated_run()
        data[0].update(schema=score.V3, scope="exact_service_continuation",
                       precision=dict(weights="packed", head="float32", vllm="fp4", candidate="bf16"))
        for r in data[1:]:
            ms = 10 if r["arm"] == "vllm" else (10 if r["repeat"] == 1 else 20)
            r["first_ns"] = r["start_ns"] + ms*1_000_000
        report = screen(data)
        self.assertTrue(report["review_eligible"])
        first = report["results"]["plain"]["first_token"]
        self.assertEqual(first, dict(candidate_wins=0, ties=1, median_saving_ms=-10,
                                     median_block_ratio=.5, median_lower_95=.5))

    def test_explicit_formats_and_exact_output(self):
        data = simulated_run()
        data[0].update(schema=score.V3, scope="exact_service_continuation")
        with self.assertRaises(ValueError):
            screen(data)
        data[0]["precision"] = dict(weights="packed", head="float32", vllm="quantized", candidate="bf16")
        self.assertTrue(screen(data)["review_eligible"])
        data[1]["output_sha256"] = "a"*64
        with self.assertRaisesRegex(ValueError, "output differs"):
            screen(data)


class ForcedTests(unittest.TestCase):
    def test_divergence_is_diagnostic(self):
        run = forced_run()
        report = screen(run)
        self.assertTrue(report["review_eligible"])
        case = report["results"]["plain"]
        self.assertEqual(case["different_output_pairs"], 12)
        self.assertEqual(case["candidate"]["worst_errors"], run[2]["errors"])
        self.assertEqual(case["aggregate_speedup"], 1.25)
        self.assertIn("forced_steps_per_s", case["candidate"])
        self.assertNotIn("generated_tokens", json.dumps(report))
        run[0]["source"] = "synthetic"
        self.assertFalse(screen(run)["review_eligible"])

    def test_forced_cli_exit_codes(self):
        run = forced_run()
        for value, status in ((0.01, 0), (0.04, 1), (float("nan"), 2)):
            run[2]["errors"]["max_tv"] = value
            data = "\n".join(map(json.dumps, run)).encode()
            with (patch.object(sys, "argv", ["score.py", "synthetic.jsonl"]),
                  patch("builtins.open", return_value=io.BytesIO(data)),
                  patch.object(sys, "stdout", io.StringIO()) as out,
                  patch.object(sys, "stderr", io.StringIO()) as err):
                self.assertEqual(score.main(), status)
                if status == 2:
                    self.assertIn("invalid max_tv", err.getvalue())
                else:
                    self.assertEqual(json.loads(out.getvalue())["review_eligible"], status == 0)

    def test_identical_outputs_do_not_excuse_errors(self):
        for index in (1, 2):
            for metric in ("max_tv", "max_regret"):
                run = forced_run()
                run[2]["output_sha256"] = run[1]["output_sha256"]
                run[index]["errors"][metric] = 0.03
                report = screen(run)
                self.assertFalse(report["review_eligible"])
                self.assertIn(metric, report["reasons"][0])

    def test_invalid_evidence(self):
        for index, key, value in (
            (0, "scope", "end_to_end"), (0, "oracle_build", "build-a"),
            (0, "boundary", "kernel"), (1, "boundary", "service"),
            (1, "trajectory_sha256", "e" * 64), (2, "trajectory_sha256", "e" * 64),
            (1, "incremental_calls", 1), (2, "checked_steps", 7),
            (2, "oracle_sha256", "c" * 64), (2, "errors", {"passed": True}),
            (2, "output_sha256", "invalid"), (2, "trace", None),
        ):
            run = forced_run()
            run[index][key] = value
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                screen(run)

    def test_invalid_scores_and_limits(self):
        for index, key in ((0, "tolerances"), (2, "errors")):
            for value in (False, None, "0", -0.01, 1.1, float("nan"), float("inf")):
                run = forced_run()
                run[index][key]["max_tv"] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    screen(run)
        run = forced_run()
        run[0]["tolerances"]["max_regret"] = 1
        with self.assertRaises(ValueError):
            screen(run)

    def test_drain_counts(self):
        run = forced_run()
        run[2]["trace"]["drained_ns"] += 50_000_000
        with self.assertRaisesRegex(ValueError, "drain"):
            screen(run)
        run[2]["done_ns"] += 50_000_000
        self.assertFalse(screen(run)["review_eligible"])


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
