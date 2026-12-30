from collections import Counter
from io import StringIO
import json
import unittest

from bench.first_budget import orders, summarize
from trepannink.engine import ROW_BYTES


class FirstBudgetTests(unittest.TestCase):
    def test_balances_position_and_previous_request(self):
        schedule = orders()
        self.assertEqual(len(schedule), 24)
        self.assertEqual(len(set(schedule)), 24)
        self.assertTrue(all(set(Counter(col).values()) == {6} for col in zip(*schedule)))
        previous = Counter(pair for row in schedule for pair in zip(row, row[1:]))
        self.assertEqual(len(previous), 12)
        self.assertEqual(set(previous.values()), {6})

    def test_summary_requires_matched_records(self):
        rows = [dict(schema="first-budget-v1", prompt_tokens=14, prompt_sha256="p",
                     outputs={"1": "one", "48": "full"})]
        for i, order in enumerate(orders()):
            for arm, budget in order:
                t = len(rows)*10_000_000
                first = t + (2 if arm == "candidate" else (1 if budget == 1 else 4))*1_000_000
                trace = (dict(produced=budget, consumed=budget, dropped=0, verified=True,
                              bytes=budget*(ROW_BYTES+4), drained_ns=first+1)
                         if arm == "candidate" else None)
                rows.append(dict(start_ns=t, first_ns=first, last_ns=first, done_ns=first+2,
                                 repeat=i, arm=arm, decode_tokens=budget, prompt_tokens=14,
                                 prompt_sha256="p", output_sha256="one" if budget==1 else "full",
                                 trace=trace, ok=True, prefix_tokens=0))

        def report():
            return summarize(StringIO("\n".join(map(json.dumps, rows))))

        self.assertEqual(report()["vllm"]["extra_ms_for_48"], 3)
        self.assertEqual(report()[48]["native_wins"], 24)
        self.assertEqual(report()[1]["native_wins"], 0)
        rows[1], rows[2] = rows[2], rows[1]
        with self.assertRaises(ValueError):
            report()
        rows[1], rows[2] = rows[2], rows[1]
        next(row for row in rows[1:] if row["trace"])["trace"]["dropped"] = 1
        with self.assertRaises(ValueError):
            report()
        rows.pop()
        with self.assertRaises(ValueError):
            report()
