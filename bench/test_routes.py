"""Host-only tests of the Switching Exchange JSONL exporter."""
from contextlib import redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from bench import routes


def fixture():
    rows = np.zeros(48, routes.ROUTE)
    rows["id"] = [0, 1, 2, 3, 4, 5, 6, 127]
    rows["weight"] = [.25, .5, .75, 1., 1., 1.25, 1.5, 1.75]
    rows["corrected"][:, :7] = np.arange(7, 0, -1)
    rows["corrected"][:, 127] = .5
    rows["corrected"][:, 7] = .25
    # Tied eighth and ninth at visit 29. The lower expert number wins.
    rows["corrected"][29, 7] = .5
    rows["id"][29, 7] = 7
    return rows


class FakeDecoder:
    def __init__(self):
        self.calls = []

    def reset(self):
        self.calls.append("reset")

    def step(self, token, *, request, step, routes, predict):
        self.calls.append((token, request, step, predict))
        routes[:] = fixture()
        routes["corrected"][0, 127] += step / 16
        return (token + 1 if predict else None), None, None


class RoutingTest(unittest.TestCase):
    def test_frame_keeps_expert_weight_pairs_and_omits_full_scores(self):
        request = 2**63 - 1
        rows = fixture()
        data = routes.frame(rows, request, 6, "ab"*32)
        self.assertEqual(data, json.loads(json.dumps(data, allow_nan=False)))
        visits = data.pop("visits")
        self.assertEqual(data, dict(request=str(request), position=6, prefix_sha256="ab"*32))
        self.assertEqual(len(visits), 48)
        for i, visit in enumerate(visits):
            self.assertEqual(visit, dict(experts=rows[i]["id"].tolist(),
                                         weights=rows[i]["weight"].tolist(),
                                         margin=0 if i == 29 else .25))

    def test_bad_routes_rejected_before_export(self):
        for field, value in (("corrected", np.nan), ("weight", -1), ("id", 1)):
            with self.subTest(field=field):
                rows = fixture()
                rows[field][3, 0] = value
                with self.assertRaises(ValueError):
                    routes.frame(rows, 0, 0, "ab"*32)
        with self.assertRaises(ValueError):
            routes.frame(fixture()[:-1], 0, 0, "ab"*32)

    def test_capture_includes_current_input_and_routes_final_continuation(self):
        for n in (0, 1, 3):
            with self.subTest(n=n), mock.patch.object(routes.secrets, "randbits", return_value=2**63-1):
                ids, decoder, out = [140230, 178531], FakeDecoder(), io.StringIO()
                routes.capture(decoder, ids, n, out)
                self.assertEqual(ids, [140230, 178531])
                seq = ids + [ids[-1]+1+j for j in range(n)]
                self.assertEqual(decoder.calls, ["reset"] + [
                    (token, 2**63-1, i, len(ids)-1 <= i < len(seq)-1)
                    for i, token in enumerate(seq)])
                self.assertTrue(out.getvalue().endswith("\n"))
                frames = [json.loads(line) for line in out.getvalue().splitlines()]
                self.assertEqual(len(frames), len(seq))
                for i, frame in enumerate(frames):
                    prefix = hashlib.sha256(np.array(seq[:i+1], "<u4").tobytes()).hexdigest()
                    self.assertEqual(frame["request"], str(2**63-1))
                    self.assertEqual(frame["position"], i)
                    self.assertEqual(frame["prefix_sha256"], prefix)
                    self.assertEqual(frame["visits"][0]["margin"], .25+i/16)

    def test_cli_creates_private_file_once(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            output = Path(folder)/"routes.jsonl"
            args = ["routes", "model", str(output), "--ids", "1", "--continue-for", "1"]
            with mock.patch.object(routes, "Decoder") as decoder, mock.patch("sys.argv", args):
                decoder.return_value.__enter__.return_value = FakeDecoder()
                routes.main()
                decoder.assert_called_once_with(Path("model"), 2)
                first = output.read_bytes()
                self.assertEqual(len(first.splitlines()), 2)
                if os.name == "posix":
                    self.assertEqual(output.stat().st_mode & 0o077, 0)
                with self.assertRaises(FileExistsError):
                    routes.main()
                self.assertEqual(output.read_bytes(), first)

    def test_bad_cli_input_rejected_before_model_load(self):
        for tail in (["-1"], [str(routes.VOCAB)], ["0", "--continue-for", "-1"],
                     ["0", "--continue-for", "65536"]):
            with self.subTest(tail=tail), mock.patch.object(routes, "Decoder") as decoder:
                args = ["routes", "model", "out", "--ids", *tail]
                with mock.patch("sys.argv", args), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exit_code:
                        routes.main()
                    self.assertEqual(exit_code.exception.code, 2)
                    decoder.assert_not_called()
