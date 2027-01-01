"""Head precision is a run setting, independent of the FP32 logit storage."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import random
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from bench.audit_capture import audit, Invalid
from trepannink import __main__ as cli, serve
from trepannink.engine import Record, ROW_BYTES
from trepannink.sampling import Settings


def decision():
    prefix = hashlib.sha256(struct.pack("<I", 11)).hexdigest()
    return Record(0, 0, 0, prefix, Settings(0, 1), 77, random.Random(77).random(),
                  0, bytes(ROW_BYTES), 1, "none", "cuda")


class PrecisionTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_native_cli_and_bound_receipts(self):
        hashes = set()
        for dtype, options in [("bfloat16", []), ("float32", ["--head-dtype", "float32"])]:
            path = self.root / dtype
            argv = ["trepannink", str(self.root), str(path), "--backend", "native",
                    "--ids", "11", "--steps", "1", *options]
            with (patch.object(sys, "argv", argv), redirect_stdout(StringIO()),
                  patch("trepannink.loop._digest", return_value=serve.RELEASE),
                  patch("trepannink.native.Decoder") as decoder):
                decoder.return_value.__enter__.return_value.generate.return_value = [decision()]
                cli.main()
            self.assertEqual(decoder.call_args.kwargs["head_dtype"], dtype)
            self.assertEqual(audit(path, [11])["head_dtype"], dtype)
            receipt = path / "complete.json"
            summary = json.loads(receipt.read_bytes())
            self.assertEqual(summary["source"]["head_dtype"], dtype)
            hashes.add(summary["source"]["records_sha256"])
            with np.load(path / "00000.npz", allow_pickle=False) as data:
                self.assertEqual(json.loads(data["meta"].item())["head_dtype"], dtype)
                self.assertEqual(data["logits"].dtype, np.dtype("<f4"))
            for label in ["float32" if dtype == "bfloat16" else "bfloat16", "fp16", None]:
                summary["source"]["head_dtype"] = label
                receipt.write_text(json.dumps(summary))
                with self.assertRaisesRegex(Invalid, "head dtype"):
                    audit(path, [11])
            del summary["source"]["head_dtype"]
            receipt.write_text(json.dumps(summary))
            with self.assertRaisesRegex(Invalid, "head dtype"):
                audit(path, [11])
        self.assertEqual(len(hashes), 2)

    def test_nvfp4_prefill_bound_to_receipt(self):
        path = self.root / "nvfp4"
        argv = ["trepannink", str(self.root), str(path), "--backend", "native",
                "--ids", "11", "--steps", "1", "--tensor-prefill", "--nvfp4-prefill"]
        with (patch.object(sys, "argv", argv), redirect_stdout(StringIO()),
              patch("trepannink.loop._digest", return_value=serve.RELEASE),
              patch("trepannink.native.Decoder") as decoder):
            decoder.return_value.__enter__.return_value.generate.return_value = [decision()]
            cli.main()
        self.assertTrue(decoder.call_args.kwargs["nvfp4_prefill"])
        self.assertIs(audit(path, [11])["nvfp4_prefill"], True)
        receipt = path / "complete.json"
        summary = json.loads(receipt.read_bytes())
        del summary["source"]["nvfp4_prefill"]
        receipt.write_text(json.dumps(summary))
        with self.assertRaisesRegex(Invalid, "NVFP4 prefill"):
            audit(path, [11])

    def test_tensor_prefill_bound_to_receipt(self):
        path = self.root / "tensor"
        argv = ["trepannink", str(self.root), str(path), "--backend", "native",
                "--ids", "11", "--steps", "1", "--tensor-prefill"]
        with (patch.object(sys, "argv", argv), redirect_stdout(StringIO()),
              patch("trepannink.loop._digest", return_value=serve.RELEASE),
              patch("trepannink.native.Decoder") as decoder):
            decoder.return_value.__enter__.return_value.generate.return_value = [decision()]
            cli.main()
        self.assertTrue(decoder.call_args.kwargs["block_prefill"])
        self.assertEqual(decoder.call_args.kwargs["prefill_window"], 2048)
        self.assertTrue(decoder.call_args.kwargs["mma_attention"])
        self.assertIs(audit(path, [11])["tensor_prefill"], True)
        receipt = path / "complete.json"
        summary = json.loads(receipt.read_bytes())
        for value in [1, False, None, "yes"]:
            summary["source"]["tensor_prefill"] = value
            receipt.write_text(json.dumps(summary))
            with self.assertRaisesRegex(Invalid, "tensor prefill"):
                audit(path, [11])
        del summary["source"]["tensor_prefill"]
        receipt.write_text(json.dumps(summary))
        with self.assertRaisesRegex(Invalid, "tensor prefill"):
            audit(path, [11])

    def test_new_native_capture_requires_explicit_precision(self):
        with self.assertRaisesRegex(ValueError, "head dtype"):
            cli.archive(self.root / "unlabeled", [11], [decision()],
                        provenance=dict(backend="native"))

    def test_reference_rejects_native_precision(self):
        argv = ["trepannink", str(self.root), str(self.root/"case"), "--ids", "11",
                "--head-dtype", "bfloat16"]
        with (patch.object(sys, "argv", argv), redirect_stderr(StringIO()) as stderr,
              self.assertRaises(SystemExit)):
            cli.main()
        self.assertIn("--backend native", stderr.getvalue())
        with self.assertRaises(ValueError):
            cli.archive(self.root / "invalid", [11], [decision()],
                        provenance=dict(backend="reference", head_dtype="float32"))

    def test_small_nucleus_cli_and_service(self):
        path = self.root / "small"
        argv = ["trepannink", str(self.root), str(path), "--backend", "native", "--ids", "11",
                "--steps", "1", "--temperature", ".65", "--small-nucleus"]
        with patch.object(sys, "argv", argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main()
        with (patch.object(sys, "argv", argv+["--gpu-sampling"]), redirect_stdout(StringIO()),
              patch("trepannink.loop._digest", return_value=serve.RELEASE),
              patch("trepannink.gpu_sampling.GpuSampler") as sampler,
              patch("trepannink.native.Decoder") as decoder):
            from dataclasses import replace
            row = replace(decision(), settings=Settings())
            decoder.return_value.__enter__.return_value.generate.return_value = [row]
            cli.main()
            sampler.assert_called_once_with(small_nucleus=True)
        self.assertTrue(json.loads((path/"complete.json").read_bytes())["source"]["small_nucleus"])
        with np.load(path/"00000.npz", allow_pickle=False) as data:
            self.assertTrue(json.loads(data["meta"].item())["small_nucleus"])
        obs = self.root/"small.jsonl"
        argv = ["serve", str(self.root), "--small-nucleus", "--observe", str(obs)]
        with (patch.object(sys, "argv", argv+["--cpu-sampling"]), redirect_stderr(StringIO()),
              self.assertRaises(SystemExit)):
            serve.main()
        with (patch.object(sys, "argv", argv), redirect_stdout(StringIO()),
              patch.dict(sys.modules, {"tokenizers": Mock()}),
              patch.object(serve, "_digest", return_value=serve.RELEASE),
              patch("trepannink.gpu_sampling.GpuSampler") as sampler,
              patch.object(serve, "Decoder"), patch.object(serve, "Server") as server):
            server.return_value.__enter__.return_value.serve_forever.side_effect = (
                lambda: server.call_args.args[0].observer(row))
            serve.main()
            sampler.assert_called_once_with(small_nucleus=True)
        self.assertTrue(json.loads(obs.read_bytes())["small_nucleus"])

    def test_service_startup_and_observation(self):
        for dtype, options in [("float32", []), ("bfloat16", ["--head-dtype", "bfloat16"]),
                               ("float32", ["--tensor-prefill"])]:
            tensor = "--tensor-prefill" in options
            path = self.root / (dtype + str(tensor) + ".jsonl")
            argv = ["serve", str(self.root), "--cpu-sampling", "--observe", str(path), *options]
            with (patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as stdout,
                  patch.dict(sys.modules, {"tokenizers": Mock()}),
                  patch.object(serve, "_digest", return_value=serve.RELEASE),
                  patch.object(serve, "Decoder") as decoder,
                  patch.object(serve, "Server") as server):
                def emit():
                    chat = server.call_args.args[0]
                    chat.observer(decision())
                server.return_value.__enter__.return_value.serve_forever.side_effect = emit
                serve.main()
            self.assertEqual(decoder.call_args.kwargs["head_dtype"], dtype)
            self.assertIn("head_dtype=" + dtype, stdout.getvalue())
            self.assertEqual(json.loads(path.read_bytes())["head_dtype"], dtype)
            self.assertIs(json.loads(path.read_bytes())["tensor_prefill"], tensor)
            self.assertEqual(decoder.call_args.kwargs["prefill_window"], 2048 if tensor else None)
            self.assertIs(decoder.call_args.kwargs["mma_attention"], tensor)

    def test_speed_options_are_observed(self):
        wide = ["--tensor-prefill", "--nvfp4-prefill"]
        for i, (options, expected) in enumerate((
                (wide, {}),
                ([*wide, "--partial-tiles"], {"partial_tiles": True}),
                ([*wide, "--partial-tiles", "--linear-continuations"],
                 {"partial_tiles": True, "linear_continuations": True}),
                ([*wide, "--lanes", "4", "--partial-tiles", "--compact-decode"],
                 {"partial_tiles": True, "compact_decode": True}))):
            with self.subTest(options=options):
                path = self.root / f"speed{i}.jsonl"
                argv = ["serve", str(self.root), "--cpu-sampling", "--observe", str(path), *options]
                with (patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as stdout,
                      patch.dict(sys.modules, {"tokenizers": Mock()}),
                      patch.object(serve, "_digest", return_value=serve.RELEASE),
                      patch.object(serve, "Decoder"), patch("trepannink.batch.Continuous"),
                      patch.object(serve, "Server") as server):
                    server.return_value.__enter__.return_value.serve_forever.side_effect = (
                        lambda: server.call_args.args[0].observer(decision()))
                    serve.main()
                frame = json.loads(path.read_bytes())
                names = ("partial_tiles", "compact_decode", "linear_continuations")
                self.assertEqual({k: frame[k] for k in names if k in frame}, expected)
                for name in names:
                    self.assertIn(f"{name}={name in expected}", stdout.getvalue())

    def test_tensor_lane_startup(self):
        for width, shut_off in ((2, False), (4, False), (4, True)):
            argv = ["serve", str(self.root), "--cpu-sampling", "--tensor-prefill",
                    "--nvfp4-prefill", "--lanes", str(width)]
            if shut_off:
                argv.append("--no-fork-cache")
            with (patch.object(sys, "argv", argv), redirect_stdout(StringIO()),
                  patch.dict(sys.modules, {"tokenizers": Mock()}),
                  patch.object(serve, "_digest", return_value=serve.RELEASE),
                  patch.object(serve, "Decoder") as decoder,
                  patch("trepannink.batch.Continuous") as continuous,
                  patch.object(serve, "Server")):
                serve.main()
                self.assertTrue(decoder.call_args.kwargs["nvfp4_prefill"])
                self.assertEqual(decoder.call_args.kwargs["row_major_experts"], width == 4)
                self.assertEqual(continuous.call_args.kwargs, dict(
                    width=width, snapshots=width == 4, fork_cache=width == 4 and not shut_off))

    def test_tensor_service_requires_block_prefill(self):
        for options in (["--no-block-prefill"], ["--lanes", "4", "--no-block-prefill"]):
            argv = ["serve", str(self.root), "--tensor-prefill", *options]
            with (patch.object(sys, "argv", argv), redirect_stderr(StringIO()) as msg,
                  self.assertRaises(SystemExit)):
                serve.main()
            self.assertIn("--tensor-prefill requires", msg.getvalue())
