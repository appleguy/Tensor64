"""Guarded placement tests using synthetic inventory and a stub bridge."""
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import test_q8_capture as transport
from scripts.test_tinybrain_paths import slots

import tinybrain_v8_hw as hw


class Placement(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.out = Path(scratch.name) / "evidence"
        self.events = []
        self.pre = slots(1, None)
        self.post = slots(1, ("TB360V8.GGUF", 239386336, [(2048, 467552)]))
        self.transfer = dict(target=hw.TARGET, uploaded=dict(hw.NATIVE),
                             readback=dict(hw.NATIVE), precheck_s=0, upload_s=1, verify_s=2)
        self.stdin = io.StringIO("untouched")
        self.active = False
        self.bridge_error = None

    @contextmanager
    def session(self, action, **kwargs):
        self.assertFalse(kwargs["teardown_reboot"])
        self.assertFalse(kwargs["preflight_ping"])
        self.active = True
        try:
            yield SimpleNamespace(port=hw.PORT)
        finally:
            self.active = False

    def checked(self, args, *, session, serial, revision, physical, expected_firmware, expected_sram):
        self.assertTrue(self.active)
        with session("test") as locked:
            self.assertEqual(locked.port, hw.PORT)
        self.assertTrue(physical)
        self.assertEqual((expected_firmware, expected_sram), (hw.FIRMWARE, hw.SRAM))
        phase = args.out.name
        self.events.append(phase)
        if args.fixture == "idle":
            self.assertEqual(args.after, self.out / phase.replace("idle", "inventory") / "capture.json")
            self.assertTrue(args.after.is_file())
            result = {"terminal": "SAVE_DMA_COMPLETE,DONE"}
        else:
            rows = self.pre if phase == "pre-inventory" else self.post
            raw = "\n".join(rows).replace("type=3,spc=8,", "type=4,spc=256,")
            raw = raw.replace("need=58444,", "need=1827,")
            result = hw.capture.logs.verify(args.fixture, (raw + "\n").encode())
        size, digest = hw.capture.IMAGES[args.fixture]
        receipt = dict(status="complete", evidence="physical-capture", state=args.fixture,
                       serial=args.serial, firmware=hw.FIRMWARE, config_expected=hw.capture.CONFIG,
                       sram_before=hw.SRAM, sram_after=hw.SRAM, readback_verified=True,
                       rom_bytes=size, rom_zhash=digest, terminal=result["terminal"], result=result)
        args.out.mkdir()
        (args.out / "capture.json").write_text(json.dumps(receipt))
        return receipt

    def bridge(self, prefix, prior):
        self.assertTrue(self.active)
        self.assertEqual(prefix, [str(hw.BINARY), "--port", hw.URI])
        self.assertEqual(prior, self.out / "pre-inventory/capture.json")
        self.assertEqual(json.loads(prior.read_text())["result"]["end"]["release"], 0)
        self.assertEqual(sys.stdin.tell(), 0)
        self.events.append("bridge")
        if self.bridge_error:
            raise self.bridge_error
        return self.transfer

    def invoke(self):
        from contextlib import nullcontext

        def host_command(argv, **kwargs):
            if argv[0] == "zhash":
                self.assertEqual(argv, ["zhash", str(hw.BINARY)])
                return hw.BINARY_ZHASH.encode()
            self.assertEqual(argv, ["git", "rev-parse", "HEAD"])
            return "f" * 40

        modules = {
            "sc64_hold": SimpleNamespace(hold_path=lambda: hw.HOLD,
                                         admission=lambda **k: nullcontext(),
                                         require_console_hold=lambda *a: None),
            "sc64_lock": SimpleNamespace(sc64_session=self.session,
                                         live_reservations=lambda: [{"who": "stub-reservation"}]),
            "sc64_live": SimpleNamespace(guard=lambda: None, RawSC64Serial=None),
        }
        with (patch.dict(sys.modules, modules), patch.object(sys, "stdin", self.stdin),
              patch.object(sys, "platform", "darwin"), patch.object(hw, "OPERATOR", Path.cwd()),
              patch.dict(os.environ, {"T64_SC64_RESERVATION_NAME": "stub-reservation"}, clear=True),
              patch.object(Path, "is_file", lambda p: p == hw.BINARY or p.exists()),
              patch.object(os, "access", return_value=True),
              patch.object(hw.capture, "load_image"), patch.object(hw.capture, "run", self.checked),
              patch.object(hw.subprocess, "check_output", side_effect=host_command)):
            return hw.run_operator(self.bridge, out=self.out, source_revision="a" * 40,
                                   hold_timeout=600)

    def manifest(self):
        return json.loads((self.out / "placement.json").read_text())

    def test_bridge_once_between_verified_inventory_and_paired_idles(self):
        result = self.invoke()
        self.assertEqual(self.events, ["pre-inventory", "bridge", "pre-idle", "post-inventory", "post-idle"])
        self.assertEqual(result, self.manifest())
        self.assertEqual(result["extent"]["sectors"], 467552)
        self.assertEqual(result["board"], "verified-idle")

    def test_unclean_inventory_blocks_callback_and_idle(self):
        self.pre[-1] = self.pre[-1].replace("release=0", "release=1")
        with self.assertRaisesRegex(ValueError, "unclean SD handback"):
            self.invoke()
        self.assertEqual(self.events, ["pre-inventory"])

    def test_case_alias_blocks_callback_and_restores_idle(self):
        self.pre = slots(1, ("tb360v8.ggu", 512, [(2048, 1)]))
        with self.assertRaisesRegex(ValueError, "case alias"):
            self.invoke()
        self.assertEqual(self.events, ["pre-inventory", "pre-idle"])
        self.assertEqual(self.manifest()["board"], "verified-idle")

    def test_insufficient_contiguous_space_blocks_callback_and_restores_idle(self):
        self.pre[-2] = self.pre[-2].replace("max=60000,", "max=1826,").replace("fits=1", "fits=0")
        with self.assertRaisesRegex(ValueError, "no contiguous run"):
            self.invoke()
        self.assertEqual(self.events, ["pre-inventory", "pre-idle"])

    def test_bridge_interrupt_keeps_unknown_media_and_skips_idle(self):
        self.bridge_error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.invoke()
        self.assertEqual(self.events, ["pre-inventory", "bridge"])
        self.assertEqual(self.manifest()["board"], "recovery-review-required")
        self.assertEqual(self.manifest()["media"], "write-status-unknown")

    def test_wrong_readback_skips_idle(self):
        self.transfer["readback"]["zhash"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "exact native V8"):
            self.invoke()
        self.assertEqual(self.events, ["pre-inventory", "bridge"])

    def test_fragmented_file_leaves_verified_idle_and_content_receipt(self):
        self.post = slots(1, ("TB360V8.GGUF", 239386336, [(2048, 256), (2560, 467296)]))
        with self.assertRaisesRegex(ValueError, "one extent"):
            self.invoke()
        self.assertEqual(self.manifest()["media"], "content-verified")
        self.assertEqual(self.manifest()["board"], "verified-idle")

    def test_source_loader_leaves_stdin_untouched(self):
        source = transport.run_q8_mac.module_program(
            "HEAD", committed=False, extra_sources={"tinybrain_v8_hw": "scripts/tinybrain_v8_hw.py"})
        with patch.dict(sys.modules), patch.object(sys, "stdin", self.stdin):
            exec(compile(source, "<operator-loader>", "exec"), {})
            self.assertTrue(callable(sys.modules["tinybrain_v8_hw"].run_operator))
        self.assertEqual(self.stdin.tell(), 0)
