"""Command ingress, pending transactions and direct-controller regression checks."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import numpy as np

from HYC.senario_control import input_motion as convenient_input
from HYC.senario_control.instrument_control.instruments import Grasper, Scissors
from HYC.senario_control.instrument_driver import InputReceipt, MotionBridge, input_motion


class InputIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.bridge = MotionBridge(Grasper(), Scissors())
        self.addCleanup(self.bridge.close)

    def test_direct_mapping_is_detached_and_does_not_advance(self):
        before = self.bridge.snapshot()
        position = np.array([1.0, 2.0, 3.0])
        payload = {"grasper": {"base_position_cm": position, "pitch_deg": 10}, "is_cutting": True}
        with patch("json.loads", side_effect=AssertionError("JSON decoded")), \
                patch("json.dumps", side_effect=AssertionError("JSON encoded")), \
                patch.object(Path, "open", side_effect=AssertionError("File IO")):
            receipt = input_motion(self.bridge, payload)
        self.assertIs(convenient_input, input_motion)
        self.assertIsInstance(receipt, InputReceipt)
        self.assertEqual(receipt.sequence, 1)
        self.assertIn("grasper.pitch_deg", receipt.accepted_fields)
        position[0] = 99
        receipt.normalized["grasper"]["base_position_cm"] = (98, 0, 0)
        pending = self.bridge.input_context.pending_snapshot
        self.assertEqual(pending["grasper"]["base_position_cm"], (1, 2, 3))
        self.assertEqual(self.bridge.snapshot(), before)
        with self.assertRaises(TypeError):
            pending["grasper"]["pitch_deg"] = 100
        self.bridge.step(dt_s=.01)
        np.testing.assert_array_equal(self.bridge.grasper.base[:3, 3], (1, 2, 3))

    def test_limits_use_config_without_calling_actual_joint_validation(self):
        with patch.object(self.bridge.grasper.pitch, "validate_angle", side_effect=AssertionError("Read actual joint")):
            input_motion(self.bridge, {"grasper": {"pitch_deg": 10}})
            with self.assertRaisesRegex(ValueError, "grasper.pitch_deg"):
                input_motion(self.bridge, {"grasper": {"pitch_deg": 100}})
        self.assertEqual(self.bridge.grasper.pitch.angle_deg, self.bridge.grasper.pitch.config.initial_deg)

    def test_strict_json_matches_mapping_and_rejects_entire_message(self):
        input_motion(self.bridge, '\ufeff{"grasper":{"pitch_deg":10},"is_cutting":false}')
        checkpoint = self.bridge.input_context.pending_snapshot
        for text in ('{"is_cutting":true,"is_cutting":false}',
                     '{"grasper":{"pitch_deg":NaN}}', '{"grasper":{"pitch_deg":Infinity}}',
                     '{"grasper":{"pitch_deg":20},"scissors":{"yaw_deg":1000}}',
                     '[]', 'null', '{broken'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                input_motion(self.bridge, text)
            self.assertEqual(self.bridge.input_context.pending_snapshot, checkpoint)
        for value in (None, Path("motion.json"), {"dt_s": .1, "stages": []}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                input_motion(self.bridge, value)

    def test_submissions_merge_once_and_velocity_remains_persistent(self):
        start = self.bridge.grasper.base[:3, 3].copy()
        input_motion(self.bridge, {"grasper": {"pitch_deg": 5, "linear_velocity_cm_s": [1, 0, 0]}})
        input_motion(self.bridge, {"grasper": {"pitch_deg": 10}, "scissors": {"yaw_deg": 5}})
        input_motion(self.bridge, {})
        self.assertEqual(self.bridge.input_context.pending_snapshot["grasper"]["pitch_deg"], 10)
        self.bridge.step(dt_s=.1)
        self.assertEqual(self.bridge.grasper.pitch.target_deg, 10)
        self.assertNotIn("pitch_deg", self.bridge.input_context.pending_snapshot["grasper"])
        self.bridge.step(dt_s=.1)
        np.testing.assert_allclose(self.bridge.grasper.base[:3, 3], start + (.2, 0, 0))
        input_motion(self.bridge, {"grasper": {"base_position_cm": [1, 2, 3]}})
        self.bridge.step(dt_s=.1)
        self.bridge.step(dt_s=.1)
        np.testing.assert_array_equal(self.bridge.grasper.base[:3, 3], (1, 2, 3))

    def test_step_without_payload_does_not_normalize_pending_again(self):
        input_motion(self.bridge, {"grasper": {"pitch_deg": 10}})
        with patch("HYC.senario_control.instrument_driver.input.normalize_motion_input",
                   side_effect=AssertionError("Repeated input normalization")):
            self.bridge.step(dt_s=.01)
        self.assertEqual(self.bridge.grasper.pitch.target_deg, 10)

    def test_inline_failure_restores_previous_pending_and_motion(self):
        input_motion(self.bridge, {"grasper": {"pitch_deg": 10}})
        before = self.bridge.snapshot()
        pending = self.bridge.input_context.pending_snapshot
        with self.assertRaises(ValueError):
            self.bridge.step({"scissors": {"linear_velocity_cm_s": [1e308, 0, 0]}}, dt_s=1e308)
        self.assertEqual(self.bridge.input_context.pending_snapshot, pending)
        self.assertEqual(self.bridge.snapshot(), before)
        with patch.object(self.bridge.scissors, "advance", side_effect=RuntimeError("Advance failed")):
            with self.assertRaisesRegex(RuntimeError, "Advance failed"):
                self.bridge.step({"grasper": {"pitch_deg": 20}}, dt_s=.01)
        self.assertEqual(self.bridge.snapshot(), before)
        self.assertEqual(self.bridge.input_context.pending_snapshot, pending)
        self.bridge.step(dt_s=.01)
        self.assertEqual(self.bridge.grasper.pitch.target_deg, 10)

    def test_submitted_command_is_retained_if_consumption_fails(self):
        input_motion(self.bridge, {"grasper": {"linear_velocity_cm_s": [1e308, 0, 0]}})
        pending = self.bridge.input_context.pending_snapshot
        with self.assertRaises(ValueError):
            self.bridge.step(dt_s=1e308)
        self.assertEqual(self.bridge.input_context.pending_snapshot, pending)
        input_motion(self.bridge, {"grasper": {"linear_velocity_cm_s": [0, 0, 0]}})
        self.bridge.step(dt_s=.01)

    def test_close_invalidates_handles_and_foreign_checkpoints_are_rejected(self):
        context = self.bridge.input_context
        other = MotionBridge(Grasper(), Scissors())
        self.addCleanup(other.close)
        with self.assertRaises(ValueError):
            context.restore(other.input_context.snapshot())
        input_motion(self.bridge, {"is_cutting": True, "grasper": {"linear_velocity_cm_s": [1, 0, 0]}})
        self.bridge.close()
        with self.assertRaises(RuntimeError):
            context.pending_snapshot
        with self.assertRaises(RuntimeError):
            input_motion(SimpleNamespace(input_context=context), {})
        with self.assertRaises(ValueError):
            input_motion(object(), {})

    def test_motion_scene_reset_invalidates_old_pending_context(self):
        from HYC.senario_control.HYC_TEST.external_scene import ExternalScene
        from HYC.senario_control.parameters.instruments import load_config
        configured = load_config()
        old = self.bridge.input_context
        input_motion(self.bridge, {"grasper": {"linear_velocity_cm_s": [1, 0, 0]}, "is_cutting": True})
        scene = SimpleNamespace(bridge=self.bridge, config=configured, layout=configured.external_scene,
                                native_layout=True, views=(), history=[])
        ExternalScene.reset_motion(scene)
        self.addCleanup(scene.bridge.close)
        with self.assertRaises(RuntimeError):
            old.snapshot()
        self.assertEqual(scene.bridge.input_context.pending_snapshot["grasper"], {})
        self.assertFalse(scene.bridge.scissors.is_cutting)

    def test_keyboard_accumulates_pending_pose_angles_and_cut_toggle(self):
        from HYC.HYCtissue.run import manual_input
        start = self.bridge.grasper.base[:3, 3].copy()
        for _ in range(3):
            input_motion(self.bridge, manual_input(self.bridge, "d", "grasper"))
            input_motion(self.bridge, manual_input(self.bridge, "i", "grasper"))
        for _ in range(2):
            input_motion(self.bridge, manual_input(self.bridge, "c", "grasper"))
        self.assertFalse(self.bridge.input_context.pending_snapshot["is_cutting"])
        self.assertEqual(self.bridge.input_context.pending_snapshot["grasper"]["pitch_deg"], 15)
        np.testing.assert_array_equal(self.bridge.grasper.base[:3, 3], start)
        self.bridge.step(dt_s=.01)
        np.testing.assert_allclose(self.bridge.grasper.base[:3, 3], start + (.15, 0, 0))

    def test_cli_stdin_rejects_duplicate_key_before_any_frame(self):
        from HYC.HYC_External_Driver.cli import main
        output, errors = StringIO(), StringIO()
        with patch("sys.stdin", StringIO('{"is_cutting":true,"is_cutting":false}\n')), \
                redirect_stdout(output), redirect_stderr(errors):
            code = main(["--mode", "python", "--dt", ".01", "--stdin", "--headless"])
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "")
        self.assertIn("Duplicate JSON field", errors.getvalue())

    def test_tissue_replay_preflights_later_stage_before_stepping(self):
        from HYC.HYCtissue.run import input_sequence
        with TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            path.write_text(json.dumps({"dt_s": .01, "stages": [
                {"name": "valid", "steps": 1, "input": {"grasper": {"pitch_deg": 10}}},
                {"name": "invalid", "steps": 1, "input": {"scissors": {"yaw_deg": 1000}}},
            ]}), encoding="utf-8")
            receiver = SimpleNamespace(input_context=self.bridge.input_context,
                                       settings=SimpleNamespace(dt=.01), step_count=0)
            with self.assertRaises(ValueError):
                next(input_sequence(receiver, path, None))
        self.assertEqual(self.bridge.input_context.pending_snapshot["grasper"], {})

    def test_external_function_and_legacy_inline_step_match(self):
        from HYC.HYC_External_Driver import ExternalMotionDriver, input_motion as external_input
        self.assertIs(external_input, input_motion)
        with ExternalMotionDriver(mode="python", dt_s=.01) as direct, \
                ExternalMotionDriver(mode="python", dt_s=.01) as inline:
            def controller(frame):
                return {"grasper": {"pitch_deg": 10}, "is_cutting": False}
            input_motion(direct, controller(direct.frame))
            a = direct.step()
            b = inline.step(controller(inline.frame))
            self.assertEqual(a, b)
            context = direct.input_context
        with self.assertRaises(RuntimeError):
            context.snapshot()


if __name__ == "__main__":
    unittest.main()
