"""Verify external data boundaries, legacy paths and non-destructive output behavior."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from HYC.senario_control.external_io import (
    build_motion_snapshot, build_recording, load_sequence, normalize_motion_input,
    read_json, to_json_value, validate_sequence, write_json,
)
from HYC.senario_control.external_io.paths import EXTERNAL_SCENE_INPUT_PATH, MOTION_SAMPLE_INPUT_PATH
from HYC.senario_control.instrument_control import Grasper, Scissors


class ExternalIOTests(unittest.TestCase):
    def test_input_validation_is_detached_and_does_not_advance_instruments(self):
        grasper, scissors = Grasper(), Scissors()
        before = build_motion_snapshot(grasper, scissors)
        payload = {"grasper": {"base_position_cm": [1, 2, 3], "pitch_deg": 20,
                               "base_quaternion_xyzw": [1e308, 0, 0, 1e308]}}
        normalized = normalize_motion_input(payload, instruments={"grasper": grasper, "scissors": scissors})
        payload["grasper"]["base_position_cm"][0] = 99
        self.assertEqual(normalized["grasper"]["base_position_cm"], (1, 2, 3))
        self.assertAlmostEqual(np.linalg.norm(normalized["grasper"]["base_quaternion_xyzw"]), 1)
        self.assertEqual(build_motion_snapshot(grasper, scissors), before)

    def test_joint_limit_error_leaves_both_instruments_unchanged(self):
        grasper, scissors = Grasper(), Scissors()
        before = build_motion_snapshot(grasper, scissors)
        with self.assertRaises(ValueError):
            normalize_motion_input({"grasper": {"yaw_deg": 20}, "scissors": {"opening_deg": 100}},
                                   instruments={"grasper": grasper, "scissors": scissors})
        self.assertEqual(build_motion_snapshot(grasper, scissors), before)

    def test_legacy_input_paths_load_the_same_samples(self):
        root = Path(__file__).parent
        self.assertEqual(load_sequence(root / "sample_inputs.json"), load_sequence(MOTION_SAMPLE_INPUT_PATH))
        self.assertEqual(load_sequence(root / "external_scene_inputs.json"), load_sequence(EXTERNAL_SCENE_INPUT_PATH))

    def test_unrelated_same_named_file_is_not_redirected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample_inputs.json"
            path.write_text('{"dt_s":0.1,"stages":[]}', encoding="utf-8")
            self.assertEqual(load_sequence(path), {"dt_s": .1, "stages": []})

    def test_sequence_rejects_bad_timing_steps_and_fields(self):
        stage = {"name": "one", "steps": 1, "input": {}}
        for dt_s in (0, -1, True, float("nan")):
            with self.subTest(dt_s=dt_s), self.assertRaises(ValueError):
                validate_sequence({"dt_s": dt_s, "stages": [stage]})
        for steps in (0, -1, True, 1.5):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                validate_sequence({"dt_s": .1, "stages": [{**stage, "steps": steps}]})
        with self.assertRaises(ValueError):
            validate_sequence({"dt_s": .1, "stages": [{**stage, "input": {"unknown": {}}}]})

    def test_reader_accepts_bom_and_rejects_nonfinite_and_duplicate_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            path.write_text('{"label":"运动"}', encoding="utf-8-sig")
            self.assertEqual(read_json(path), {"label": "运动"})
            for content in ('{"v":NaN}', '{"v":Infinity}', '{"v":1,"v":2}'):
                path.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(ValueError):
                    read_json(path)

    def test_numpy_and_dataclass_output_round_trip(self):
        @dataclass
        class Feedback:
            nodes: np.ndarray
            value: np.float32
        feedback = Feedback(np.array([[1, 2, 3]], dtype=np.float32), np.float32(.5))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "output.json"
            write_json(path, {"feedback": feedback, "source": Path("source.json")})
            result = read_json(path)
        self.assertEqual(result, {"feedback": {"nodes": [[1.0, 2.0, 3.0]], "value": .5}, "source": "source.json"})
        self.assertEqual(to_json_value(feedback)["nodes"], [[1, 2, 3]])

    def test_invalid_output_does_not_overwrite_existing_record(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "output.json"
            original = '{"previous":true}\n'
            path.write_text(original, encoding="utf-8")
            with self.assertRaises(ValueError):
                write_json(path, {"bad": np.array([float("nan")])})
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_recording_metadata_and_snapshot_are_detached(self):
        state = {"angle": [1]}
        frames = [{"state": state}]
        record = build_recording(state, step=1, time_s=.1, frames=frames, history_limit_frames=100)
        state["angle"][0] = 99
        self.assertEqual(record["state"], {"angle": [1]})
        self.assertEqual(record["frames"][0]["state"], {"angle": [1]})
        json.dumps(record, allow_nan=False)
        with self.assertRaises(ValueError):
            build_recording({}, step=True, time_s=0, frames=[])

    def test_external_io_import_does_not_load_physics_or_driver(self):
        code = ("import sys; import HYC.senario_control.external_io; "
                "assert not any(name in sys.modules for name in "
                "('HYC.teacher_dependencies.endoscopic_tissue.native_backend','HYC.teacher_dependencies.endoscopic_tissue.grid',"
                "'HYC.senario_control.simulator','HYC.senario_control.instrument_driver'))")
        completed = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == "__main__":
    unittest.main()
