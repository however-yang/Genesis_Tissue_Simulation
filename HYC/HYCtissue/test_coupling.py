"""Real GPU checks for single ownership of time, targets and actual feedback."""
import unittest
from unittest.mock import patch

import numpy as np

from HYC.teacher_dependencies.endoscopic_tissue.native_backend import NativeTissue
from HYC.senario_control.instrument_control.instruments import ArticulatedInstrument
from HYC.HYCtissue.coupling import CoupledSession, instrument_commands


class CouplingTests(unittest.TestCase):
    def test_gpu_owns_joint_advance_and_native_substeps(self):
        with patch.object(ArticulatedInstrument, 'advance', side_effect=AssertionError('CPU joint advanced')):
            with CoupledSession('wall') as session:
                initial = session.frame
                session.submit({'grasper': {'pitch_deg': 30}, 'scissors': {'roll_deg': -30}})
                states, count = session.native.controls()
                self.assertEqual(count, initial.native_substeps)
                np.testing.assert_array_equal(states[0].angles_deg, initial.controls[0].angles_deg)
                frame = session.step()
                self.assertEqual(frame.step, 1)
                self.assertEqual(frame.native_substeps-initial.native_substeps, session.settings.substeps)
                self.assertEqual(frame.time_s, session.settings.dt)
                self.assertAlmostEqual(frame.controls[0].angles_deg[1], session.grasper.pitch.config.max_speed_deg_s*session.settings.dt, places=5)
                self.assertAlmostEqual(frame.controls[1].angles_deg[0], -session.scissors.roll.config.max_speed_deg_s*session.settings.dt, places=5)
                for instrument, state in zip((session.grasper, session.scissors), frame.controls):
                    pose = instrument.pose()
                    expected = np.stack((pose.shaft, pose.roll, pose.pitch, pose.yaw, pose.upper_jaw, pose.lower_jaw))
                    np.testing.assert_allclose(state.commanded, expected, rtol=0, atol=2e-6)
                    np.testing.assert_allclose(state.actual[3, :3, 3], state.actual_hinge_cm, rtol=0, atol=2e-6)
                self.assertAlmostEqual(frame.controls[0].actual_gap_cm, frame.observation.jaw_gap, places=6)
                self.assertAlmostEqual(frame.controls[1].actual_gap_cm, frame.observation.scissors.gap, places=6)
                self.assertTrue(np.isfinite(frame.surface.vertices).all())
        self.assertFalse(NativeTissue.active_session)

    def test_invalid_input_preserves_pending_commands_and_gpu_state(self):
        with CoupledSession('wall') as session:
            session.submit({'grasper': {'pitch_deg': 20}})
            initial = session.frame
            with self.assertRaises(ValueError):
                session.step({'scissors': {'pitch_deg': 100}})
            with self.assertRaises(ValueError):
                session.step({'grasper': {'base_position_cm': [1e300, 0, 0]}})
            states, count = session.native.controls()
            self.assertEqual(count, initial.native_substeps)
            np.testing.assert_array_equal(states[0].angles_deg, initial.controls[0].angles_deg)
            commands = instrument_commands((session.grasper, session.scissors))
            commands[1].target_deg[1] = 100
            with self.assertRaisesRegex(RuntimeError, 'LCS_HYC_Submit failed'):
                session.native.check('LCS_HYC_Submit', commands)
            states, count = session.native.controls()
            self.assertEqual(count, initial.native_substeps)
            frame = session.step()
            self.assertAlmostEqual(frame.controls[0].targets_deg[1], 20)
            self.assertGreater(frame.controls[0].angles_deg[1], 0)
            self.assertEqual(frame.step, 1)

    def test_reset_recreates_physics_and_control_state(self):
        with CoupledSession('wall') as session:
            initial = session.frame
            session.step({'grasper': {'roll_deg': 30}, 'scissors': {'opening_deg': 30}, 'is_cutting': True})
            reset = session.reset()
            self.assertEqual(reset.step, 0)
            self.assertEqual(reset.native_substeps, initial.native_substeps)
            self.assertFalse(session.scissors.is_cutting)
            for before, after in zip(initial.controls, reset.controls):
                np.testing.assert_allclose(after.angles_deg, before.angles_deg, rtol=0, atol=1e-6)
                np.testing.assert_allclose(after.actual_hinge_cm, before.actual_hinge_cm, rtol=0, atol=1e-6)
            frame = session.step()
            self.assertEqual(frame.native_substeps-reset.native_substeps, session.settings.substeps)
        self.assertFalse(NativeTissue.active_session)


if __name__ == '__main__':
    unittest.main()
