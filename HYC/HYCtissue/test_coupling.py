"""Real GPU checks for single ownership of time, targets and actual feedback."""
import unittest
from unittest.mock import patch

import numpy as np

from HYC.teacher_dependencies.endoscopic_tissue.native_backend import NativeTissue
from HYC.senario_control.instrument_control.instruments import ArticulatedInstrument
from HYC.HYCtissue.coupling import CoupledSession, instrument_commands
from HYC.senario_control.instrument_driver import input_motion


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

    def test_external_receiver_shares_context_and_reset_invalidates_old_handle(self):
        from HYC.HYC_External_Driver import ExternalMotionDriver
        with ExternalMotionDriver(mode='coupled', scene='wall') as driver:
            context = driver.input_context
            self.assertIs(context, driver.session.input_context)
            self.assertIs(context, driver.session.driver.input_context)
            initial = driver.frame
            input_motion(driver, '{"grasper":{"pitch_deg":10,"linear_velocity_cm_s":[1,0,0]},"is_cutting":false}')
            states, count = driver.session.native.controls()
            self.assertEqual(count, initial.native_substeps)
            np.testing.assert_array_equal(states[0].angles_deg, initial.controls[0].angles_deg)
            with patch.object(ArticulatedInstrument, 'advance', side_effect=AssertionError('Python advanced')):
                frame = driver.step(include_surface=False)
            self.assertEqual(frame.native_substeps-initial.native_substeps, driver.session.settings.substeps)
            driver.session.reset()
            self.assertIsNot(driver.input_context, context)
            with self.assertRaises(RuntimeError):
                context.snapshot()
            self.assertEqual(driver.input_context.pending_snapshot['grasper'], {})
            self.assertEqual(driver.frame.step, 0)

    def test_native_step_failure_stops_session_instead_of_python_only_rollback(self):
        with CoupledSession('wall') as session:
            context = session.input_context
            original = session.native.check
            def fail_step(name, *args):
                if name == 'LCS_Step':
                    raise RuntimeError('Injected native step failure')
                return original(name, *args)
            with patch.object(session.native, 'check', side_effect=fail_step):
                with self.assertRaisesRegex(RuntimeError, 'Injected native step failure'):
                    session.step({'grasper': {'pitch_deg': 10}}, include_surface=False)
            self.assertTrue(session.native.closed)
            with self.assertRaises(RuntimeError):
                context.snapshot()
        self.assertFalse(NativeTissue.active_session)

    def test_surface_failure_after_real_physics_commit_stops_replay(self):
        with CoupledSession('wall') as session:
            initial = session.frame
            context = session.input_context
            committed = []
            original = session.native.step_hyc
            def record_commit(commands):
                result = original(commands)
                committed.append(result[2])
                return result
            with patch.object(session.native, 'step_hyc', side_effect=record_commit), \
                    patch.object(session.native, 'surface', side_effect=RuntimeError('Injected surface failure')):
                with self.assertRaisesRegex(RuntimeError, 'Injected surface failure'):
                    session.step({'grasper': {'pitch_deg': 10}})
            self.assertEqual(committed, [initial.native_substeps + session.settings.substeps])
            self.assertTrue(session.native.closed)
            with self.assertRaises(RuntimeError):
                session.step()
            with self.assertRaises(RuntimeError):
                context.pending_snapshot
        self.assertFalse(NativeTissue.active_session)


if __name__ == '__main__':
    unittest.main()
