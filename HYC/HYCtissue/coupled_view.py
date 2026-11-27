"""Render the same tissue surface and actual HYC instrument transforms."""
import numpy as np

from HYC.HYCtissue.rendering import EndoscopicView, cylinder_between


class CoupledView(EndoscopicView):
    def __init__(self, settings, config, *, scene, width=960, height=720, observer_camera=None):
        self.config = config
        super().__init__(settings, width=width, height=height, supersample=1,
                         kidney=scene.shape, camera=scene.shot, observer_camera=observer_camera)
        # Replace only the two shaft meshes when the caller config changes length.
        for instrument, nodes, slot, geometry in (
            (config.grasper, self.grasper_body, 0, self.grasper_geometry),
            (config.scissors, self.scissors_body, 3, self.scissors_geometry.jaws),
        ):
            span = np.linalg.norm(np.array(instrument.pitch.origin_cm)+np.array(instrument.yaw.origin_cm))
            self.scene.visualizer.context.clear_debug_object(nodes[slot].mesh)
            nodes[slot] = self.add_part(cylinder_between((-instrument.shaft_length_cm, 0, 0),
                                                        (-span, 0, 0), geometry.shaft_radius), self.shaft)

    def update_frame(self, frame):
        if frame.surface is None:
            raise ValueError('Rendering requires include_surface=True')
        # This updates the original deforming/cut surface and original materials.
        super().update(frame.surface, frame.observation)
        for config, state, body, shaft_slot, wrist_nodes, jaws in (
            (self.config.grasper, frame.controls[0], self.grasper_body, 0, self.grasper_body[1:], self.grasper_jaws),
            (self.config.scissors, frame.controls[1], self.scissors_body, 3, self.scissors_body[:3], self.scissors_blades),
        ):
            pitch_origin = np.array(config.pitch.origin_cm)
            yaw_origin = np.array(config.yaw.origin_cm)
            for node, transform, offset in zip(wrist_nodes, state.actual[1:4],
                                              (pitch_origin+yaw_origin, yaw_origin, np.zeros(3))):
                origin = transform[:3, 3]+transform[:3, :3]@offset
                self.place((node,), origin, transform[:3, :3].T)
            shaft = state.actual[0]
            origin = shaft[:3, 3]+shaft[:3, :3]@(pitch_origin+yaw_origin)
            self.place((body[shaft_slot],), origin, shaft[:3, :3].T)
            for node, transform in zip(jaws, state.actual[4:6]):
                self.place((node,), transform[:3, 3], transform[:3, :3].T)
