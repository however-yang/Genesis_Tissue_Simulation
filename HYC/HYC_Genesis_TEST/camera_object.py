"""A visible camera body and viewing cone driven by the real Genesis scene camera."""
from dataclasses import dataclass

import numpy as np

import cv2
import trimesh

from genesis.ext import pyrender

from HYC.senario_control.external_io.motion_input import finite_vector


@dataclass(frozen=True)
class CameraObjectState:
    position_m: list[float]
    lookat_m: list[float]
    body_transform: list[list[float]]
    observer_position_m: list[float]
    observer_lookat_m: list[float]
    view_mode: str


class SceneCameraObject:
    """Keep a camera model at the optical centre; draw its viewing cone up to its look-at target."""

    def __init__(self, view, default_pose):
        if view.observer_camera is None:
            raise ValueError("Build an observer camera before creating the scene camera model")
        self.view = view
        self.camera = view.camera
        self.observer = view.observer_camera
        self.default_pose = default_pose
        self.default_up = self.camera.up.copy()
        self.mode = "observer"
        body = trimesh.creation.box(extents=(.014, .009, .012))
        body.vertices += (0, 0, .010)
        lens = trimesh.creation.cylinder(radius=.0035, height=.004, sections=24)
        lens.vertices += (0, 0, .002)
        self.body_points = np.concatenate((body.vertices, lens.vertices))
        teal = pyrender.MetallicRoughnessMaterial(baseColorFactor=(.08, .55, .75, 1),
                                                emissiveFactor=(.04, .16, .22), metallicFactor=.15, roughnessFactor=.5)
        dark = pyrender.MetallicRoughnessMaterial(baseColorFactor=(.04, .06, .08, 1), roughnessFactor=.4)
        wire = pyrender.MetallicRoughnessMaterial(baseColorFactor=(.08, .7, .95, 1),
                                                emissiveFactor=(.04, .25, .35), roughnessFactor=1)
        gold = pyrender.MetallicRoughnessMaterial(baseColorFactor=(1, .7, .1, 1),
                                                emissiveFactor=(.4, .25, .02), roughnessFactor=1)
        self.body = view.add_part(body, teal, marker=True)
        self.lens = view.add_part(lens, dark, marker=True)
        half_height = np.tan(np.deg2rad(self.camera.fov / 2))
        half_width = half_height * self.camera.aspect_ratio
        self.frustum_points = np.array(((0, 0, 0), (-half_width, -half_height, -1),
                                       (half_width, -half_height, -1), (half_width, half_height, -1),
                                       (-half_width, half_height, -1)))
        edges = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1))
        segments = [trimesh.creation.cylinder(radius=.0025, segment=self.frustum_points[[a, b]], sections=8)
                    for a, b in edges]
        self.frustum = view.add_part(trimesh.util.concatenate(segments), wire, marker=True)
        axis = trimesh.creation.cylinder(radius=.0025, segment=((0, 0, 0), (0, 0, -1)), sections=8)
        self.axis = view.add_part(axis, gold, marker=True)
        target = trimesh.creation.icosphere(subdivisions=2, radius=.012)
        target.vertices += (0, 0, -1)
        self.target = view.add_part(target, gold, marker=True)
        self.nodes = (self.body, self.lens, self.frustum, self.axis, self.target)
        self.sync()

    def set_pose(self, position_m, lookat_m):
        position = finite_vector(position_m, 3, "camera position_m")
        lookat = finite_vector(lookat_m, 3, "camera lookat_m")
        if np.linalg.norm(np.array(position) - lookat) < 1e-9:
            raise ValueError("Camera position and look-at target must be different")
        self.camera.set_pose(pos=position, lookat=lookat, up=self.default_up)
        self.sync()

    def reset(self):
        self.set_pose(*self.default_pose)

    def sync(self):
        pose = self.camera.transform
        distance = np.linalg.norm(self.camera.lookat - pose[:3, 3])
        cone_pose = pose.copy()
        cone_pose[:3, :3] *= distance
        context = self.view.scene.visualizer.context
        with self.view.scene.visualizer.viewer_lock:
            for node in (self.body, self.lens):
                context.set_node_pose(node, pose)
            for node in (self.frustum, self.axis, self.target):
                context.set_node_pose(node, cone_pose)

    def bounds(self):
        pose = self.camera.transform
        distance = np.linalg.norm(self.camera.lookat - pose[:3, 3])
        points = np.concatenate((self.body_points, self.frustum_points * distance))
        return points @ pose[:3, :3].T + pose[:3, 3]

    def set_visible(self, visible):
        context = self.view.scene.visualizer.context
        with self.view.scene.visualizer.viewer_lock:
            for node in self.nodes:
                if node.mesh.is_visible != visible:
                    context._scene.remove_node(node)
                    node.mesh.is_visible = visible
                    context._scene.add_node(node)

    def render_camera(self):
        self.sync()
        self.set_visible(False)
        return self.view.render()[0]

    def render_observer(self):
        self.sync()
        self.set_visible(True)
        self.view.update_lamp()
        rgb, _, _, _ = self.observer.render(rgb=True, force_render=True)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def handle_key(self, key):
        if key == ord("v"):
            self.mode = "camera" if self.mode == "observer" else "observer"
        elif key == ord("r"):
            self.reset()
        else:
            keys = (ord("a"), ord("d"), ord("w"), ord("s"), ord("["), ord("]"))
            offsets = ((-.005, 0, 0), (.005, 0, 0), (0, .005, 0), (0, -.005, 0), (0, 0, -.005), (0, 0, .005))
            if key in keys:
                offset = offsets[keys.index(key)]
                self.set_pose((self.camera.pos + offset).tolist(), self.camera.lookat.tolist())

    def state(self):
        return CameraObjectState(self.camera.pos.tolist(), self.camera.lookat.tolist(), self.body.matrix.tolist(),
                                 self.observer.pos.tolist(), self.observer.lookat.tolist(), self.mode)
