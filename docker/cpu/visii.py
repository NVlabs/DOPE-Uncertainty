"""CPU stand-in for the few visii calls used by this repository.

The real visii needs an NVIDIA driver even to be imported, although the
repository uses it only for quaternions, mesh vertices and rigid transforms.
"""
from types import SimpleNamespace

import numpy as np


def vec3(x, y=None, z=None):
    return np.array([x, x, x] if y is None else [x, y, z], dtype=float)


def vec4(x, y, z, w):
    return np.array([x, y, z, w], dtype=float)


def distance(a, b):
    return float(np.linalg.norm(a - b))


class quat:
    def __init__(self, w, x, y, z):
        self.w, self.x, self.y, self.z = (float(v) for v in (w, x, y, z))

    def __mul__(self, o):
        a, b = self, o
        return quat(a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
                    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                    a.w * b.y + a.y * b.w + a.z * b.x - a.x * b.z,
                    a.w * b.z + a.z * b.w + a.x * b.y - a.y * b.x)


def angleAxis(angle, axis):
    s = np.sin(angle / 2)
    return quat(np.cos(angle / 2), *(s * axis))


class _Matrix:
    def __init__(self, values):
        self.values = values

    def __mul__(self, vector):
        return self.values @ vector


class _Transform:
    def __init__(self):
        self.position, self.rotation, self.scale = np.zeros(3), quat(1, 0, 0, 0), np.ones(3)

    def set_position(self, value):
        self.position = value

    def set_rotation(self, value):
        self.rotation = value

    def set_scale(self, value):
        self.scale = value

    def get_local_to_world_matrix(self):
        q = self.rotation
        w, x, y, z = q.w, q.x, q.y, q.z
        out = np.eye(4)
        out[:3, :3] = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]) * self.scale
        out[:3, 3] = self.position
        return _Matrix(out)


class _Material:
    def _ignore(self, _value):
        """Appearance does not matter here."""

    set_metallic = set_transmission = set_roughness = _ignore


class _Mesh:
    def __init__(self, _name, path):
        points, corners = [], {}
        with open(path) as handle:
            for line in handle:
                if line.startswith("v "):
                    points.append([float(v) for v in line.split()[1:4]])
                elif line.startswith("f "):
                    corners.update(dict.fromkeys(line.split()[1:]))
        self.vertices = [points[int(c.split("/")[0]) - 1] for c in corners]

    def get_vertices(self):
        return self.vertices


class _Entity:
    def __init__(self, name, mesh, transform, material):
        self.name, self.mesh, self.transform, self.material = name, mesh, transform, material

    def get_mesh(self):
        return self.mesh

    def get_transform(self):
        return self.transform

    def get_material(self):
        return self.material


mesh = SimpleNamespace(create_from_obj=_Mesh)
transform = SimpleNamespace(create=lambda _name: _Transform())
material = SimpleNamespace(create=lambda _name: _Material())
entity = SimpleNamespace(create=_Entity)


def initialize_headless():
    """Nothing to start."""


def cleanup():
    """Nothing to stop."""
