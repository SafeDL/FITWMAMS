"""Lanelet2 map coordinates and oriented vehicle geometry."""

import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Transformer


def read_lanelet2(path, *, origin):
    """Read OSM ways and relations in the recording's UTM zone 32N coordinates."""
    elements = ET.parse(path).getroot()
    vertices = elements.findall("node")
    transform = Transformer.from_crs(4326, 32632, always_xy=True)
    x, y = transform.transform([float(n.get("lon")) for n in vertices],
                               [float(n.get("lat")) for n in vertices])
    nodes = {int(n.get("id")): np.array((a - origin[0], b - origin[1]))
             for n, a, b in zip(vertices, x, y)}
    ways = {int(way.get("id")): tuple(int(node.get("ref")) for node in way.findall("nd"))
            for way in elements.findall("way")}
    return nodes, ways, elements.findall("relation")


def wrap(angle):
    """Wrap angle or angle array into [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def corners(pose, size):
    """Return counter-clockwise corners for (..., x/y/yaw) and (..., length/width)."""
    pose, size = np.asarray(pose), np.asarray(size)
    u = np.stack((np.cos(pose[..., 2]), np.sin(pose[..., 2])), axis=-1)
    v = np.stack((-u[..., 1], u[..., 0]), axis=-1)
    a, b = (u * size[..., :1] / 2)[..., None, :], (v * size[..., 1:] / 2)[..., None, :]
    return pose[..., None, :2] + a * np.array([1, -1, -1, 1])[:, None] + b * np.array([1, 1, -1, -1])[:, None]
