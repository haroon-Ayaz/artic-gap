"""Forward-only planar single-track model. Angles CCW from east in radians."""

import math
from pathlib import Path

import numpy as np
import shapely as sh
import yaml
from numba import njit

C = yaml.safe_load(Path("config/vehicles/artic_16_5.yaml").read_text())
L, D, B = C["wheelbase"], C["lead"], C["drawbar"]
FR, RE, W = C["front"], C["rear"], C["width"]
TAIL, TL = C["pin_to_tail"], C["trailer_length"]
LIMIT, RATE = C["max_steer"], C["steer_rate"]


@njit(cache=True)
def advance(x, y, h, b, v, delta, dt):
    if v < 0:
        raise ValueError("reverse unsupported")
    omega = v * math.tan(min(LIMIT, max(-LIMIT, delta))) / L
    a = h - b
    bd = (v * math.sin(a) + D * omega * math.cos(a)) / B
    half = a + 0.5 * dt * (omega - bd)
    return (
        x + v * dt * math.cos(h + 0.5 * omega * dt),
        y + v * dt * math.sin(h + 0.5 * omega * dt),
        h + dt * omega,
        b + dt * (v * math.sin(half) + D * omega * math.cos(half)) / B,
    )


@njit(cache=True)
def pursue(x, y, h, v, delta, dt, points):
    if v < 0:
        raise ValueError("reverse unsupported")
    ahead = 3.0 + 0.6 * v
    for px, py in points:
        dx, dy = px - x, py - y
        if dx * dx + dy * dy >= ahead * ahead and dx * math.cos(h) + dy * math.sin(h) > 0:
            break
    target = math.atan2(2 * L * (dy * math.cos(h) - dx * math.sin(h)), dx * dx + dy * dy)
    return max(-LIMIT, min(LIMIT, delta + max(-RATE * dt, min(RATE * dt, target - delta))))


def unit(h):
    return np.stack((np.cos(h), np.sin(h)), axis=-1)


def box(center, h, length, width):
    u = unit(h)
    n = unit(h + np.pi / 2)
    offsets = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]])
    return sh.polygons(
        center[..., None, :]
        + (
            u[..., None, :] * length * offsets[:, 0, None]
            + n[..., None, :] * width * offsets[:, 1, None]
        )
        / 2
    )


def bodies(rear, h, b):
    hitch = rear + D * unit(h)
    return box(rear + (FR - RE) / 2 * unit(h), h, FR + RE, W), box(
        hitch + (TL / 2 - TAIL) * unit(b), b, TL, W
    )


def steady(r):
    return np.sqrt(r * r + D * D - B * B)


@njit(cache=True)
def follow(p, h):
    # Integrate the nonholonomic constraint using successive observed hitch displacements.
    out = np.empty(len(h))
    out[0] = h[0]
    for j in range(1, len(h)):
        dx = p[j, 0] - p[j - 1, 0] + D * (math.cos(h[j]) - math.cos(h[j - 1]))
        dy = p[j, 1] - p[j - 1, 1] + D * (math.sin(h[j]) - math.sin(h[j - 1]))
        b = out[j - 1]
        mid = b + (-dx * math.sin(b) + dy * math.cos(b)) / (2 * B)
        out[j] = b + (-dx * math.sin(mid) + dy * math.cos(mid)) / B
    return out
