"""Constant-velocity, fixed-heading swept SAT for convex bodies."""

import numpy as np
from numba import njit
from shapely import get_coordinates


@njit(cache=True)
def sat(p, q, dx, dy, horizon):
    lo, hi = 0.0, horizon
    for poly in (p, q):
        for j in range(len(poly) - 1):
            a = poly[j + 1, 1] - poly[j, 1]
            b = poly[j, 0] - poly[j + 1, 0]
            amin, bmin = 1e12, 1e12
            amax, bmax = -1e12, -1e12
            for k in range(len(p) - 1):
                f = p[k, 0] * a + p[k, 1] * b
                amin, amax = min(amin, f), max(amax, f)
            for k in range(len(q) - 1):
                f = q[k, 0] * a + q[k, 1] * b
                bmin, bmax = min(bmin, f), max(bmax, f)
            v = dx * a + dy * b
            if abs(v) < 1e-9:
                if bmin > amax or amin > bmax:
                    return np.inf
            else:
                left, r = (bmin - amax) / v, (bmax - amin) / v
                lo = max(lo, min(left, r))
                hi = min(hi, max(left, r))
                if hi < lo:
                    return np.inf
    return lo


def ttc(p, v, q, w, horizon=5.0):
    dx, dy = np.subtract(v, w)
    return sat(get_coordinates(p), get_coordinates(q), dx, dy, horizon)


def pet(a, b):
    return max(0.0, max(a[0], b[0]) - min(a[1], b[1]))


def drac(closing, distance):
    return max(0.0, closing) ** 2 / (2 * max(0.01, distance))
