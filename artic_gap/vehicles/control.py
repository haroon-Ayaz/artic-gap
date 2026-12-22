"""Couple an external steering controller to the SUMO longitudinal plan."""

import numpy as np

from artic_gap.vehicles.artic import FR, advance, pursue, unit


class Fleet:
    def __init__(self):
        self.states = {}

    def apply(self, env, automated=False):
        sim = env.sim
        for i, (p, h, v, edge, length, d, b) in env.state_map.items():
            if length <= 10 or not edge:
                continue
            if i not in self.states:
                route = sim.vehicle.getRoute(i)
                line = np.asarray([pt for e in route for pt in sim.lane.getShape(e + "_0")])
                rear = p - FR * unit(h)
                self.states[i] = (line, 0, (*rear, h, h), 0.0)
            line, k, state, steering = self.states[i]
            rear = np.array(state[:2])
            k += np.linalg.norm(line[k:] - rear, axis=1).argmin()
            steering = pursue(state[0], state[1], state[2], v, steering, 0.2, line[k:])
            if automated and int(i) >= 900:
                # Cap speed against predicted steering curvature before integration.
                v = min(
                    v, 4.8, np.sqrt(0.7 * 0.35 * 9.81 * 3.6 / max(0.001, abs(np.tan(steering))))
                )
            state = advance(state[0], state[1], state[2], state[3], max(0.0, v), steering, 0.2)
            self.states[i] = (line, k, state, steering)
            front = np.array(state[:2]) + FR * unit(state[2])
            if edge.startswith("o") and d < max(3.0, v * 0.4):
                continue
            sim.vehicle.moveToXY(
                i, "", -1, *front, angle=90 - np.rad2deg(state[2]), keepRoute=1, matchThreshold=50
            )
