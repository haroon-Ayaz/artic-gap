"""Dynamic approach population with fixed padded observation export."""

import json

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from artic_gap.marl.social import R, social
from artic_gap.metrics.geometry import ttc
from artic_gap.sim.calibrate import input_file
from artic_gap.vehicles.artic import FR, D, bodies, box, unit

ACC = np.array([-5.0, -3.0, -1.0, 0.0, 0.75, 1.5, 2.5])
N = 16
DIM = 13


class Approach(ParallelEnv):
    metadata = {"name": "artic_gap_v1"}

    def __init__(self, split="train", mode="svo", scale=1, seconds=120, params=None, extra=()):
        try:
            import libsumo as sim
        except ImportError:
            import traci as sim
        self.sim = sim
        self.split = split
        self.mode = mode
        self.scale = scale
        self.seconds = seconds
        self.params = (
            json.load(open("results/calibration.json"))["params"] if params is None else params
        )
        self.extra = extra
        self.running = False
        self.possible_agents = [
            str(d["id"]) for d in json.load(open(f"data/{split}.json"))[1] + list(extra)
        ]
        self.hist = np.array(json.load(open("results/svo.json"))["histogram"])
        self.obs_space = spaces.Box(-np.inf, np.inf, (DIM,), dtype=np.float32)
        self.act_space = spaces.Discrete(7)

    def observation_space(self, agent):
        return self.obs_space

    def action_space(self, agent):
        return self.act_space

    def reset(self, seed=0, options=None):
        self.close()
        self.rng = np.random.default_rng(seed)
        cmd, _, _ = input_file(self.split, self.params, seed, self.scale, self.extra)
        self.sim.start(cmd)
        self.running = True
        self.t = 0.0
        self.phi = {}
        self.prev = {}
        self.art = {}
        self.agents = []
        self.done = False
        self.sim.simulationStep()
        self.t = 0.2
        obs = self.observe()
        return obs, {i: {} for i in obs}

    def close(self):
        if self.running:
            self.sim.close()
        self.running = False

    def observe(self):
        v = self.sim.vehicle
        self.state_map = {}
        self.agents = []
        for i in self.sim.vehicle.getIDList():
            p = np.asarray(v.getPosition(i))
            h = np.deg2rad(90 - v.getAngle(i))
            speed = v.getSpeed(i)
            edge = v.getRoadID(i)
            length = v.getLength(i)
            dist = self.sim.lane.getLength(v.getLaneID(i)) - v.getLanePosition(i)
            b = h
            if length > 10:
                prev = self.art.get(i, (p - FR * unit(h), h, h))
                rear = p - FR * unit(h)
                dp = rear - prev[0] + D * (unit(h) - unit(prev[1]))
                b = prev[2] + dp @ unit(prev[2] + np.pi / 2) / 7.7
                self.art[i] = (rear, h, b)
            elif (
                edge.startswith("i")
                and dist < 35
                and len(self.agents) < N
                and (self.split != "transfer" or edge == "i1")
            ):
                self.agents.append(i)
                if i not in self.phi:
                    self.phi[i] = (
                        np.deg2rad(self.rng.choice(91, p=self.hist / self.hist.sum()))
                        if self.mode == "svo"
                        else (1.4 if self.mode == "prosocial" else 0.0)
                    )
            self.state_map[i] = (p, h, speed, edge, length, dist, b)
        self.obs = {}
        self.nearest = {}
        for i in self.agents:
            p, h, s, edge, length, d, b = self.state_map[i]
            queue = sum(1 for j, q in self.state_map.items() if q[3] == edge and q[5] < d)
            others = sorted(
                (np.linalg.norm(q[0] - p), j)
                for j, q in self.state_map.items()
                if q[3] != edge and not q[3].startswith("o")
            )
            self.nearest[i] = [j for r, j in others if r <= R["radius"]]
            x = [s / 15, v.getAcceleration(i) / 5, d / 35, queue / 5, self.phi[i] / 1.57]
            for r, j in others[:2]:
                _, a, vj, _, lj, _, bj = self.state_map[j]
                x.extend([r / 40, vj / 15, float(lj > 10), abs(np.sin(a - bj))])
            self.obs[i] = np.array(x + [0.0] * (DIM - len(x)), np.float32)
        return self.obs

    def padded(self):
        x = np.zeros((N, DIM), np.float32)
        for k, i in enumerate(self.agents):
            x[k] = self.obs[i]
        return x, np.arange(N) < len(self.agents)

    def polygons(self, i):
        p, h, s, edge, length, d, b = self.state_map[i]
        return (
            bodies(p - FR * unit(h), h, b)
            if length > 10
            else [box(p - length / 2 * unit(h), h, length, 1.8)]
        )

    def risk(self, i, j):
        a = self.state_map[i]
        b = self.state_map[j]
        return min(
            ttc(p, a[2] * unit(a[1]), q, b[2] * unit(b[1]))
            for p in self.polygons(i)
            for q in self.polygons(j)
        )

    def step(self, actions):
        old = list(self.agents)
        rewards = {}
        for i in old:
            v = self.state_map[i][2]
            a = ACC[actions[i]] if i in actions else 0
            if i in actions:
                self.sim.vehicle.setAcceleration(i, float(a), 0.2)
            risks = [self.risk(i, j) for j in self.nearest[i]]
            danger = min(risks, default=np.inf)
            cost = R["near"] * (danger < 1.5) + R["collision"] * (danger == 0)
            own = (
                R["progress"] * v / 15
                - R["time"]
                - cost
                - R["jerk"] * abs(a - self.prev.get(i, 0)) / 0.2
            )
            others = (
                np.mean(
                    [
                        self.state_map[j][2] / 15
                        - R["near"] * (r < 1.5)
                        - R["collision"] * (r == 0)
                        for j, r in zip(self.nearest[i], risks)
                    ]
                )
                if risks
                else 0.0
            )
            rewards[i] = float(social(own, others, self.phi[i]))
            self.prev[i] = a
        self.sim.simulationStep()
        self.t = round(self.t + 0.2, 2)
        obs = self.observe()
        self.done = self.t >= self.seconds or self.sim.simulation.getMinExpectedNumber() == 0
        term = {i: i not in obs for i in old}
        trunc = {i: self.done and i in obs for i in old}
        if self.done:
            self.agents = []
            obs = {}
        return obs, rewards, term, trunc, {i: {} for i in old}
