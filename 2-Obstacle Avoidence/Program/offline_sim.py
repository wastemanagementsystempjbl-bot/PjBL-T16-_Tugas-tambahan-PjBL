"""Simulator 2D offline untuk memvalidasi algoritma navigasi tanpa CoppeliaSim.

BUKAN hasil CoppeliaSim: sonar berupa ray-casting ideal, roda dengan lag orde-1, badan lingkaran.
Tata letak 16 sonar di sini hanya fixture uji (mirip P3DX); pada robot nyata posisi/arah sonar dibaca dari scene.
"""
from __future__ import annotations

import numpy as np

from .navigation import unicycle_to_wheels, wheels_to_unicycle

SONAR_DEG = [90, 50, 30, 10, -10, -30, -50, -90, -90, -130, -150, -170, 170, 150, 130, 90]
R_BODY, R_WHEEL, TRACK, SONAR_MAX = 0.22, 0.0975, 0.331, 1.0


def _seg_hit(p, d, a, b):
    """Jarak sepanjang sinar p + s d (s>=0) ke segmen ab, atau inf."""
    e = b - a
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-12:
        return np.inf
    w = a - p
    s = (w[0] * e[1] - w[1] * e[0]) / den
    u = (w[0] * d[1] - w[1] * d[0]) / den
    return s if (s >= 0 and 0 <= u <= 1) else np.inf


def _circle_hit(p, d, c, r):
    f = p - c
    b = f @ d
    disc = b * b - (f @ f - r * r)
    if disc < 0:
        return np.inf
    s = -b - np.sqrt(disc)
    return s if s >= 0 else np.inf


def _dist_point_seg(p, a, b):
    e = b - a
    t = np.clip(((p - a) @ e) / (e @ e), 0, 1)
    return float(np.linalg.norm(p - (a + t * e)))


class OfflineRobot:
    dt = 0.05
    ARENA = 2.0

    def __init__(self, tau_wheel=0.15, noise=0.0, seed=0):
        self.tau, self.noise, self.rng = tau_wheel, noise, np.random.default_rng(seed)
        self.segs, self.circles = [], []
        self.t, self.pose_ = 0.0, np.zeros(3)
        self.phi = np.zeros(2)
        self.cmd = np.zeros(2)
        a = np.deg2rad(SONAR_DEG)
        self.s_pos = np.stack([R_BODY * np.cos(a), R_BODY * np.sin(a)], 1)
        self.s_ang = a

    def load_scenario(self, spec):
        A = self.ARENA
        self.segs = [(np.array(p), np.array(q)) for p, q in
                     [((-A, -A), (A, -A)), ((A, -A), (A, A)), ((A, A), (-A, A)), ((-A, A), (-A, -A))]]
        for cx, cy, sx, sy, yaw in spec["boxes"]:
            c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
            R = np.array([[c, -s], [s, c]])
            corners = [R @ np.array(v) + [cx, cy] for v in
                       [(-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)]]
            self.segs += [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
        self.circles = [(np.array([x, y]), r) for x, y, r in spec["plants"]]
        x, y, th = spec["start"]
        self.pose_ = np.array([x, y, np.deg2rad(th)])
        self.phi, self.cmd, self.t = np.zeros(2), np.zeros(2), 0.0

    # --- antarmuka Robot
    def time(self): return self.t
    def pose(self): return self.pose_.copy()

    def drive(self, v, w):
        self.cmd = np.array(unicycle_to_wheels(v, w, R_WHEEL, TRACK, 6.0))

    def step(self):
        self.phi += (self.cmd - self.phi) * (1 - np.exp(-self.dt / self.tau))
        v, w = wheels_to_unicycle(self.phi[0], self.phi[1], R_WHEEL, TRACK)
        x, y, th = self.pose_
        self.pose_ = np.array([x + v * np.cos(th + w * self.dt / 2) * self.dt,
                               y + v * np.sin(th + w * self.dt / 2) * self.dt, th + w * self.dt])
        self.t += self.dt

    def sonar_points(self):
        x, y, th = self.pose_
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s], [s, c]])
        out = []
        for pos, ang in zip(self.s_pos, self.s_ang):
            p = R @ pos + [x, y]
            d = R @ np.array([np.cos(ang), np.sin(ang)])
            r = min([_seg_hit(p, d, a, b) for a, b in self.segs] + [_circle_hit(p, d, cc, rr) for cc, rr in self.circles])
            if r < SONAR_MAX:
                r += self.rng.normal(0, self.noise) if self.noise else 0.0
                out.append(pos + r * np.array([np.cos(ang), np.sin(ang)]))   # titik di frame robot
        return np.array(out).reshape(-1, 2)

    def clearance(self):
        p = self.pose_[:2]
        d = [_dist_point_seg(p, a, b) - R_BODY for a, b in self.segs]
        d += [float(np.linalg.norm(p - c)) - r - R_BODY for c, r in self.circles]
        return min(d)
