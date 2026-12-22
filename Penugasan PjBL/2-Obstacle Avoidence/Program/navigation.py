"""Algoritma navigasi Soal 2 (murni matematika, tanpa simulator -> bisa diuji offline).

Isi:
  - transformasi titik sonar sensor->robot (MP1)
  - kinematika diferensial (v, w) <-> kecepatan roda
  - go-to-goal / pose control (SKC M4): v = K1 rho max(0, cos alpha), w = K2 alpha
  - Artificial Potential Field (APF)
  - wall-following gaya Bug2 untuk lolos dari jalan buntu (rintangan U)
  - Navigator: APF sebagai mode utama, pindah ke Bug2 bila terdeteksi terjebak
Semua perhitungan arah/gaya dilakukan di FRAME ROBOT (x maju, y kiri).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- MP1: sonar -> frame robot
def sonar_points_robot(T_sensor_to_robot, point_sensor):
    """T: matriks homogen 4x4 (atau 3x4) sensor->robot, point_sensor: (3,) titik deteksi di frame sensor."""
    T = np.asarray(T_sensor_to_robot, float).reshape(-1, 4)[:3]
    return T[:, :3] @ np.asarray(point_sensor, float) + T[:, 3]


# ---------------------------------------------------------------- kinematika diferensial
def unicycle_to_wheels(v, w, R, L, phi_max=None):
    """(v, w) -> (phi_kiri, phi_kanan) [rad/s]; R jari-jari roda, L jarak antar-roda. Skala seragam saat saturasi."""
    pl, pr = (2 * v - w * L) / (2 * R), (2 * v + w * L) / (2 * R)
    if phi_max is not None:
        s = max(abs(pl), abs(pr), 1e-9) / phi_max
        if s > 1:
            pl, pr = pl / s, pr / s
    return pl, pr


def wheels_to_unicycle(pl, pr, R, L):
    return R * (pr + pl) / 2, R * (pr - pl) / L


# ---------------------------------------------------------------- parameter
@dataclass
class NavParams:
    name: str = "apf_bug2"
    use_bug2: bool = True
    v_max: float = 0.35
    w_max: float = 1.8
    k_rho: float = 0.8           # K1 pose control
    k_alpha: float = 2.0         # K2
    goal_tol: float = 0.12       # m
    # APF
    k_att: float = 1.0
    eta: float = 0.08            # gain repulsif
    rho0: float = 0.7            # jarak pengaruh rintangan [m]
    f_rep_max: float = 4.0
    # keselamatan
    d_stop: float = 0.05         # jarak muka-robot-ke-rintangan yang membuat v -> 0
    d_slow: float = 0.35
    # deteksi terjebak
    stuck_window: float = 5.0    # s
    stuck_eps: float = 0.06      # m kemajuan minimum per window
    # Bug2 / wall-follow
    d_follow: float = 0.45       # jarak ke dinding [m] (diukur dari pusat robot)
    k_r: float = 3.0             # gain koreksi radial (jaga jarak ke dinding)
    k_a: float = 2.5             # gain heading wall-follow
    v_wall: float = 0.25
    k_vortex: float = 0.8        # komponen putar APF (memecah simetri head-on)
    m_eps: float = 0.12          # toleransi jarak ke garis-m
    leave_gain: float = 0.15     # harus lebih dekat ke goal daripada titik-hit sebesar ini
    min_wall_time: float = 2.0
    r_body: float = 0.22         # jari-jari badan efektif (P3DX ~0.2 m), diukur dari scene


class Mode(Enum):
    GOAL = "goal"
    WALL = "wall"


# ---------------------------------------------------------------- APF
def apf_force(goal_r, pts_r, p: NavParams, vortex_sign: float = 1.0):
    """Gaya total di frame robot. goal_r: vektor ke goal (2,), pts_r: (N,2) titik rintangan.
    Komponen vortex (tegak lurus gaya repulsif) memecah simetri saat rintangan tepat di antara robot dan goal."""
    d = np.linalg.norm(goal_r)
    f_att = p.k_att * goal_r / max(d, 1e-9) * min(1.0, d / 0.5)
    f_rep = np.zeros(2)
    if len(pts_r):
        rho = np.linalg.norm(pts_r, axis=1)
        m = (rho < p.rho0) & (rho > 1e-3)
        if m.any():
            rr, uu = rho[m], -pts_r[m] / rho[m, None]          # arah menjauhi rintangan
            mag = p.eta * (1.0 / rr - 1.0 / p.rho0) / rr**2
            f_rep = (mag[:, None] * uu).sum(axis=0)
            n = np.linalg.norm(f_rep)
            if n > p.f_rep_max:
                f_rep *= p.f_rep_max / n
    f_vort = np.zeros(2)
    n = np.linalg.norm(f_rep)
    if n > 1e-9:
        f_vort = p.k_vortex * n * vortex_sign * np.array([-f_rep[1], f_rep[0]]) / n
    return f_att + f_rep + f_vort, f_att, f_rep


def front_clearance(pts_r, half_angle=np.deg2rad(35), r_body=0.0):
    if len(pts_r) == 0:
        return np.inf
    ang = np.arctan2(pts_r[:, 1], pts_r[:, 0])
    m = np.abs(ang) < half_angle
    return float(np.linalg.norm(pts_r[m], axis=1).min() - r_body) if m.any() else np.inf


# ---------------------------------------------------------------- wall following (satu sisi, simetri via cermin y)
def wall_follow_cmd(pts_r, side: int, p: NavParams):
    """Wall-following vector-field. side=+1 dinding di kiri, -1 di kanan. Mengembalikan (v, w, ada_dinding).

    Arah tujuan u = tangen dinding + koreksi radial menuju jarak d_follow.
    n = arah ke pusat titik terdekat; tangen = n diputar -90 deg (kiri) / +90 deg (kanan).
    Sudut cekung (dinding di depan) -> tangen menunjuk menjauh; sudut cembung -> n berputar mengikuti tikungan.
    """
    pts_r = pts_r[pts_r[:, 1] * side > -0.1] if len(pts_r) else pts_r     # abaikan rintangan di sisi berlawanan
    if len(pts_r) == 0:                                                # dinding hilang: cari dengan berbelok ke sisinya
        return 0.6 * p.v_wall, side * 0.5 * p.w_max, False
    rho = np.linalg.norm(pts_r, axis=1)
    near = pts_r[rho < rho.min() + 0.15]
    c = near.mean(axis=0)
    d = float(np.linalg.norm(c))
    n = c / max(d, 1e-9)
    t = np.array([n[1], -n[0]]) if side > 0 else np.array([-n[1], n[0]])
    u = t + float(np.clip(p.k_r * (d - p.d_follow), -1.5, 1.5)) * n
    e = float(np.arctan2(u[1], u[0]))
    if abs(e) > 0.8 * np.pi:                                           # tujuan di belakang: putar menjauhi dinding (tanpa bolak-balik)
        e = -side * abs(e)
    w = float(np.clip(p.k_a * e, -p.w_max, p.w_max))
    v = p.v_wall * max(0.0, np.cos(e))
    return v, w, True


# ---------------------------------------------------------------- Navigator
class Navigator:
    def __init__(self, params: NavParams):
        self.p = params
        self.mode = Mode.GOAL
        self.goal = None
        self.hist: list[tuple[float, float]] = []
        self.stats = dict(wall_entries=0)
        self.vsign = 1.0

    def set_goal(self, goal_xy, start_xy, t):
        self.goal = np.asarray(goal_xy, float)
        self.start = np.asarray(start_xy, float)
        self.mode = Mode.GOAL
        self.hist = [(t, float(np.linalg.norm(self.goal - self.start)))]
        self.t_ref, self.d_ref = t, float(np.linalg.norm(self.goal - self.start))

    # --- helper
    def _goal_r(self, pose):
        d = self.goal - pose[:2]
        c, s = np.cos(pose[2]), np.sin(pose[2])
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])

    def _dist_mline(self, xy):
        a, b = self.start, self.goal
        ab = b - a
        n = np.linalg.norm(ab)
        return abs(ab[0] * (xy[1] - a[1]) - ab[1] * (xy[0] - a[0])) / max(n, 1e-9)

    def reached(self, pose):
        return float(np.linalg.norm(self.goal - pose[:2])) < self.p.goal_tol

    def _safety(self, v, pts_r):
        fc = front_clearance(pts_r, np.deg2rad(40), self.p.r_body)
        k = np.clip((fc - self.p.d_stop) / max(self.p.d_slow - self.p.d_stop, 1e-9), 0.0, 1.0)
        return v * k

    def _choose_side(self, pts_r, goal_r):
        """Sisi dinding: sisi tempat rintangan terdekat berada; bila tepat di depan, ambil sisi yang berlawanan dengan goal."""
        if len(pts_r):
            rho = np.linalg.norm(pts_r, axis=1)
            c = pts_r[rho < rho.min() + 0.15].mean(axis=0)
            if abs(c[1]) > 0.1:
                return +1 if c[1] > 0 else -1
        return -1 if goal_r[1] > 0 else +1

    # --- satu langkah kendali
    def step(self, pose, pts_r, t):
        p = self.p
        pose = np.asarray(pose, float)
        dist = float(np.linalg.norm(self.goal - pose[:2]))
        goal_r = self._goal_r(pose)

        if self.mode is Mode.GOAL:
            if dist < self.d_ref - p.stuck_eps:                         # ada kemajuan -> reset jendela
                self.t_ref, self.d_ref = t, dist
            f, f_att, f_rep = apf_force(goal_r, pts_r, p, self.vsign)
            nr = np.linalg.norm(f_rep)
            if nr > 1e-9:                                               # histeresis arah vortex: ikut sisi goal
                dot = (-f_rep[1] * f_att[0] + f_rep[0] * f_att[1]) / (nr * max(np.linalg.norm(f_att), 1e-9))
                if abs(dot) > 0.3:
                    self.vsign = 1.0 if dot > 0 else -1.0
            err = np.arctan2(f[1], f[0])
            w = float(np.clip(p.k_alpha * err, -p.w_max, p.w_max))
            v = min(p.v_max, p.k_rho * dist) * max(0.0, np.cos(err))
            v = self._safety(v, pts_r)
            fc = front_clearance(pts_r, np.deg2rad(40), p.r_body)
            stuck = (t - self.t_ref > p.stuck_window) and (fc < p.rho0 + 0.2)
            if p.use_bug2 and stuck:
                self.mode, self.t_hit = Mode.WALL, t
                self.hit, self.d_hit = pose[:2].copy(), dist
                self.side = self._choose_side(pts_r, goal_r)
                self.stats["wall_entries"] += 1
            return v, w, dict(mode="goal", dist=dist, f=np.linalg.norm(f))

        # ---- mode WALL (Bug2)
        v, w, _ = wall_follow_cmd(pts_r, self.side, p)
        v = self._safety(v, pts_r)
        on_m = self._dist_mline(pose[:2]) < p.m_eps
        closer = dist < self.d_hit - p.leave_gain
        ang_g = np.arctan2(goal_r[1], goal_r[0])
        clear = True
        if len(pts_r):
            a = np.arctan2(pts_r[:, 1], pts_r[:, 0])
            r = np.linalg.norm(pts_r, axis=1)
            clear = not np.any((np.abs(wrap(a - ang_g)) < np.deg2rad(25)) & (r < p.d_follow + 0.35))
        if on_m and closer and clear and (t - self.t_hit) > p.min_wall_time:
            self.mode = Mode.GOAL
            self.t_ref, self.d_ref = t, dist
        return v, w, dict(mode="wall", dist=dist, side=self.side)
