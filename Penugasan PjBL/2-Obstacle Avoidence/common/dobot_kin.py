"""Kinematika Dobot Magician (turunan sendiri, tanpa simIK/simOMPL).

Model bidang lengan (lihat docs/derivasi_dan_desain.md, bagian 1):

    q1 : yaw basis (rotasi terhadap sumbu z)
    q2 : sudut lengan atas terhadap vertikal
    q3 : sudut lengan bawah terhadap horizontal (absolut, berkat jajaran genjang)
    q4 : rotasi ujung (tidak memengaruhi posisi suction)

    r = L1 sin q2 + L2 cos q3 + r_off
    z = L1 cos q2 + L2 sin q3 + z_off
    p = ( r cos q1 , r sin q1 , z )

r_off = offset horizontal bahu->sumbu suction, z_off = tinggi bahu dikurangi turun suction.
Hanya r_off dan z_off yang teramati dari posisi ujung, jadi keduanya dipakai (bukan d, h, z0 terpisah).

Pemetaan sendi simulator -> model:  q_model = A q_sim + o   (A segitiga bawah, diagonal +-1).
Parameter (L1, L2, r_off, z_off, o, tanda A) diidentifikasi dari data simulator oleh fit_geometry(),
sehingga dimensi tidak diketik manual.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class Geometry:
    L1: float
    L2: float
    r_off: float
    z_off: float

    def to_dict(self):
        return asdict(self)


class JointMap:
    def __init__(self, A=None, o=None):
        self.A = np.eye(4) if A is None else np.asarray(A, float)
        self.o = np.zeros(4) if o is None else np.asarray(o, float)

    def to_model(self, q_sim):
        return self.A @ np.asarray(q_sim, float) + self.o

    def to_sim(self, q_model):
        return np.linalg.solve(self.A, np.asarray(q_model, float) - self.o)

    def to_dict(self):
        return {"A": self.A.tolist(), "o": self.o.tolist()}

    @staticmethod
    def from_dict(d):
        return JointMap(d["A"], d["o"])


# ---------------------------------------------------------------- FK / IK
def fk(q_model, g: Geometry):
    q1, q2, q3 = q_model[0], q_model[1], q_model[2]
    r = g.L1 * np.sin(q2) + g.L2 * np.cos(q3) + g.r_off
    z = g.L1 * np.cos(q2) + g.L2 * np.sin(q3) + g.z_off
    return np.array([r * np.cos(q1), r * np.sin(q1), z])


def fk_batch(Q_model, g: Geometry):
    Q = np.atleast_2d(Q_model)
    r = g.L1 * np.sin(Q[:, 1]) + g.L2 * np.cos(Q[:, 2]) + g.r_off
    z = g.L1 * np.cos(Q[:, 1]) + g.L2 * np.sin(Q[:, 2]) + g.z_off
    return np.stack([r * np.cos(Q[:, 0]), r * np.sin(Q[:, 0]), z], axis=1)


def ik_branches(p, g: Geometry):
    """Semua solusi IK (elbow-up dan elbow-down) dalam koordinat model. List kosong bila di luar jangkauan."""
    x, y, z = p
    q1 = np.arctan2(y, x)
    r = np.hypot(x, y) - g.r_off
    zz = z - g.z_off
    c = (r * r + zz * zz - g.L1**2 - g.L2**2) / (2 * g.L1 * g.L2)
    if abs(c) > 1.0:
        return []
    out = []
    for sgn in (-1.0, 1.0):
        delta = sgn * np.arccos(c)  # sudut lengan bawah relatif terhadap lengan atas (elevasi)
        a1 = np.arctan2(zz, r) - np.arctan2(g.L2 * np.sin(delta), g.L1 + g.L2 * np.cos(delta))
        out.append(np.array([q1, np.pi / 2 - a1, a1 + delta]))
    return out


def ik_select(p, g: Geometry, jmap: JointMap, lo_sim, hi_sim, q_ref_sim, tol=1e-6):
    """Pilih cabang IK yang masuk batas sendi dan terdekat dengan q_ref. Mengembalikan q_sim (4) atau None."""
    best, best_d = None, np.inf
    for qm in ik_branches(p, g):
        qm4 = np.append(qm, jmap.to_model(q_ref_sim)[3])
        q_sim = jmap.to_sim(qm4)
        # normalisasi 2*pi terhadap referensi agar tidak lompat
        q_sim[:3] = q_ref_sim[:3] + (q_sim[:3] - q_ref_sim[:3] + np.pi) % (2 * np.pi) - np.pi
        if np.any(q_sim[:3] < lo_sim[:3] - tol) or np.any(q_sim[:3] > hi_sim[:3] + tol):
            continue
        d = np.linalg.norm(q_sim[:3] - q_ref_sim[:3])
        if d < best_d:
            best, best_d = q_sim, d
    if best is not None:
        best[3] = q_ref_sim[3]
    return best


# ---------------------------------------------------------------- identifikasi
def _unpack(theta):
    return Geometry(abs(theta[0]), abs(theta[1]), theta[2], theta[3]), theta[4:7]


def _predict(theta, Q_sim, signs, c):
    g, o = _unpack(theta)
    q1 = signs[0] * Q_sim[:, 0] + o[0]
    q2 = signs[1] * Q_sim[:, 1] + o[1]
    q3 = signs[2] * Q_sim[:, 2] + c * Q_sim[:, 1] + o[2]
    return fk_batch(np.stack([q1, q2, q3], axis=1), g)


def _lm(theta0, Q_sim, P, signs, c, iters=60):
    theta, lam = theta0.copy(), 1e-2
    res = (_predict(theta, Q_sim, signs, c) - P).ravel()
    cost = res @ res
    for _ in range(iters):
        J = np.empty((res.size, theta.size))
        for k in range(theta.size):
            d = np.zeros_like(theta)
            d[k] = 1e-6
            J[:, k] = ((_predict(theta + d, Q_sim, signs, c) - P).ravel() - res) / 1e-6
        H = J.T @ J
        step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -J.T @ res)
        new = theta + step
        new_res = (_predict(new, Q_sim, signs, c) - P).ravel()
        new_cost = new_res @ new_res
        if new_cost < cost:
            theta, res, cost, lam = new, new_res, new_cost, lam * 0.3
            if np.linalg.norm(step) < 1e-10:
                break
        else:
            lam *= 10
            if lam > 1e8:
                break
    return theta, cost


def fit_geometry(Q_sim, P, init=(0.135, 0.147, 0.06, 0.05)):
    """Identifikasi Geometry dan JointMap dari pasangan (q sendi simulator, posisi ujung di frame basis).

    Q_sim : (N,4) posisi sendi simulator, P : (N,3) posisi ujung terukur pada frame basis.
    Mencoba semua kombinasi tanda sendi dan kopling q3<-q2 (-1,0,+1) dengan beberapa tebakan offset.
    Mengembalikan (Geometry, JointMap, rms_m).
    """
    Q_sim, P = np.asarray(Q_sim, float), np.asarray(P, float)
    best = (np.inf, None, None, None)
    offs = [0.0, np.pi / 2, np.pi, -np.pi / 2]
    for signs in itertools.product((1, -1), repeat=3):
        for c in (0, 1, -1):
            for o2, o3 in itertools.product(offs, offs):
                th0 = np.array([init[0], init[1], init[2], init[3], 0.0, o2, o3])
                th, cost = _lm(th0, Q_sim, P, signs, c)
                if cost < best[0]:
                    best = (cost, th, signs, c)
    cost, th, signs, c = best
    g, o = _unpack(th)
    A = np.eye(4)
    A[0, 0], A[1, 1], A[2, 2] = signs
    A[2, 1] = c
    jm = JointMap(A, np.array([o[0], o[1], o[2], 0.0]))
    return g, jm, float(np.sqrt(cost / len(P)))
