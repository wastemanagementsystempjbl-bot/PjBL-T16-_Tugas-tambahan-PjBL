"""Primitif gerak lengan (MoveJ, MoveL, move_above, tracking) di atas kelas Robot. Tanpa panggilan simulator langsung."""
from __future__ import annotations

import numpy as np

from . import trajectory as T


class MotionError(RuntimeError):
    pass


class ArmMotion:
    """Mixin controller: butuh self.r (Robot), self.cfg (CART_V, CART_A), self.p (v_scale, profile)."""

    def movej(self, q1):
        r, v = self.r, self.p["v_scale"]
        q0 = r.get_q()
        Tm = T.duration(q1 - q0, r.vmax * v, r.amax * v * v, self.p["profile"])
        t, Q = T.sample_joint(q0, q1, Tm, r.dt, self.p["profile"])
        r.execute(t, Q)
        r.hold(Q[-1], tol=3e-3, max_s=1.5)  # pastikan sampai sebelum gerak berikutnya

    def movel(self, p1):
        r, v = self.r, self.p["v_scale"]
        p0 = r.fk()
        Tm = T.duration(np.linalg.norm(np.asarray(p1) - p0), self.cfg.CART_V * v, self.cfg.CART_A * v * v,
                        self.p["profile"])
        t, P = T.sample_linear(p0, p1, Tm, r.dt, self.p["profile"])
        q_prev, Q = r.get_q(), []
        for p in P:
            q = r.ik(p, q_prev)
            if q is None:
                raise MotionError(f"IK gagal di {np.round(p, 4)}")
            Q.append(q)
            q_prev = q
        r.execute(t, np.array(Q))
        r.hold(Q[-1])  # MoveL dipakai untuk gerak presisi (ambil/letak)

    def move_above(self, p, h):
        q = self.r.ik(np.asarray(p) + [0, 0, h], self.r.get_q())
        if q is None:
            raise MotionError(f"titik di luar jangkauan: {np.round(p, 4)}")
        self.movej(q)

    def track(self, target_fn, end_offset, Tm):
        """Gerak mengikuti target bergerak (mis. balok di sabuk). target_fn(t_sim) -> posisi target (3,).
        Offset awal (ujung - target) dipadukan halus ke end_offset dengan profil s(tau): tanpa lompatan."""
        r = self.r
        t0 = r.time()
        delta0 = r.fk() - target_fn(t0)
        n = max(int(np.ceil(Tm / r.dt)), 1)
        q_prev, Q = r.get_q(), []
        for k in range(1, n + 1):
            s = float(T.profile(k / n, self.p["profile"]))
            p = target_fn(t0 + k * r.dt) + (1 - s) * delta0 + s * np.asarray(end_offset, float)
            q = r.ik(p, q_prev)
            if q is None:
                raise MotionError(f"IK gagal (tracking) di {np.round(p, 4)}")
            Q.append(q)
            q_prev = q
        r.execute(np.arange(n) * r.dt, np.array(Q))

    def cart_time(self, dist, extra=0.0):
        v = self.p["v_scale"]
        return T.duration(dist, self.cfg.CART_V * v, self.cfg.CART_A * v * v, self.p["profile"]) + extra
