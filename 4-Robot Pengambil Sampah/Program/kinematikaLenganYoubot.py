import math
import numpy as np


class KinematikaLenganYouBot:
    """Forward Kinematics (FK) & Inverse Kinematics (IK) geometrik lengan 5-DOF KUKA youBot.
    Semua koordinat (x, y, z) dinyatakan dalam frame lokal robot (/youBot_ref):
    +X = kanan, +Y = depan, +Z = atas.
    """

    def __init__(self, batas_lengan_rad=None):
        # Parameter geometrik hasil kalibrasi scene (/youBot_ref saat q = [0,0,0,0,0])
        self.x0 = -0.0010
        self.y0 = 0.1662
        self.r0 = 0.0338
        self.z1 = 0.2459
        self.L2 = 0.1550
        self.L3 = 0.1348
        self.L4 = 0.1937

        if batas_lengan_rad is not None:
            self.batas = batas_lengan_rad
        else:
            self.batas = [
                (math.radians(-169.0), math.radians(169.0)),
                (math.radians(-65.0),  math.radians(90.0)),
                (math.radians(-151.0), math.radians(146.0)),
                (math.radians(-102.5), math.radians(102.5)),
                (math.radians(-165.0), math.radians(165.0)),
            ]

    def fk(self, q_rad):
        """Forward Kinematics: q = [q0, q1, q2, q3, q4] (rad) -> posisi GripperTip [x, y, z] (m)."""
        q0, q1, q2, q3, _ = [float(v) for v in q_rad]
        t1 = -q1
        t2 = -q2
        t3 = -q3

        r_tip = (
            self.r0
            + self.L2 * math.sin(t1)
            + self.L3 * math.sin(t1 + t2)
            + self.L4 * math.sin(t1 + t2 + t3)
        )
        z_tip = (
            self.z1
            + self.L2 * math.cos(t1)
            + self.L3 * math.cos(t1 + t2)
            + self.L4 * math.cos(t1 + t2 + t3)
        )

        x = self.x0 * math.cos(q0) - r_tip * math.sin(q0)
        y = self.y0 + self.x0 * math.sin(q0) + r_tip * math.cos(q0)
        return np.array([x, y, z_tip], dtype=float)

    def ik(self, p_target, pitch_deg=180.0, q4_rad=0.0, ke_belakang=False):
        """Inverse Kinematics geometrik 5-DOF."""
        x, y, z = [float(v) for v in p_target]
        dx = x - self.x0
        dy = y - self.y0

        if not ke_belakang:
            q0 = math.atan2(-dx, dy)
            r_target = math.hypot(dx, dy)
            phi = math.radians(pitch_deg)
        else:
            q0 = math.atan2(dx, -dy)
            r_target = -math.hypot(dx, dy)
            phi = -math.radians(abs(pitch_deg))

        rw = r_target - self.r0 - self.L4 * math.sin(phi)
        zw = z - self.z1 - self.L4 * math.cos(phi)

        d2 = rw * rw + zw * zw
        cos_t2 = (d2 - self.L2**2 - self.L3**2) / (2.0 * self.L2 * self.L3)
        if abs(cos_t2) > 1.0001:
            raise ValueError(
                f"Target {p_target} (pitch={pitch_deg} deg) di luar jangkauan lengan (cos_t2={cos_t2:.3f})."
            )
        cos_t2 = max(-1.0, min(1.0, cos_t2))

        kandidat = []
        for sign in (+1.0, -1.0):
            t2 = sign * math.acos(cos_t2)
            k1 = self.L2 + self.L3 * math.cos(t2)
            k2 = self.L3 * math.sin(t2)
            t1 = math.atan2(rw, zw) - math.atan2(k2, k1)
            t3 = phi - t1 - t2

            q = np.array([q0, -t1, -t2, -t3, float(q4_rad)], dtype=float)
            dalam_batas = all(
                (lo - 1e-3) <= val <= (hi + 1e-3)
                for val, (lo, hi) in zip(q, self.batas)
            )
            if dalam_batas:
                kandidat.append(q)

        if not kandidat:
            raise ValueError(
                f"Tidak ada solusi IK dalam batas sendi untuk target {p_target} (pitch={pitch_deg} deg)."
            )
        return kandidat[0]