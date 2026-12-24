import numpy as np


class KinematikaDobot:
    """FK dan IK geometrik buatan sendiri untuk Dobot Magician (tanpa simIK)."""

    def __init__(self, params):
        self.x_b = params["x_b"]
        self.y_b = params["y_b"]
        self.z_sh = params["z_sh"]
        self.L2 = params["L2"]
        self.L3 = params["L3"]
        self.L_ee = params["L_ee"]
        self.d_ee = params["d_ee"]
        self.limits = params["limits"]  # [(lo, hi), ...] dalam radian

    def fk(self, q):
        """Forward Kinematics: sudut sendi q [q1, q2, q3, (q4)] (rad) -> posisi tip [x, y, z] (m)."""
        q1, q2, q3 = float(q[0]), float(q[1]), float(q[2])
        r = self.L2 * np.sin(q2) + self.L3 * np.cos(q3) + self.L_ee
        x = self.x_b + r * np.sin(q1)
        y = self.y_b - r * np.cos(q1)
        z = self.z_sh + self.L2 * np.cos(q2) - self.L3 * np.sin(q3) - self.d_ee
        return np.array([x, y, z], dtype=float)

    def ik(self, p, q4=0.0):
        """Inverse Kinematics geometrik: posisi target [x, y, z] (m) -> sudut sendi [q1, q2, q3, q4] (rad)."""
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        dx = x - self.x_b
        dy = y - self.y_b

        # 1. Sudut putar base (motor1)
        q1 = np.arctan2(dx, -dy)
        r = np.hypot(dx, dy)

        # 2. Target posisi pergelangan relatif terhadap bahu
        r_w = r - self.L_ee
        z_w = z + self.d_ee - self.z_sh
        D = np.hypot(r_w, z_w)

        if D > (self.L2 + self.L3) or D < abs(self.L2 - self.L3):
            raise ValueError(f"Titik {p} di luar jangkauan mekanik Dobot (D={D:.4f} m)")

        # 3. Hukum Kosinus untuk sudut bahu (motor2, konfigurasi elbow-up)
        phi = np.arctan2(r_w, z_w)
        cos_alpha = (self.L2**2 + D**2 - self.L3**2) / (2.0 * self.L2 * D)
        cos_alpha = np.clip(cos_alpha, -1.0, 1.0)
        alpha = np.arccos(cos_alpha)
        q2 = phi - alpha

        # 4. Sudut absolut lengan depan (motor3)
        q3 = np.arctan2(self.L2 * np.cos(q2) - z_w, r_w - self.L2 * np.sin(q2))

        q = np.array([q1, q2, q3, float(q4)], dtype=float)

        # 5. Validasi terhadap batas sendi yang dibaca dari scene
        for i, (lo, hi) in enumerate(self.limits):
            if q[i] < lo - 1e-4 or q[i] > hi + 1e-4:
                raise ValueError(
                    f"motor{i+1} = {np.degrees(q[i]):.1f} deg di luar batas "
                    f"[{np.degrees(lo):.1f}, {np.degrees(hi):.1f}] deg untuk titik {p}"
                )
        return q