import numpy as np


class KinematikaMecanum:
    """Kinematika Inverse & Forward penggerak holonomik 4 roda mecanum KUKA youBot."""

    def __init__(self, r_roda, lx, ly):
        self.r = float(r_roda)
        self.lx = float(lx)
        self.ly = float(ly)
        self.L = self.lx + self.ly

        # Matriks inverse kinematics: [w_FL, w_RL, w_RR, w_FR]^T = (1/r) * M * [v_maju, v_kanan, omega_ccw]^T
        self.M_ik = np.array([
            [-1.0, -1.0,  self.L],   # FL
            [-1.0, +1.0,  self.L],   # RL
            [-1.0, -1.0, -self.L],   # RR
            [-1.0, +1.0, -self.L],   # FR
        ], dtype=float) / self.r

        # Matriks forward kinematics (pseudo-inverse)
        self.M_fk = np.linalg.pinv(self.M_ik)

    def ik(self, v_maju, v_kanan, omega_ccw):
        """Input: v_maju (m/s), v_kanan (m/s), omega_ccw (rad/s). Output: [w_FL, w_RL, w_RR, w_FR] (rad/s)."""
        vel = np.array([v_maju, v_kanan, omega_ccw], dtype=float)
        return self.M_ik @ vel

    def fk(self, omega_roda):
        """Input: [w_FL, w_RL, w_RR, w_FR] (rad/s). Output: (v_maju, v_kanan, omega_ccw)."""
        v = self.M_fk @ np.asarray(omega_roda, dtype=float)
        return float(v[0]), float(v[1]), float(v[2])