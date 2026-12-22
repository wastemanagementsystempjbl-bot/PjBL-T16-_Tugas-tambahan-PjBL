import math
import numpy as np
from robot_youbot import RobotYouBot


def pos_lokal(sim, obj, ref):
    return np.array(sim.getObjectPosition(obj, ref), dtype=float)


def main():
    robot = RobotYouBot()
    robot.mulai()
    sim = robot.sim

    try:
        ref = robot.ref
        grip_j1 = sim.getObject(
            "/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/"
            "youBotArmJoint2/Rectangle9/youBotArmJoint3/Rectangle8/"
            "youBotArmJoint4/Rectangle7/youBotGripperJoint1"
        )

        # 1. Set semua 5 sendi ke 0 rad
        robot.kirim_sendi_lengan([0.0, 0.0, 0.0, 0.0, 0.0])
        robot.step(40)

        print("=== POSISI SENDI DI FRAME LOKAL (/youBot_ref) SAAT q = [0,0,0,0,0] ===")
        pts = []
        for i, j in enumerate(robot.arm_joints):
            p = pos_lokal(sim, j, ref)
            pts.append(p)
            print(f"  Joint{i}: ({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}) m")
        p_tip0 = pos_lokal(sim, grip_j1, ref)
        print(f"  GripperTip: ({p_tip0[0]:+.4f}, {p_tip0[1]:+.4f}, {p_tip0[2]:+.4f}) m")

        print("\n=== PANJANG LINK ANTAR SENDI ===")
        for i in range(4):
            d = np.linalg.norm(pts[i + 1] - pts[i])
            print(f"  |Joint{i} -> Joint{i+1}| = {d*1000:.2f} mm")
        print(f"  |Joint3 -> GripperTip| = {np.linalg.norm(p_tip0 - pts[3])*1000:.2f} mm")

        print("\n=== UJI ARAH PUTAR POSITIF (+30 deg) TIAP SENDI ===")
        for idx in range(4):
            q = [0.0, 0.0, 0.0, 0.0, 0.0]
            q[idx] = math.radians(30.0)
            robot.kirim_sendi_lengan(q)
            robot.step(35)
            p_tip = pos_lokal(sim, grip_j1, ref)
            dp = p_tip - p_tip0
            print(f"  Joint{idx}=+30deg -> Tip=({p_tip[0]:+.4f}, {p_tip[1]:+.4f}, {p_tip[2]:+.4f}) | dTip=({dp[0]:+.4f}, {dp[1]:+.4f}, {dp[2]:+.4f})")

        # Kembalikan ke 0
        robot.kirim_sendi_lengan([0.0, 0.0, 0.0, 0.0, 0.0])
        robot.step(20)
    finally:
        robot.berhenti()


if __name__ == "__main__":
    main()