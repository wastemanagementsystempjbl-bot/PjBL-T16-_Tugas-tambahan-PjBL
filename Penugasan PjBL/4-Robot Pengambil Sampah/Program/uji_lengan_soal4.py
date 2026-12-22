import math
import numpy as np
from robot_youbot import RobotYouBot
from kinematika_lengan_youbot import KinematikaLenganYouBot


def gerak_lengan_halus(robot, q_target, durasi_s=1.2):
    q_start = robot.baca_sendi_lengan()
    q_target = np.asarray(q_target, dtype=float)
    n = max(1, int(round(durasi_s / robot.dt)))
    for k in range(1, n + 1):
        tau = k / n
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        robot.kirim_sendi_lengan(q_start + s * (q_target - q_start))
        robot.step(1)
    robot.step(8)


def main():
    robot = RobotYouBot()
    robot.mulai()
    sim = robot.sim

    try:
        geo = robot.baca_geometri_scene()
        kin = KinematikaLenganYouBot(geo["batas_lengan_rad"])
        grip_j1 = sim.getObject(
            "/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/"
            "youBotArmJoint2/Rectangle9/youBotArmJoint3/Rectangle8/"
            "youBotArmJoint4/Rectangle7/youBotGripperJoint1"
        )

        # 1. Uji Akurasi FK vs Simulator (5 konfigurasi)
        print("=== 1. VERIFIKASI FK vs COPPELIASIM ===")
        uji_q = [
            [0, 0, 0, 0, 0],
            [20, -30, -25, -35, 0],
            [-25, -40, -30, -40, 0],
            [0, 35, 45, 30, 0],
            [15, -50, -45, -55, 0],
        ]
        max_err_mm = 0.0
        for i, q_deg in enumerate(uji_q, 1):
            q_rad = np.radians(q_deg)
            gerak_lengan_halus(robot, q_rad, durasi_s=0.8)
            q_akt = robot.baca_sendi_lengan()
            p_fk = kin.fk(q_akt)
            p_sim = np.array(sim.getObjectPosition(grip_j1, robot.ref), dtype=float)
            err_mm = float(np.linalg.norm(p_fk - p_sim)) * 1000.0
            max_err_mm = max(max_err_mm, err_mm)
            print(f"  Uji #{i} q={q_deg} | Galat FK = {err_mm:.2f} mm")
        print(f"  -> Galat FK maksimum = {max_err_mm:.2f} mm\n")

        # 2. Uji Konsistensi Balik fk(ik(p)) = p
        print("=== 2. VERIFIKASI IK (fk(ik(p)) = p) ===")
        p_depan = np.array([0.0, 0.42, 0.14])
        q_depan = kin.ik(p_depan, pitch_deg=155.0)
        err_ik_mm = float(np.linalg.norm(kin.fk(q_depan) - p_depan)) * 1000.0
        print(f"  Target depan {p_depan} -> q_deg={np.round(np.degrees(q_depan), 1)} | Galat={err_ik_mm:.5f} mm")

        p_tray = np.array([0.0, -0.12, 0.23])
        q_tray = kin.ik(p_tray, pitch_deg=125.0, ke_belakang=True)
        err_tray_mm = float(np.linalg.norm(kin.fk(q_tray) - p_tray)) * 1000.0
        print(f"  Target tray  {p_tray} -> q_deg={np.round(np.degrees(q_tray), 1)} | Galat={err_tray_mm:.5f} mm\n")
        
       # 3. Uji Ambil Sampah_1 di depan robot -> Taruh ke Kompartemen punggung
        print("=== 3. UJI AMBIL SAMPAH & TARUH KE KOMPARTEMEN ===")
        grip_j2 = sim.getObject(
            "/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/"
            "youBotArmJoint2/Rectangle9/youBotArmJoint3/Rectangle8/"
            "youBotArmJoint4/Rectangle7/youBotGripperJoint1/Rectangle5/youBotGripperJoint2"
        )
        s1 = sim.getObject("/Sampah_1")
        sim.setObjectPosition(s1, robot.ref, [0.0, 0.40, 0.021])
        sim.setObjectOrientation(s1, robot.ref, [0.0, 0.0, 0.0])
        robot.set_gripper(tutup=False)
        robot.step(20)
        j2_buka = sim.getJointPosition(grip_j2)

        # Turun tegak lurus (pitch=180) ke tengah kubus -> jepit -> angkat -> taruh kompartemen
        gerak_lengan_halus(robot, kin.ik([0.0, 0.40, 0.14], pitch_deg=180.0), durasi_s=1.0)
        gerak_lengan_halus(robot, kin.ik([0.0, 0.40, 0.022], pitch_deg=180.0), durasi_s=0.9)
        p_tip_jepit = np.array(sim.getObjectPosition(grip_j1, robot.ref), dtype=float)
        robot.set_gripper(tutup=True)
        robot.step(30)
        j2_tutup = sim.getJointPosition(grip_j2)
        print(f"  Gripper j2: buka={j2_buka*1000:.1f} mm -> tutup={j2_tutup*1000:.1f} mm")
        print(f"  Posisi tip saat jepit: ({p_tip_jepit[0]:+.3f}, {p_tip_jepit[1]:+.3f}, {p_tip_jepit[2]:+.3f}) m")

        gerak_lengan_halus(robot, kin.ik([0.0, 0.40, 0.20], pitch_deg=160.0), durasi_s=1.0)
        p_angkat = np.array(sim.getObjectPosition(s1, robot.ref), dtype=float)
        print(f"  Posisi Sampah_1 saat diangkat: ({p_angkat[0]:+.3f}, {p_angkat[1]:+.3f}, {p_angkat[2]:+.3f}) m")

        gerak_lengan_halus(robot, [0.0, 0.0, 0.0, 0.0, 0.0], durasi_s=1.0)
        gerak_lengan_halus(robot, kin.ik([0.0, -0.12, 0.23], pitch_deg=125.0, ke_belakang=True), durasi_s=1.2)
        robot.set_gripper(tutup=False)
        robot.step(25)
        gerak_lengan_halus(robot, [0.0, 0.0, 0.0, 0.0, 0.0], durasi_s=1.0)

        p_akhir = np.array(sim.getObjectPosition(s1, robot.ref), dtype=float)
        di_tray = (abs(p_akhir[0]) < 0.12) and (-0.26 < p_akhir[1] < -0.04) and (p_akhir[2] > 0.14)
        print(f"  Posisi akhir Sampah_1 di frame robot: ({p_akhir[0]:+.3f}, {p_akhir[1]:+.3f}, {p_akhir[2]:+.3f}) m")
        print(f"  Status di kompartemen: {'BERHASIL' if di_tray else 'BELUM MASUK'}")
    finally:
        robot.berhenti()


if __name__ == "__main__":
    main()