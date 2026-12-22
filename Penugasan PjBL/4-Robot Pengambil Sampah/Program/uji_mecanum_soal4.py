import csv
import math
import os
import numpy as np

from robot_youbot import RobotYouBot
from kinematika_mecanum import KinematikaMecanum

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def jalankan_uji(robot, kin, nama, v_maju, v_kanan, omega_ccw, durasi_s):
    x0, y0, yaw0 = robot.baca_pose_base()
    w_cmd = kin.ik(v_maju, v_kanan, omega_ccw)

    n_steps = int(round(durasi_s / robot.dt))
    robot.set_kecepatan_roda(w_cmd)
    robot.step(n_steps)
    robot.set_kecepatan_roda([0.0, 0.0, 0.0, 0.0])
    robot.step(12)  # Tunggu berhenti sempurna

    x1, y1, yaw1 = robot.baca_pose_base()
    dx_w = x1 - x0
    dy_w = y1 - y0
    dyaw = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))

    # Proyeksi perpindahan ke frame awal robot (maju = +Y lokal, kanan = +X lokal)
    c, s = math.cos(yaw0), math.sin(yaw0)
    d_kanan = c * dx_w + s * dy_w
    d_maju = -s * dx_w + c * dy_w

    target_maju = v_maju * durasi_s
    target_kanan = v_kanan * durasi_s
    target_yaw_deg = math.degrees(omega_ccw * durasi_s)
    aktual_yaw_deg = math.degrees(dyaw)

    err_pos = math.hypot(d_maju - target_maju, d_kanan - target_kanan)
    jarak_target = math.hypot(target_maju, target_kanan)
    err_per_m = (err_pos / jarak_target) if jarak_target > 1e-3 else err_pos
    err_yaw_deg = abs(aktual_yaw_deg - target_yaw_deg)

    print(
        f"[{nama:<12s}] Target=({target_maju:+.2f}m, {target_kanan:+.2f}m, {target_yaw_deg:+.1f}deg) "
        f"| Aktual=({d_maju:+.3f}m, {d_kanan:+.3f}m, {aktual_yaw_deg:+.1f}deg) "
        f"| Galat={err_pos*100:.2f} cm ({err_per_m*100:.2f} cm/m), YawErr={err_yaw_deg:.2f} deg"
    )

    return {
        "gerak": nama,
        "target_maju_m": round(target_maju, 3),
        "target_kanan_m": round(target_kanan, 3),
        "target_yaw_deg": round(target_yaw_deg, 2),
        "aktual_maju_m": round(d_maju, 4),
        "aktual_kanan_m": round(d_kanan, 4),
        "aktual_yaw_deg": round(aktual_yaw_deg, 2),
        "galat_posisi_cm": round(err_pos * 100.0, 2),
        "galat_per_meter_cm": round(err_per_m * 100.0, 2),
        "galat_yaw_deg": round(err_yaw_deg, 2),
    }


def main():
    robot = RobotYouBot()
    robot.mulai()
    hasil = []

    try:
        geo = robot.baca_geometri_scene()
        print("=== GEOMETRI KUKA YOUBOT (DIBACA DARI SCENE) ===")
        print(f"Jari-jari roda (r) : {geo['r_roda']:.4f} m")
        print(f"Wheelbase lx, ly   : lx={geo['lx']:.4f} m, ly={geo['ly']:.4f} m")
        print(f"Kamera             : resolusi={geo['res_kamera']}, FOV={geo['fov_deg']:.1f} deg\n")

        kin = KinematikaMecanum(geo["r_roda"], geo["lx"], geo["ly"])

        # 1. Maju 1.0 m (v=0.25 m/s selama 4.0 s)
        hasil.append(jalankan_uji(robot, kin, "Maju 1.0m", 0.25, 0.0, 0.0, 4.0))
        # 2. Geser kanan 1.0 m (v=0.25 m/s selama 4.0 s)
        hasil.append(jalankan_uji(robot, kin, "Kanan 1.0m", 0.0, 0.25, 0.0, 4.0))
        # 3. Putar 90 deg CCW (omega=pi/4 rad/s selama 2.0 s)
        hasil.append(jalankan_uji(robot, kin, "Putar 90deg", 0.0, 0.0, math.pi / 4.0, 2.0))
    finally:
        robot.berhenti()

    csv_path = os.path.join(BASE_DIR, "log_uji_mecanum_soal4.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hasil[0].keys()))
        w.writeheader()
        w.writerows(hasil)
    print(f"\nLog uji mecanum disimpan ke: {csv_path}")


if __name__ == "__main__":
    main()