import os
import numpy as np
import matplotlib.pyplot as plt

from robot_youbot import RobotYouBot
from kinematika_mecanum import KinematikaMecanum
from kinematika_lengan_youbot import KinematikaLenganYouBot
from vision_youbot import deteksi_objek_warna

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def gerak_lengan_halus(robot, q_target, durasi_s=1.0):
    q_start = robot.baca_sendi_lengan()
    q_target = np.asarray(q_target, dtype=float)
    n = max(1, int(round(durasi_s / robot.dt)))
    for k in range(1, n + 1):
        tau = k / n
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        robot.kirim_sendi_lengan(q_start + s * (q_target - q_start))
        robot.step(1)
    robot.step(6)


def main():
    robot = RobotYouBot()
    robot.mulai()
    sim = robot.sim

    try:
        geo = robot.baca_geometri_scene()
        kin_mec = KinematikaMecanum(geo["r_roda"], geo["lx"], geo["ly"])
        kin_arm = KinematikaLenganYouBot(geo["batas_lengan_rad"])
        s1 = sim.getObject("/Sampah_1")

        # Lipat lengan sedikit ke belakang agar tidak menghalangi kamera depan
        gerak_lengan_halus(robot, [0.0, 0.35, 0.55, 0.35, 0.0], durasi_s=0.7)
        robot.set_gripper(tutup=False)

        # Geser robot ke kiri ~18 cm dulu agar visual servoing menguji gerak menyamping + maju
        robot.set_kecepatan_roda(kin_mec.ik(0.0, -0.20, 0.0))
        robot.step(18)
        robot.set_kecepatan_roda([0.0, 0.0, 0.0, 0.0])
        robot.step(6)

        # Cek pembacaan kamera awal
        img_awal = robot.baca_citra_kamera()
        det_awal = deteksi_objek_warna(img_awal, "sampah")
        p_s1_awal = sim.getObjectPosition(s1, robot.ref)
        print(f"=== DETEKSI AWAL ===")
        print(f"  Posisi Sampah_1 relatif robot : x={p_s1_awal[0]:+.3f} m, y={p_s1_awal[1]:+.3f} m")
        print(f"  Kamera: terdeteksi={det_awal['terdeteksi']}, area={det_awal['area']} px, "
              f"err_x={det_awal['err_x']:+.3f}, err_y={det_awal['err_y']:+.3f}")

        # Target visual servoing di citra:
        # Objek tepat di tengah horizontal (err_x -> 0.0) dan dekat bawah citra (err_y -> +0.76 ≈ jarak 0.40 m)
        TARGET_ERR_Y = 0.76
        log_t, log_ex, log_ey, log_dx, log_dy = [], [], [], [], []

        print("\n=== MULAI VISUAL SERVOING HOLONOMIK (omega = 0) ===")
        for langkah in range(180):  # maks 9 detik
            img = robot.baca_citra_kamera()
            det = deteksi_objek_warna(img, "sampah")
            p_rel = sim.getObjectPosition(s1, robot.ref)

            if not det["terdeteksi"]:
                robot.set_kecepatan_roda([0.0, 0.0, 0.0, 0.0])
                print(f"  [step {langkah}] Objek hilang dari pandangan pada rel=({p_rel[0]:+.3f}, {p_rel[1]:+.3f})")
                break

            ex = det["err_x"]
            ey = TARGET_ERR_Y - det["err_y"]  # positif jika masih terlalu jauh

            log_t.append(langkah * robot.dt)
            log_ex.append(ex)
            log_ey.append(ey)
            log_dx.append(p_rel[0])
            log_dy.append(p_rel[1])

            if abs(ex) < 0.03 and abs(ey) < 0.03:
                robot.set_kecepatan_roda([0.0, 0.0, 0.0, 0.0])
                robot.step(8)
                print(f"  [SELESAI di step {langkah}] err_x={ex:+.3f}, err_y_sisa={ey:+.3f}")
                break

            # Kontrol proporsional murni holonomik (tanpa memutar badan: omega = 0)
            # Jika objek di kanan citra (ex > 0), geser kanan (v_kanan > 0)
            v_kanan = float(np.clip(0.50 * ex, -0.20, 0.20))
            v_maju = float(np.clip(0.22 * ey, -0.15, 0.18))
            robot.set_kecepatan_roda(kin_mec.ik(v_maju, v_kanan, 0.0))
            robot.step(1)

        robot.set_kecepatan_roda([0.0, 0.0, 0.0, 0.0])
        robot.step(10)

        p_rel_akhir = sim.getObjectPosition(s1, robot.ref)
        img_akhir = robot.baca_citra_kamera()
        det_akhir = deteksi_objek_warna(img_akhir, "sampah")
        print(f"  Posisi akhir Sampah_1 relatif robot: x={p_rel_akhir[0]:+.3f} m, y={p_rel_akhir[1]:+.3f} m "
              f"(target ideal: x=0.000, y=0.400)")

        # Simpan grafik kamera + kurva error visual servoing
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        axes[0].imshow(img_awal)
        if det_awal["terdeteksi"]:
            axes[0].plot(det_awal["cx"], det_awal["cy"], "rx", markersize=10, markeredgewidth=2)
        axes[0].set_title(f"Kamera Awal (area={det_awal['area']} px)")
        axes[0].axis("off")

        axes[1].imshow(det_akhir["mask"], cmap="gray")
        if det_akhir["terdeteksi"]:
            axes[1].plot(det_akhir["cx"], det_akhir["cy"], "ro", markersize=6)
        axes[1].set_title(f"Mask HSV Akhir (ex={det_akhir['err_x']:+.2f}, ey={det_akhir['err_y']:+.2f})")
        axes[1].axis("off")

        axes[2].plot(log_t, log_dx, label="Offset X aktual (m)")
        axes[2].plot(log_t, log_dy, label="Jarak Y aktual (m)")
        axes[2].axhline(0.40, color="g", linestyle="--", label="Target Y jepit (0.40 m)")
        axes[2].axhline(0.00, color="gray", linestyle=":")
        axes[2].set_xlabel("Waktu (s)")
        axes[2].set_ylabel("Posisi Relatif Robot (m)")
        axes[2].set_title("Konvergensi Visual Servoing")
        axes[2].legend(fontsize=8)
        axes[2].grid(True, alpha=0.4)

        plt.tight_layout()
        png_path = os.path.join(BASE_DIR, "grafik_visi_soal4.png")
        plt.savefig(png_path, dpi=150)
        plt.close(fig)
        print(f"  Grafik visi disimpan ke: {png_path}")
    finally:
        robot.berhenti()


if __name__ == "__main__":
    main()