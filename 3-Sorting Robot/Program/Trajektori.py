import numpy as np


def profil_quintic(tau: float) -> float:
    """Profil skala waktu polinomial orde-5 (kecepatan & percepatan awal/akhir = 0)."""
    return 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5


def move_j(robot, q_target, v_max_deg=35.0, durasi_min=0.7, log=None):
    """Gerak halus antar titik di ruang sendi (Joint Space) dengan profil quintic."""
    q_start = robot.baca_sendi()
    q_target = np.asarray(q_target, dtype=float)
    dq = q_target - q_start
    max_dq = float(np.max(np.abs(dq)))

    v_max = np.radians(v_max_deg)
    durasi = max(durasi_min, 1.875 * max_dq / v_max) if max_dq > 1e-4 else 0.1
    n_steps = max(1, int(np.ceil(durasi / robot.dt)))

    for k in range(1, n_steps + 1):
        s = profil_quintic(k / n_steps)
        q_cmd = q_start + s * dq
        robot.kirim_sendi(q_cmd)
        robot.step(1)
        if log is not None:
            log.append((robot.waktu_simulasi(), q_cmd.copy(), robot.baca_sendi(), robot.baca_posisi_tip()))

    # Tunggu singkat agar posisi aktual sendi benar-benar mapan
    for _ in range(15):
        if np.max(np.abs(robot.baca_sendi() - q_target)) < np.radians(0.5):
            break
        robot.kirim_sendi(q_target)
        robot.step(1)


def move_l(robot, kin, p_target, q4=0.0, v_lin=0.10, durasi_min=0.5, log=None):
    """Gerak garis lurus di ruang Kartesius (Linear Space) untuk turun/naik vertikal."""
    p_start = kin.fk(robot.baca_sendi())
    p_target = np.asarray(p_target, dtype=float)
    dp = p_target - p_start
    dist = float(np.linalg.norm(dp))

    durasi = max(durasi_min, 1.875 * dist / v_lin) if dist > 1e-4 else 0.1
    n_steps = max(1, int(np.ceil(durasi / robot.dt)))

    q_cmd = robot.baca_sendi()
    for k in range(1, n_steps + 1):
        s = profil_quintic(k / n_steps)
        p_cmd = p_start + s * dp
        q_cmd = kin.ik(p_cmd, q4=q4)
        robot.kirim_sendi(q_cmd)
        robot.step(1)
        if log is not None:
            log.append((robot.waktu_simulasi(), q_cmd.copy(), robot.baca_sendi(), robot.baca_posisi_tip()))

    for _ in range(15):
        if np.max(np.abs(robot.baca_sendi() - q_cmd)) < np.radians(0.5):
            break
        robot.kirim_sendi(q_cmd)
        robot.step(1)


if __name__ == "__main__":
    from Program.Kinematika import KinematikaDobot
    from robot_dobot import Robot

    robot = Robot()
    robot.mulai()
    try:
        # Hentikan konveyor dulu agar tidak langsung menyeret balok saat diletakkan
        robot.set_conveyor(0.0)

        params = robot.baca_parameter_scene()
        kin = KinematikaDobot(params)

        # Titik target zona letak di konveyor (z=0.136 agar mendarat lembut tanpa memantul)
        p_zona = np.array([0.040, 0.180, 0.136])
        p_zona_atas = np.array([0.040, 0.180, 0.185])
        q_home = np.zeros(4)

        # Baca posisi Balok 1
        p_b1 = robot.baca_posisi_balok(0)
        p_pick_atas = np.array([p_b1[0], p_b1[1], 0.110])
        p_pick_bawah = np.array([p_b1[0], p_b1[1], p_b1[2] + 0.019])

        print(f"Posisi awal Balok 1   : ({p_b1[0]:.4f}, {p_b1[1]:.4f}, {p_b1[2]:.4f})")
        print(f"Sensor zona (sebelum) : {robot.cek_sensor_zona()}")

        # 1. Dekati atas Balok 1 (MoveJ) lalu turun lurus (MoveL)
        move_j(robot, kin.ik(p_pick_atas))
        move_l(robot, kin, p_pick_bawah)

        # 2. Nyalakan suction cup & angkat lurus ke atas
        robot.set_suction(True)
        robot.step(10)
        move_l(robot, kin, p_pick_atas)
        p_angkat = robot.baca_posisi_balok(0)
        print(f"Posisi saat diangkat  : z = {p_angkat[2]:.4f} m (terangkat={p_angkat[2] > 0.05})")

        # 3. Bawa ke atas konveyor (MoveJ) lalu turun lurus (MoveL)
        move_j(robot, kin.ik(p_zona_atas))
        move_l(robot, kin, p_zona)

        # 4. Matikan suction cup (konveyor diam) -> cek akurasi & sensor
        robot.set_suction(False)
        robot.step(6)
        p_letak = robot.baca_posisi_balok(0)
        err_xy_mm = np.linalg.norm(p_letak[:2] - p_zona[:2]) * 1000.0
        print(f"Posisi di konveyor    : ({p_letak[0]:.4f}, {p_letak[1]:.4f}, {p_letak[2]:.4f})")
        print(f"Galat posisi XY       : {err_xy_mm:.2f} mm (target <= 5.0 mm)")
        print(f"Sensor zona (sesudah) : {robot.cek_sensor_zona()}")

        move_l(robot, kin, p_zona_atas)

        # 5. Jalankan konveyor lebih lama agar balok terbawa sampai ujung sabuk
        robot.set_conveyor(0.12)
        robot.step(60)
        print(f"Sensor zona (konveyor jalan): {robot.cek_sensor_zona()}")
        robot.set_conveyor(0.0)

        # 6. Kembali ke HOME
        move_j(robot, q_home)
    finally:
        robot.berhenti()