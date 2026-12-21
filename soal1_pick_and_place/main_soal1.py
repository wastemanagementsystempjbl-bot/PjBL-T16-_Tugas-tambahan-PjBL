import csv
import os
import numpy as np

from kinematika_dobot import KinematikaDobot
from robot_dobot import Robot
from trajektori_dobot import move_j, move_l

# ============================================================
# PENGATURAN PENGUJIAN (UBAH DI SINI SAJA)
# ============================================================
MODE = "optimasi"       # Pilihan: "baseline" atau "optimasi"
JUMLAH_BATCH = 10        # 1 batch = 3 siklus (ubah ke 10 untuk 30 siklus penuh)

KONFIGURASI = {
    "baseline": {
        "v_max_deg": 22.0,
        "dur_j_min": 0.80,
        "v_lin": 0.07,
        "dur_l_min": 0.55,
        "z_pick_atas": 0.120,
        "z_zona_atas": 0.185,
        "urutan": [2, 1, 0],   # Balok 3 -> Balok 2 -> Balok 1
        "v_conv": 0.10,
        "step_suction": 10,
        "step_lepas": 8,
    },
    "optimasi": {
        "v_max_deg": 42.0,
        "dur_j_min": 0.45,
        "v_lin": 0.14,
        "dur_l_min": 0.30,
        "z_pick_atas": 0.130,
        "z_zona_atas": 0.160,
        "urutan": [0, 1, 2],
        "v_conv": 0.14,
        "step_suction": 6,
        "step_lepas": 6,
    },
}


def jalankan_eksperimen(mode: str, jumlah_batch: int):
    cfg = KONFIGURASI[mode]
    folder_hasil = os.path.dirname(os.path.abspath(__file__))
    csv_siklus = os.path.join(folder_hasil, f"log_siklus_{mode}.csv")
    csv_traj = os.path.join(folder_hasil, f"log_trajektori_{mode}.csv")

    p_zona = np.array([0.040, 0.180, 0.136])
    p_zona_atas = np.array([0.040, 0.180, cfg["z_zona_atas"]])
    q_home = np.zeros(4)

    hasil_siklus = []
    log_traj = []

    robot = Robot()
    robot.mulai()
    try:
        robot.set_conveyor(0.0)
        params = robot.baca_parameter_scene()
        kin = KinematikaDobot(params)

        # Simpan posisi awal ketiga balok untuk reset antar batch
        posisi_awal = [robot.baca_posisi_balok(i).copy() for i in range(3)]
        siklus_ke = 0

        print(f"=== MULAI STATE MACHINE DOBOT | MODE: {mode.upper()} | TARGET: {jumlah_batch * 3} SIKLUS ===")

        for batch in range(1, jumlah_batch + 1):
            # Rekam trajektori sendi pada batch pertama untuk grafik & validasi Simulink
            traj_buffer = log_traj if batch == 1 else None

            if batch > 1:
                robot.set_conveyor(0.0)
                for idx in range(3):
                    p0 = posisi_awal[idx]
                    robot.set_pose_balok(idx, [p0[0], p0[1], p0[2] + 0.002])
                robot.step(15)

            for urutan_idx, balok_idx in enumerate(cfg["urutan"], start=1):
                siklus_ke += 1
                t_mulai = robot.waktu_simulasi()
                terangkat = False
                sensor_terpicu = False
                sukses = False
                err_xy_mm = 999.0
                p_letak = np.zeros(3)
                catatan = "OK"

                try:
                    # ---------- STATE 1: AMBIL ----------
                    p_b = robot.baca_posisi_balok(balok_idx)
                    p_pick_atas = np.array([p_b[0], p_b[1], cfg["z_pick_atas"]])
                    p_pick_bawah = np.array([p_b[0], p_b[1], p_b[2] + 0.019])

                    move_j(robot, kin.ik(p_pick_atas), cfg["v_max_deg"], cfg["dur_j_min"], traj_buffer)
                    move_l(robot, kin, p_pick_bawah, v_lin=cfg["v_lin"], durasi_min=cfg["dur_l_min"], log=traj_buffer)
                    robot.set_suction(True)
                    robot.step(cfg["step_suction"])

                    # ---------- STATE 2: ANGKAT ----------
                    move_l(robot, kin, p_pick_atas, v_lin=cfg["v_lin"], durasi_min=cfg["dur_l_min"], log=traj_buffer)
                    p_angkat = robot.baca_posisi_balok(balok_idx)
                    terangkat = bool(p_angkat[2] > 0.05)

                    # ---------- STATE 3: CEK_ZONA (PROXIMITY SENSOR) ----------
                    if not robot.cek_sensor_zona():
                        robot.set_conveyor(0.0)
                    move_j(robot, kin.ik(p_zona_atas), cfg["v_max_deg"], cfg["dur_j_min"], traj_buffer)
                    tunggu = 0
                    while robot.cek_sensor_zona() and tunggu < 80:
                        robot.set_conveyor(cfg["v_conv"])
                        robot.step(2)
                        tunggu += 1
                    robot.set_conveyor(0.0)
                    robot.step(15)

                    # ---------- STATE 4: LETAK ----------
                    move_l(robot, kin, p_zona, v_lin=cfg["v_lin"], durasi_min=cfg["dur_l_min"], log=traj_buffer)
                    robot.set_suction(False)
                    robot.step(cfg["step_lepas"])

                    p_letak = robot.baca_posisi_balok(balok_idx)
                    err_xy_mm = float(np.linalg.norm(p_letak[:2] - p_zona[:2]) * 1000.0)
                    sensor_terpicu = bool(robot.cek_sensor_zona())
                    sukses = bool(terangkat and p_letak[2] > 0.09 and err_xy_mm <= 5.0)
                    if not sukses:
                        catatan = "GAGAL_KPI"

                    move_l(robot, kin, p_zona_atas, v_lin=cfg["v_lin"], durasi_min=cfg["dur_l_min"], log=traj_buffer)

                    # Jalankan konveyor agar balok bergeser keluar zona sambil robot mengambil balok berikutnya
                    robot.set_conveyor(cfg["v_conv"])

                except Exception as e:
                    catatan = f"ERROR: {e}"
                    robot.set_suction(False)

                waktu_siklus = robot.waktu_simulasi() - t_mulai
                hasil_siklus.append({
                    "mode": mode,
                    "batch": batch,
                    "siklus": siklus_ke,
                    "balok_id": balok_idx + 1,
                    "urutan_dalam_batch": urutan_idx,
                    "sukses": int(sukses),
                    "terangkat": int(terangkat),
                    "sensor_terpicu": int(sensor_terpicu),
                    "err_xy_mm": round(err_xy_mm, 3),
                    "waktu_siklus_s": round(waktu_siklus, 3),
                    "x_target": round(p_zona[0], 4),
                    "y_target": round(p_zona[1], 4),
                    "x_aktual": round(float(p_letak[0]), 4),
                    "y_aktual": round(float(p_letak[1]), 4),
                    "z_aktual": round(float(p_letak[2]), 4),
                    "catatan": catatan,
                })
                print(
                    f"[Batch {batch:02d} | Siklus {siklus_ke:02d} | Balok {balok_idx+1}] "
                    f"sukses={sukses} | sensor={sensor_terpicu} | err={err_xy_mm:.2f} mm | t={waktu_siklus:.2f} s"
                )

            # ---------- STATE 5: HOME (SETELAH SEMUA 3 BALOK SELESAI) ----------
            move_j(robot, q_home, cfg["v_max_deg"], cfg["dur_j_min"], traj_buffer)
            robot.step(40)  # Pastikan balok terakhir sudah bersih keluar zona
            robot.set_conveyor(0.0)

    finally:
        robot.set_suction(False)
        robot.set_conveyor(0.0)
        robot.berhenti()

    # Simpan log siklus ke CSV
    with open(csv_siklus, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(hasil_siklus[0].keys()))
        writer.writeheader()
        writer.writerows(hasil_siklus)

    # Simpan log trajektori batch 1 ke CSV (untuk grafik sendi & validasi Simulink)
    with open(csv_traj, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "t_s",
            "q1_cmd_deg", "q2_cmd_deg", "q3_cmd_deg", "q4_cmd_deg",
            "q1_act_deg", "q2_act_deg", "q3_act_deg", "q4_act_deg",
            "x_tip", "y_tip", "z_tip",
        ])
        for t, q_cmd, q_act, p_tip in log_traj:
            writer.writerow([
                round(t, 4),
                *[round(float(np.degrees(v)), 3) for v in q_cmd],
                *[round(float(np.degrees(v)), 3) for v in q_act],
                *[round(float(v), 5) for v in p_tip],
            ])

    # Ringkasan akhir
    total = len(hasil_siklus)
    n_sukses = sum(r["sukses"] for r in hasil_siklus)
    rata_err = float(np.mean([r["err_xy_mm"] for r in hasil_siklus]))
    rata_t = float(np.mean([r["waktu_siklus_s"] for r in hasil_siklus]))
    print("\n=== RINGKASAN HASIL ===")
    print(f"Mode                : {mode}")
    print(f"Keberhasilan        : {n_sukses}/{total} ({100.0 * n_sukses / total:.1f}%) | Target >= 95%")
    print(f"Rata-rata galat XY  : {rata_err:.2f} mm | Target <= 5.0 mm")
    print(f"Rata-rata t siklus  : {rata_t:.2f} s/balok")
    print(f"Log tersimpan di    : {csv_siklus}")


if __name__ == "__main__":
    jalankan_eksperimen(MODE, JUMLAH_BATCH)