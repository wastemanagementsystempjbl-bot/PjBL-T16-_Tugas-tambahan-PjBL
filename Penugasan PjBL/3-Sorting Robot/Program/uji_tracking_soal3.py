import os
import random
import time
from collections import deque
import numpy as np

from kinematika_dobot import KinematikaDobot
from trajektori_dobot import profil_quintic
from klasifikasi_warna import KELAS_WARNA, baca_warna_sensor
from robot_sorting import RobotSorting

DURASI_UJI_S = 60.0       # Uji cepat 1 menit waktu simulasi
SEED = 42
V_BELT = 0.025            # m/s (konveyor jalan terus tanpa berhenti)
ZONA_X, ZONA_Y = 0.040, 0.240
CONVEYOR_Z = 0.117
Y_ENTRY = -0.220
JARAK_SPAWN = 0.450       # Jarak antar balok di sabuk (m)
Y_BATAS_LOLOS = 0.355     # Batas ujung konveyor

Z_READY = 0.165
Z_PICK = CONVEYOR_Z + 0.0155
Z_WADAH_ATAS = 0.160
Z_WADAH_DROP = 0.105
RADIUS_WADAH_OK = 0.085


def buat_paket_warna(rng):
    paket = list(KELAS_WARNA) * 2
    rng.shuffle(paket)
    return paket


def parkir_pos(idx):
    return [-0.55 - 0.08 * (idx % 3), -0.35 + 0.10 * (idx // 3), 0.025]


def offset_tangensial(base_xy, wadah_xy, geser_m):
    v = wadah_xy - base_xy
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return wadah_xy.copy()
    t = np.array([-v[1] / norm, v[0] / norm])
    return wadah_xy + geser_m * t


def move_j_mantap(robot, q_target, v_max_deg=60.0, durasi_min=0.35, on_step=None):
    """MoveJ profil quintic lalu pastikan sendi sampai target."""
    q_start = robot.baca_sendi()
    q_target = np.asarray(q_target, dtype=float)
    dq = q_target - q_start
    max_dq = float(np.max(np.abs(dq)))

    v_max = np.radians(v_max_deg)
    durasi = max(durasi_min, 1.875 * max_dq / v_max) if max_dq > 1e-4 else 0.1
    n_steps = max(1, int(np.ceil(durasi / robot.dt)))

    for k in range(1, n_steps + 1):
        s = profil_quintic(k / n_steps)
        robot.kirim_sendi(q_start + s * dq)
        robot.step(1)
        if on_step:
            on_step()

    for _ in range(60):
        if np.max(np.abs(robot.baca_sendi() - q_target)) < np.radians(1.8):
            break
        robot.kirim_sendi(q_target)
        robot.step(1)
        if on_step:
            on_step()


def move_l_cepat(robot, kin, p_target, v_lin=0.16, durasi_min=0.25, on_step=None):
    """MoveL garis lurus profil quintic."""
    p_start = kin.fk(robot.baca_sendi())
    p_target = np.asarray(p_target, dtype=float)
    dp = p_target - p_start
    dist = float(np.linalg.norm(dp))

    durasi = max(durasi_min, 1.875 * dist / v_lin) if dist > 1e-4 else 0.1
    n_steps = max(1, int(np.ceil(durasi / robot.dt)))

    q_cmd = robot.baca_sendi()
    for k in range(1, n_steps + 1):
        s = profil_quintic(k / n_steps)
        q_cmd = kin.ik(p_start + s * dp)
        robot.kirim_sendi(q_cmd)
        robot.step(1)
        if on_step:
            on_step()

    for _ in range(10):
        if np.max(np.abs(robot.baca_sendi() - q_cmd)) < np.radians(1.5):
            break
        robot.kirim_sendi(q_cmd)
        robot.step(1)
        if on_step:
            on_step()


def main():
    rng = random.Random(SEED)
    robot = RobotSorting()
    robot.mulai()
    t_wall = time.time()

    try:
        params = robot.baca_parameter_scene()
        kin = KinematikaDobot(params)
        base_xy = np.array([params["x_b"], params["y_b"]], dtype=float)
        pos_wadah = robot.baca_posisi_wadah()

        # Posisi siap di hilir kamera (tidak menghalangi Vision_sensor)
        p_ready = np.array([ZONA_X, 0.285, Z_READY])
        q_ready = kin.ik(p_ready)

        pool_per_warna, warna_dari_handle = robot.siapkan_pool_balok(jumlah_per_warna=3)
        antrean_parkir = {w: deque(pool_per_warna[w]) for w in KELAS_WARNA}
        antrean_wadah = {w: deque() for w in KELAS_WARNA}
        di_konveyor = []

        idx_p = 0
        for w in KELAS_WARNA:
            for h in pool_per_warna[w]:
                robot.set_pose_objek(h, parkir_pos(idx_p))
                idx_p += 1

        # --- KALIBRASI OTOMATIS KECEPATAN EFEKTIF & TITIK TRIGGER SENSOR ---
        move_j_mantap(robot, q_ready, v_max_deg=60.0)
        h_kal = antrean_parkir["Merah"].popleft()
        robot.set_pose_objek(h_kal, [ZONA_X, 0.160, CONVEYOR_Z])
        robot.step(4)

        m_conv = robot.sim.getObjectMatrix(robot.conveyor, -1)
        v_cmd = V_BELT if m_conv[4] >= 0.0 else -V_BELT
        y0_uji = robot.posisi_objek(h_kal)[1]
        robot.set_conveyor(v_cmd)
        robot.step(10)
        if robot.posisi_objek(h_kal)[1] < y0_uji - 0.001:
            v_cmd = -v_cmd
            robot.set_conveyor(v_cmd)

        while True:
            robot.step(1)
            det, _ = robot.baca_proximity()
            if det:
                t_c1 = robot.waktu_simulasi()
                y_trigger_kal = float(robot.posisi_objek(h_kal)[1])
                break
        robot.step(16)
        t_c2 = robot.waktu_simulasi()
        y_c2 = float(robot.posisi_objek(h_kal)[1])
        v_eff = (y_c2 - y_trigger_kal) / max(t_c2 - t_c1, 1e-4)

        robot.set_conveyor(0.0)
        robot.set_pose_objek(h_kal, parkir_pos(0))
        antrean_parkir["Merah"].append(h_kal)
        robot.step(4)

        print(f"Kalibrasi tracking: v_cmd={v_cmd:+.3f} m/s | v_eff={v_eff:.4f} m/s | y_trigger={y_trigger_kal:.4f} m")
        print(f"Memulai uji ambil TANPA henti konveyor ({DURASI_UJI_S:.0f}s simulasi)...\n")

        dek_warna = deque(buat_paket_warna(rng))
        counter_drop = {w: 0 for w in KELAS_WARNA}
        balok_lolos = 0
        sudah_ditarget = set()

        def ambil_dari_pool():
            if not dek_warna:
                dek_warna.extend(buat_paket_warna(rng))
            w = dek_warna.popleft()
            if antrean_parkir[w]:
                return antrean_parkir[w].popleft(), w
            return antrean_wadah[w].popleft(), w

        def kelola_konveyor():
            nonlocal balok_lolos
            for h_c in list(di_konveyor):
                p_c = robot.posisi_objek(h_c)
                if p_c[1] > Y_BATAS_LOLOS or p_c[2] < 0.090:
                    di_konveyor.remove(h_c)
                    sudah_ditarget.discard(h_c)
                    w_c = warna_dari_handle[h_c]
                    robot.set_pose_objek(h_c, parkir_pos(0))
                    antrean_parkir[w_c].append(h_c)
                    balok_lolos += 1
                    print(f"  [!] Balok {w_c} terlewat/lolos di ujung konveyor (total lolos={balok_lolos})")

            if len(di_konveyor) < 3:
                bisa = all(robot.posisi_objek(h_c)[1] > Y_ENTRY + JARAK_SPAWN for h_c in di_konveyor)
                if bisa:
                    h_b, _ = ambil_dari_pool()
                    robot.set_pose_objek(h_b, [ZONA_X, Y_ENTRY, CONVEYOR_Z])
                    di_konveyor.append(h_b)

        h_first, _ = ambil_dari_pool()
        robot.set_pose_objek(h_first, [ZONA_X, 0.140, CONVEYOR_Z])
        di_konveyor.append(h_first)
        robot.step(3)

        # Nyalakan konveyor TERUS-MENERUS
        robot.set_conveyor(v_cmd)
        t_mulai = robot.waktu_simulasi()
        t_batas = t_mulai + DURASI_UJI_S

        total_sortir = 0
        total_benar = 0
        warna_ok_cnt = 0

        while robot.waktu_simulasi() < t_batas:
            robot.step(1)
            kelola_konveyor()

            det, h_det = robot.baca_proximity()
            if not det:
                continue

            h_target = h_det if h_det in di_konveyor else -1
            if h_target == -1:
                kandidat = [(abs(robot.posisi_objek(hc)[1] - ZONA_Y), hc) for hc in di_konveyor]
                if kandidat:
                    kandidat.sort()
                    if kandidat[0][0] < 0.05:
                        h_target = kandidat[0][1]
            if h_target == -1 or h_target in sudah_ditarget:
                continue

            sudah_ditarget.add(h_target)
            t_det = robot.waktu_simulasi()
            warna_aktual = warna_dari_handle[h_target]

            # 1. Tunggu balok tepat di tengah Vision_sensor (tanpa henti sabuk)
            while (y_trigger_kal + v_eff * (robot.waktu_simulasi() - t_det)) < 0.238:
                robot.step(1)
                kelola_konveyor()

            votes = []
            for _ in range(3):
                lbl, _ = baca_warna_sensor(robot.sim, robot.vis_sensor)
                votes.append(lbl)
                robot.step(1)
                kelola_konveyor()
            warna_pred = max(set(votes), key=votes.count)
            tujuan_warna = warna_pred if warna_pred in pos_wadah else "Merah"
            if warna_pred == warna_aktual:
                warna_ok_cnt += 1

            # 2. AMBIL SAMBIL BERGERAK (prediksi y_pred = y_trigger + v_eff * dt)
            p_start_tip = kin.fk(robot.baca_sendi())
            y_start = float(p_start_tip[1])
            z_start = float(p_start_tip[2])
            n_turun = max(10, int(round(0.60 / robot.dt)))

            for k in range(1, n_turun + 1):
                s = profil_quintic(k / n_turun)
                t_look = robot.waktu_simulasi() + robot.dt
                y_pred = min(0.330, y_trigger_kal + v_eff * (t_look - t_det))
                y_cmd = (1.0 - s) * y_start + s * y_pred
                z_cmd = z_start + s * (Z_PICK - z_start)
                if k >= n_turun - 2:
                    robot.set_suction(True)
                robot.kirim_sendi(kin.ik([ZONA_X, y_cmd, z_cmd]))
                robot.step(1)
                kelola_konveyor()

            # Ikuti gerak sabuk selama 0.40s (8 step) agar suction mengunci mantap
            y_hold = y_trigger_kal + v_eff * (robot.waktu_simulasi() - t_det)
            for _ in range(8):
                t_look = robot.waktu_simulasi() + robot.dt
                y_hold = min(0.335, y_trigger_kal + v_eff * (t_look - t_det))
                robot.kirim_sendi(kin.ik([ZONA_X, y_hold, Z_PICK]))
                robot.step(1)
                kelola_konveyor()

            # Angkat lurus ke atas
            move_l_cepat(robot, kin, [ZONA_X, y_hold, Z_READY], v_lin=0.16, durasi_min=0.25, on_step=kelola_konveyor)

            if h_target in di_konveyor:
                di_konveyor.remove(h_target)
            sudah_ditarget.discard(h_target)

            # 3. Bawa & jatuhkan ke wadah tujuan (konveyor tetap jalan!)
            w_xy = pos_wadah[tujuan_warna]
            sisi = -0.014 if (counter_drop[tujuan_warna] % 2 == 0) else 0.014
            counter_drop[tujuan_warna] += 1
            drop_xy = offset_tangensial(base_xy, w_xy, sisi)
            p_drop_atas = np.array([drop_xy[0], drop_xy[1], Z_WADAH_ATAS])
            p_drop_bawah = np.array([drop_xy[0], drop_xy[1], Z_WADAH_DROP])

            move_j_mantap(robot, kin.ik(p_drop_atas), v_max_deg=60.0, durasi_min=0.35, on_step=kelola_konveyor)
            move_l_cepat(robot, kin, p_drop_bawah, v_lin=0.16, durasi_min=0.25, on_step=kelola_konveyor)

            robot.set_suction(False)
            for _ in range(6):
                robot.step(1)
                kelola_konveyor()

            move_l_cepat(robot, kin, p_drop_atas, v_lin=0.16, durasi_min=0.20, on_step=kelola_konveyor)

            # Kembali ke titik siap di hilir kamera
            move_j_mantap(robot, q_ready, v_max_deg=60.0, durasi_min=0.35, on_step=kelola_konveyor)

            # 4. Verifikasi fisik di dalam mangkuk
            p_akhir = robot.posisi_objek(h_target)
            jarak_mm = float(np.linalg.norm(p_akhir[:2] - pos_wadah[warna_aktual])) * 1000.0
            ok = (jarak_mm <= RADIUS_WADAH_OK * 1000.0) and (p_akhir[2] < 0.12)
            if ok:
                antrean_wadah[warna_aktual].append(h_target)
                total_benar += 1
            else:
                robot.set_pose_objek(h_target, parkir_pos(0))
                antrean_parkir[warna_aktual].append(h_target)

            total_sortir += 1
            t_rel = robot.waktu_simulasi() - t_mulai
            print(
                f"[{t_rel:5.1f}s] #{total_sortir:02d} | Aktual={warna_aktual:<5s} Pred={warna_pred:<5s} "
                f"| Jarak={jarak_mm:4.1f}mm -> {'OK' if ok else 'GAGAL'}"
            )

        dur_sim = robot.waktu_simulasi() - t_mulai
    finally:
        robot.berhenti()

    total_masuk = total_sortir + balok_lolos
    pct_ok = 100.0 * total_benar / max(total_sortir, 1)
    pct_lolos = 100.0 * balok_lolos / max(total_masuk, 1)
    thr = total_benar / max(dur_sim / 60.0, 1e-6)

    print("\n=== HASIL UJI CEPAT TRACKING TANPA HENTI (60 DETIK) ===")
    print(f"Waktu Eksekusi PC : {time.time() - t_wall:.1f} detik")
    print(f"Tersortir Benar   : {total_benar}/{total_sortir} ({pct_ok:.2f}%)")
    print(f"Akurasi Warna     : {warna_ok_cnt}/{total_sortir}")
    print(f"Balok Terlewat    : {balok_lolos}/{total_masuk} ({pct_lolos:.2f}%)")
    print(f"Throughput        : {thr:.2f} objek/menit")


if __name__ == "__main__":
    main()