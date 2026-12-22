import csv
import os
import random
import time
from collections import deque
import numpy as np
import matplotlib.pyplot as plt

from kinematika_dobot import KinematikaDobot
from trajektori_dobot import profil_quintic
from klasifikasi_warna import KELAS_WARNA, baca_warna_sensor
from robot_sorting import RobotSorting

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DURASI_SESI_S = 300.0            # 5 menit waktu simulasi per kecepatan
DAFTAR_KECEPATAN = [0.020, 0.028, 0.045]  # m/s (lambat, optimal, terlalu cepat)
SEED = 42

ZONA_X, ZONA_Y = 0.040, 0.240
CONVEYOR_Z = 0.117
Y_ENTRY = -0.480                 # Awal sabuk konveyor (panjang sabuk 1.0 m)
JARAK_SPAWN = 0.560              # Jarak antar balok di sabuk (m)
Y_BATAS_LOLOS = 0.355            # Batas ujung konveyor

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


def move_j_mantap(robot, q_target, v_max_deg=65.0, durasi_min=0.30, on_step=None):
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

    for _ in range(55):
        if np.max(np.abs(robot.baca_sendi() - q_target)) < np.radians(1.8):
            break
        robot.kirim_sendi(q_target)
        robot.step(1)
        if on_step:
            on_step()


def move_l_cepat(robot, kin, p_target, v_lin=0.18, durasi_min=0.22, on_step=None):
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


def jalankan_satu_kecepatan(v_belt):
    rng = random.Random(SEED)
    robot = RobotSorting()
    robot.mulai()
    t_wall = time.time()
    detail_rows = []

    try:
        params = robot.baca_parameter_scene()
        kin = KinematikaDobot(params)
        base_xy = np.array([params["x_b"], params["y_b"]], dtype=float)
        pos_wadah = robot.baca_posisi_wadah()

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

        # Kalibrasi otomatis arah & kecepatan efektif sabuk
        move_j_mantap(robot, q_ready, v_max_deg=65.0)
        h_kal = antrean_parkir["Merah"].popleft()
        robot.set_pose_objek(h_kal, [ZONA_X, 0.160, CONVEYOR_Z])
        robot.step(4)

        m_conv = robot.sim.getObjectMatrix(robot.conveyor, -1)
        v_cmd = v_belt if m_conv[4] >= 0.0 else -v_belt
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
        robot.step(12)
        t_c2 = robot.waktu_simulasi()
        y_c2 = float(robot.posisi_objek(h_kal)[1])
        v_eff = (y_c2 - y_trigger_kal) / max(t_c2 - t_c1, 1e-4)

        robot.set_conveyor(0.0)
        robot.set_pose_objek(h_kal, parkir_pos(0))
        antrean_parkir["Merah"].append(h_kal)
        robot.step(4)

        print(f"\n============================================================")
        print(f"  UJI KECEPATAN v = {v_belt:.3f} m/s (v_eff={v_eff:.4f} m/s, 5 menit)")
        print(f"============================================================")

        dek_warna = deque(buat_paket_warna(rng))
        counter_drop = {w: 0 for w in KELAS_WARNA}
        balok_lolos = 0
        sudah_ditarget = set()
        t_mulai = 0.0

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
                    t_rel = robot.waktu_simulasi() - t_mulai
                    detail_rows.append({
                        "v_belt_ms": v_belt,
                        "t_s": round(t_rel, 2),
                        "warna_aktual": w_c,
                        "warna_prediksi": "TERLEWAT",
                        "jarak_wadah_mm": -1.0,
                        "status": "TERLEWAT",
                    })

            if len(di_konveyor) < 3:
                bisa = all(robot.posisi_objek(h_c)[1] > Y_ENTRY + JARAK_SPAWN for h_c in di_konveyor)
                if bisa:
                    h_b, _ = ambil_dari_pool()
                    robot.set_pose_objek(h_b, [ZONA_X, Y_ENTRY, CONVEYOR_Z])
                    di_konveyor.append(h_b)

        h_first, _ = ambil_dari_pool()
        robot.set_pose_objek(h_first, [ZONA_X, 0.120, CONVEYOR_Z])
        di_konveyor.append(h_first)
        robot.step(3)

        robot.set_conveyor(v_cmd)
        t_mulai = robot.waktu_simulasi()
        t_batas = t_mulai + DURASI_SESI_S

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

            # Ambil sambil bergerak (prediksi y_pred)
            p_start_tip = kin.fk(robot.baca_sendi())
            y_start = float(p_start_tip[1])
            z_start = float(p_start_tip[2])
            n_turun = max(9, int(round(0.50 / robot.dt)))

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

            y_hold = y_trigger_kal + v_eff * (robot.waktu_simulasi() - t_det)
            for _ in range(6):
                t_look = robot.waktu_simulasi() + robot.dt
                y_hold = min(0.335, y_trigger_kal + v_eff * (t_look - t_det))
                robot.kirim_sendi(kin.ik([ZONA_X, y_hold, Z_PICK]))
                robot.step(1)
                kelola_konveyor()

            move_l_cepat(robot, kin, [ZONA_X, y_hold, Z_READY], v_lin=0.18, durasi_min=0.22, on_step=kelola_konveyor)

            if h_target in di_konveyor:
                di_konveyor.remove(h_target)
            sudah_ditarget.discard(h_target)

            w_xy = pos_wadah[tujuan_warna]
            sisi = -0.014 if (counter_drop[tujuan_warna] % 2 == 0) else 0.014
            counter_drop[tujuan_warna] += 1
            drop_xy = offset_tangensial(base_xy, w_xy, sisi)
            p_drop_atas = np.array([drop_xy[0], drop_xy[1], Z_WADAH_ATAS])
            p_drop_bawah = np.array([drop_xy[0], drop_xy[1], Z_WADAH_DROP])

            move_j_mantap(robot, kin.ik(p_drop_atas), v_max_deg=65.0, durasi_min=0.30, on_step=kelola_konveyor)
            move_l_cepat(robot, kin, p_drop_bawah, v_lin=0.18, durasi_min=0.22, on_step=kelola_konveyor)

            robot.set_suction(False)
            for _ in range(5):
                robot.step(1)
                kelola_konveyor()

            move_l_cepat(robot, kin, p_drop_atas, v_lin=0.18, durasi_min=0.18, on_step=kelola_konveyor)
            move_j_mantap(robot, q_ready, v_max_deg=65.0, durasi_min=0.30, on_step=kelola_konveyor)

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
            detail_rows.append({
                "v_belt_ms": v_belt,
                "t_s": round(t_rel, 2),
                "warna_aktual": warna_aktual,
                "warna_prediksi": warna_pred,
                "jarak_wadah_mm": round(jarak_mm, 1),
                "status": "OK" if ok else "GAGAL",
            })
            print(
                f"  [{t_rel:5.1f}s] #{total_sortir:02d} | {warna_aktual:<5s}->{warna_pred:<5s} "
                f"| Jarak={jarak_mm:4.1f}mm -> {'OK' if ok else 'GAGAL'} (lolos={balok_lolos})"
            )

        dur_sim = robot.waktu_simulasi() - t_mulai
    finally:
        robot.berhenti()

    total_masuk = total_sortir + balok_lolos
    akurasi_sortir = 100.0 * total_benar / max(total_sortir, 1)
    akurasi_warna = 100.0 * warna_ok_cnt / max(total_sortir, 1)
    persen_lolos = 100.0 * balok_lolos / max(total_masuk, 1)
    throughput = total_benar / max(dur_sim / 60.0, 1e-6)
    lolos_kpi = (akurasi_sortir >= 95.0) and (persen_lolos <= 5.0)

    ringkasan = {
        "v_belt_ms": v_belt,
        "durasi_sim_s": round(dur_sim, 1),
        "waktu_pc_s": round(time.time() - t_wall, 1),
        "total_masuk": total_masuk,
        "tersortir_benar": total_benar,
        "balok_terlewat": balok_lolos,
        "akurasi_warna_pct": round(akurasi_warna, 2),
        "ketepatan_sortir_pct": round(akurasi_sortir, 2),
        "persen_terlewat_pct": round(persen_lolos, 2),
        "throughput_opm": round(throughput, 2),
        "lolos_kpi": "YA" if lolos_kpi else "TIDAK",
    }
    print(
        f"--> Ringkasan v={v_belt:.3f} m/s: Benar={total_benar}/{total_sortir} ({akurasi_sortir:.1f}%), "
        f"Terlewat={balok_lolos}/{total_masuk} ({persen_lolos:.1f}%), "
        f"Throughput={throughput:.2f} balok/menit [KPI: {ringkasan['lolos_kpi']}]"
    )
    return ringkasan, detail_rows


def main():
    semua_ringkasan = []
    semua_detail = []

    for v in DAFTAR_KECEPATAN:
        r, d = jalankan_satu_kecepatan(v)
        semua_ringkasan.append(r)
        semua_detail.extend(d)

    # Simpan CSV ringkasan & detail
    csv_ringkasan = os.path.join(BASE_DIR, "log_optimasi_kecepatan_soal3.csv")
    with open(csv_ringkasan, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(semua_ringkasan[0].keys()))
        w.writeheader()
        w.writerows(semua_ringkasan)

    csv_detail = os.path.join(BASE_DIR, "log_detail_optimasi_soal3.csv")
    with open(csv_detail, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(semua_detail[0].keys()))
        w.writeheader()
        w.writerows(semua_detail)

    print("\n======================================================================")
    print("   TABEL OPTIMASI KECEPATAN KONVEYOR (UJI 5 MENIT TANPA HENTI)")
    print("======================================================================")
    print(f"{'v (m/s)':>8s} | {'Benar':>6s} | {'Lolos':>6s} | {'Sortir%':>8s} | {'Lolos%':>7s} | {'Throughput':>11s} | {'KPI':>5s}")
    print("-" * 70)
    for r in semua_ringkasan:
        print(
            f"{r['v_belt_ms']:8.3f} | {r['tersortir_benar']:6d} | {r['balok_terlewat']:6d} | "
            f"{r['ketepatan_sortir_pct']:7.2f}% | {r['persen_terlewat_pct']:6.2f}% | "
            f"{r['throughput_opm']:8.2f}/m | {r['lolos_kpi']:>5s}"
        )

    # Buat grafik optimasi 2 panel
    v_list = [r["v_belt_ms"] for r in semua_ringkasan]
    thr_list = [r["throughput_opm"] for r in semua_ringkasan]
    acc_list = [r["ketepatan_sortir_pct"] for r in semua_ringkasan]
    miss_list = [r["persen_terlewat_pct"] for r in semua_ringkasan]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    axes[0].plot(v_list, thr_list, marker="o", linewidth=2, color="#1f77b4")
    for x, y in zip(v_list, thr_list):
        axes[0].annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold")
    axes[0].set_xlabel("Kecepatan Konveyor (m/s)")
    axes[0].set_ylabel("Throughput (balok benar/menit)")
    axes[0].set_title("Throughput vs Kecepatan Konveyor (5 Menit)")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(v_list, acc_list, marker="s", linewidth=2, color="#2ca02c", label="Ketepatan Sortir (%)")
    axes[1].plot(v_list, miss_list, marker="^", linewidth=2, color="#d62728", label="Balok Terlewat (%)")
    axes[1].axhline(95.0, color="#2ca02c", linestyle=":", alpha=0.7, label="Target Sortir >= 95%")
    axes[1].axhline(5.0, color="#d62728", linestyle=":", alpha=0.7, label="Batas Terlewat <= 5%")
    axes[1].set_xlabel("Kecepatan Konveyor (m/s)")
    axes[1].set_ylabel("Persentase (%)")
    axes[1].set_ylim(-5, 108)
    axes[1].set_title("Akurasi Sortir & Balok Terlewat vs Kecepatan")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="center right", fontsize=8.5)

    plt.tight_layout()
    png_path = os.path.join(BASE_DIR, "grafik_optimasi_kecepatan_soal3.png")
    plt.savefig(png_path, dpi=180)
    plt.close()

    print(f"\nRingkasan CSV : {csv_ringkasan}")
    print(f"Detail CSV    : {csv_detail}")
    print(f"Grafik PNG    : {png_path}")


if __name__ == "__main__":
    main()