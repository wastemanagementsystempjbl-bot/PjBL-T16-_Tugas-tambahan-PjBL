import csv
import os
import random
import time
from collections import deque
import numpy as np
import matplotlib.pyplot as plt

from Program.Kinematika import KinematikaDobot
from Program.Trajektori import move_j, move_l
from Program.KlasifikasiWarna import KELAS_WARNA, baca_warna_sensor
from Program.Sorting import RobotSorting

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DURASI_TARGET_S = 300.0  # 5 menit waktu simulasi kontinu
SEED = 42
V_BELT = 0.045           # m/s
ZONA_X, ZONA_Y = 0.040, 0.240
CONVEYOR_Z = 0.117
Y_ENTRY = -0.020
MIN_JARAK_ENTRY = 0.120  # m

Z_PICK_ATAS = 0.175
Z_WADAH_ATAS = 0.165
Z_WADAH_DROP = 0.105
RADIUS_WADAH_OK = 0.085  # m


def buat_paket_warna(rng):
    """Antrean warna acak yang seimbang (Merah, Hijau, Biru muncul merata)."""
    paket = list(KELAS_WARNA) * 2
    rng.shuffle(paket)
    return paket


def parkir_pos(idx):
    """Posisi parkir sementara jauh di luar jangkauan konveyor & kamera."""
    return [-0.55 - 0.08 * (idx % 3), -0.35 + 0.10 * (idx // 3), 0.025]


def move_j_mantap(robot, q_target, v_max_deg=45.0, durasi_min=0.45):
    """MoveJ lalu pastikan sendi benar-benar sampai di target sebelum lanjut MoveL."""
    q_target = np.asarray(q_target, dtype=float)
    move_j(robot, q_target, v_max_deg=v_max_deg, durasi_min=durasi_min)
    for _ in range(80):
        if np.max(np.abs(robot.baca_sendi() - q_target)) < np.radians(1.2):
            break
        robot.kirim_sendi(q_target)
        robot.step(1)


def offset_tangensial(base_xy, wadah_xy, geser_m):
    """Geser titik jatuh menyamping (tangensial) agar jarak ke base Dobot tetap aman."""
    v = wadah_xy - base_xy
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return wadah_xy.copy()
    t = np.array([-v[1] / norm, v[0] / norm])
    return wadah_xy + geser_m * t


def main():
    rng = random.Random(SEED)
    robot = RobotSorting()
    robot.mulai()

    log_rows = []
    t_wall_start = time.time()

    try:
        params = robot.baca_parameter_scene()
        kin = KinematikaDobot(params)
        base_xy = np.array([params["x_b"], params["y_b"]], dtype=float)
        pos_wadah = robot.baca_posisi_wadah()
        q_standby = np.radians([0.0, 15.0, 10.0, 0.0])

        pool_per_warna, warna_dari_handle = robot.siapkan_pool_balok(jumlah_per_warna=3)

        antrean_parkir = {w: deque(pool_per_warna[w]) for w in KELAS_WARNA}
        antrean_wadah = {w: deque() for w in KELAS_WARNA}
        di_konveyor = []

        idx_p = 0
        for w in KELAS_WARNA:
            for h in pool_per_warna[w]:
                robot.set_pose_objek(h, parkir_pos(idx_p))
                idx_p += 1

        dek_warna = deque(buat_paket_warna(rng))
        counter_drop = {w: 0 for w in KELAS_WARNA}

        def ambil_balok_untuk_konveyor():
            if not dek_warna:
                dek_warna.extend(buat_paket_warna(rng))
            w = dek_warna.popleft()
            if antrean_parkir[w]:
                h = antrean_parkir[w].popleft()
            else:
                h = antrean_wadah[w].popleft()
            return h, w

        def spawn_di_konveyor(y_pos):
            h, w = ambil_balok_untuk_konveyor()
            robot.set_pose_objek(h, [ZONA_X, y_pos, CONVEYOR_Z], [0.0, 0.0, 0.0])
            di_konveyor.append(h)
            return h

        # Isi 2 balok awal di sabuk konveyor
        h_uji = spawn_di_konveyor(0.110)
        spawn_di_konveyor(Y_ENTRY)
        robot.step(5)

        # Kalibrasi arah gerak konveyor menuju +Y (stasiun sensor)
        m_conv = robot.sim.getObjectMatrix(robot.conveyor, -1)
        v_maju = V_BELT if m_conv[4] >= 0.0 else -V_BELT
        y_awal = robot.posisi_objek(h_uji)[1]
        robot.set_conveyor(v_maju)
        robot.step(12)
        if robot.posisi_objek(h_uji)[1] < y_awal - 0.001:
            v_maju = -v_maju
            robot.set_conveyor(v_maju)
        robot.set_conveyor(0.0)
        robot.step(5)

        move_j_mantap(robot, q_standby, v_max_deg=45.0, durasi_min=0.35)

        t_sim_mulai = robot.waktu_simulasi()
        t_batas = t_sim_mulai + DURASI_TARGET_S
        print(f"Memulai simulasi sortir kontinu selama {DURASI_TARGET_S:.0f} detik (5 menit) waktu simulasi...")
        print(f"Arah kecepatan konveyor terkalibrasi: v = {v_maju:+.3f} m/s\n")

        obj_id = 0
        while robot.waktu_simulasi() < t_batas:
            bisa_spawn = True
            for h_c in di_konveyor:
                if robot.posisi_objek(h_c)[1] < Y_ENTRY + MIN_JARAK_ENTRY:
                    bisa_spawn = False
                    break
            if bisa_spawn and len(di_konveyor) < 3:
                spawn_di_konveyor(Y_ENTRY)

            t_siklus_awal = robot.waktu_simulasi()
            robot.set_conveyor(v_maju)
            h_target = -1

            while robot.waktu_simulasi() < t_batas:
                robot.step(1)
                det, h_det = robot.baca_proximity()
                if det:
                    if h_det in warna_dari_handle:
                        h_target = h_det
                        break
                    kandidat = [
                        (abs(robot.posisi_objek(hc)[1] - ZONA_Y), hc)
                        for hc in di_konveyor
                    ]
                    if kandidat:
                        kandidat.sort()
                        if kandidat[0][0] < 0.06:
                            h_target = kandidat[0][1]
                            break

            robot.set_conveyor(0.0)
            if h_target == -1 or robot.waktu_simulasi() >= t_batas:
                break

            # Tunggu balok berhenti meluncur
            y_prev = robot.posisi_objek(h_target)[1]
            diam_cnt = 0
            for _ in range(45):
                robot.step(1)
                y_now = robot.posisi_objek(h_target)[1]
                if abs(y_now - y_prev) < 0.0004:
                    diam_cnt += 1
                    if diam_cnt >= 3:
                        break
                else:
                    diam_cnt = 0
                y_prev = y_now

            t_deteksi = robot.waktu_simulasi()
            warna_aktual = warna_dari_handle[h_target]

            # 1. Klasifikasi warna dengan Vision_sensor (voting 3 frame)
            votes = []
            info_akhir = {"hue_deg": -1.0}
            for _ in range(3):
                lbl, info_akhir = baca_warna_sensor(robot.sim, robot.vis_sensor)
                votes.append(lbl)
                robot.step(1)
            warna_pred = max(set(votes), key=votes.count)
            warna_benar = (warna_pred == warna_aktual)

            tujuan_warna = warna_pred if warna_pred in pos_wadah else "Merah"

            # 2. Ambil balok dari konveyor
            p_blk = robot.posisi_objek(h_target)
            p_pick_atas = np.array([p_blk[0], p_blk[1], Z_PICK_ATAS])
            p_pick_bawah = np.array([p_blk[0], p_blk[1], p_blk[2] + 0.0165])

            move_j_mantap(robot, kin.ik(p_pick_atas), v_max_deg=45.0, durasi_min=0.45)
            move_l(robot, kin, p_pick_bawah, v_lin=0.14, durasi_min=0.30)

            robot.set_suction(True)
            robot.step(8)
            move_l(robot, kin, p_pick_atas, v_lin=0.14, durasi_min=0.30)

            # Jika belum menempel, coba turun 2 mm lebih rendah
            if robot.posisi_objek(h_target)[2] < 0.145:
                robot.set_suction(False)
                robot.step(3)
                p_blk2 = robot.posisi_objek(h_target)
                move_l(robot, kin, np.array([p_blk2[0], p_blk2[1], p_blk2[2] + 0.014]), v_lin=0.12, durasi_min=0.25)
                robot.set_suction(True)
                robot.step(8)
                move_l(robot, kin, p_pick_atas, v_lin=0.14, durasi_min=0.30)

            if h_target in di_konveyor:
                di_konveyor.remove(h_target)

            # 3. Bawa & lepaskan ke mangkuk tujuan
            w_xy = pos_wadah[tujuan_warna]
            sisi = -0.014 if (counter_drop[tujuan_warna] % 2 == 0) else 0.014
            counter_drop[tujuan_warna] += 1
            drop_xy = offset_tangensial(base_xy, w_xy, sisi)
            p_drop_atas = np.array([drop_xy[0], drop_xy[1], Z_WADAH_ATAS])
            p_drop_bawah = np.array([drop_xy[0], drop_xy[1], Z_WADAH_DROP])

            move_j_mantap(robot, kin.ik(p_drop_atas), v_max_deg=45.0, durasi_min=0.50)
            move_l(robot, kin, p_drop_bawah, v_lin=0.14, durasi_min=0.30)

            robot.set_suction(False)
            robot.step(10)
            move_l(robot, kin, p_drop_atas, v_lin=0.14, durasi_min=0.25)

            # Kembali ke standby
            move_j_mantap(robot, q_standby, v_max_deg=45.0, durasi_min=0.40)
            robot.step(4)

            # 4. Verifikasi fisik posisi balok di dalam mangkuk
            p_akhir = robot.posisi_objek(h_target)
            w_benar_xy = pos_wadah[warna_aktual]
            jarak_ke_wadah_benar = float(np.linalg.norm(p_akhir[:2] - w_benar_xy))
            sortir_benar = (jarak_ke_wadah_benar <= RADIUS_WADAH_OK) and (p_akhir[2] < 0.12)

            if sortir_benar:
                antrean_wadah[warna_aktual].append(h_target)
            else:
                antrean_parkir[warna_aktual].append(h_target)
                robot.set_pose_objek(h_target, parkir_pos(0))

            t_selesai = robot.waktu_simulasi()
            t_rel = t_selesai - t_sim_mulai
            durasi_siklus = t_selesai - t_siklus_awal
            obj_id += 1
            throughput_opm = obj_id / max(t_rel / 60.0, 1e-6)

            log_rows.append({
                "objek_ke": obj_id,
                "t_deteksi_s": round(t_deteksi - t_sim_mulai, 2),
                "t_selesai_s": round(t_rel, 2),
                "waktu_siklus_s": round(durasi_siklus, 2),
                "warna_aktual": warna_aktual,
                "warna_prediksi": warna_pred,
                "hue_deg": round(info_akhir["hue_deg"], 1),
                "warna_benar": int(warna_benar),
                "jarak_wadah_mm": round(jarak_ke_wadah_benar * 1000.0, 1),
                "sortir_benar": int(sortir_benar),
                "throughput_opm": round(throughput_opm, 2),
            })

            status = "OK" if sortir_benar else "GAGAL"
            print(
                f"[{t_rel:6.1f}s / {DURASI_TARGET_S:.0f}s] #{obj_id:02d} "
                f"| Aktual={warna_aktual:<5s} Pred={warna_pred:<5s} "
                f"| Siklus={durasi_siklus:4.2f}s | Jarak={jarak_ke_wadah_benar*1000:4.1f}mm -> {status}"
            )

        durasi_sim_total = robot.waktu_simulasi() - t_sim_mulai
    finally:
        robot.berhenti()

    durasi_nyata = time.time() - t_wall_start
    total = len(log_rows)
    if total == 0:
        print("Tidak ada objek yang sempat disortir.")
        return

    jml_warna_ok = sum(r["warna_benar"] for r in log_rows)
    jml_sortir_ok = sum(r["sortir_benar"] for r in log_rows)
    akurasi_warna = 100.0 * jml_warna_ok / total
    akurasi_sortir = 100.0 * jml_sortir_ok / total
    rata_siklus = float(np.mean([r["waktu_siklus_s"] for r in log_rows]))
    throughput_akhir = total / (durasi_sim_total / 60.0)

    print("\n============================================================")
    print("   RINGKASAN UJI SORTIR KONTINU 5 MENIT (SOAL 3)")
    print("============================================================")
    print(f"Durasi Simulasi     : {durasi_sim_total:.1f} detik ({durasi_sim_total/60.0:.2f} menit)")
    print(f"Waktu Eksekusi PC   : {durasi_nyata:.1f} detik")
    print(f"Total Objek Disortir: {total} balok")
    print(f"Akurasi Warna Live  : {jml_warna_ok}/{total} ({akurasi_warna:.2f}%)  [KPI >= 98%]")
    print(f"Ketepatan Sortir    : {jml_sortir_ok}/{total} ({akurasi_sortir:.2f}%)  [KPI >= 95%]")
    print(f"Waktu Siklus Rerata : {rata_siklus:.2f} detik/objek")
    print(f"Throughput Sistem   : {throughput_akhir:.2f} objek/menit")
    print("\nRincian per Kelas Warna:")
    for w in KELAS_WARNA:
        sub = [r for r in log_rows if r["warna_aktual"] == w]
        ok_w = sum(r["sortir_benar"] for r in sub)
        pct_w = 100.0 * ok_w / len(sub) if sub else 0.0
        print(f"  - {w:<5s}: {ok_w:2d}/{len(sub):2d} berhasil ({pct_w:.2f}%)")

    csv_path = os.path.join(BASE_DIR, "log_sorting_5menit_soal3.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"\nLog disimpan ke   : {csv_path}")

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    benar_per_w = [sum(r["sortir_benar"] for r in log_rows if r["warna_aktual"] == w) for w in KELAS_WARNA]
    gagal_per_w = [sum(1 - r["sortir_benar"] for r in log_rows if r["warna_aktual"] == w) for w in KELAS_WARNA]
    x_pos = np.arange(len(KELAS_WARNA))
    warna_bar = ["#d62728", "#2ca02c", "#1f77b4"]
    bars = axes[0].bar(x_pos, benar_per_w, color=warna_bar, alpha=0.85, label="Berhasil")
    axes[0].bar(x_pos, gagal_per_w, bottom=benar_per_w, color="#7f7f7f", alpha=0.7, label="Gagal")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(KELAS_WARNA)
    axes[0].set_ylabel("Jumlah Objek (balok)")
    axes[0].set_title(f"Hasil Sortir per Warna (5 Menit)\nKetepatan = {akurasi_sortir:.2f}% ({jml_sortir_ok}/{total})")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend()
    for bar, b_val, g_val in zip(bars, benar_per_w, gagal_per_w):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            b_val + g_val + 0.3,
            f"{b_val}/{b_val + g_val}",
            ha="center", va="bottom", fontweight="bold",
        )

    t_s = [r["t_selesai_s"] for r in log_rows]
    siklus_s = [r["waktu_siklus_s"] for r in log_rows]
    thr_opm = [r["throughput_opm"] for r in log_rows]

    ax2 = axes[1]
    l1 = ax2.plot(t_s, siklus_s, marker="o", markersize=4, color="#1f77b4", label="Waktu Siklus (detik)")
    ax2.set_xlabel("Waktu Simulasi (detik)")
    ax2.set_ylabel("Waktu Siklus (detik/objek)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.grid(True, linestyle="--", alpha=0.4)

    ax2b = ax2.twinx()
    l2 = ax2b.plot(t_s, thr_opm, marker="s", markersize=3.5, linestyle="--", color="#ff7f0e", label="Throughput (objek/menit)")
    ax2b.set_ylabel("Throughput Kumulatif (objek/menit)", color="#ff7f0e")
    ax2b.tick_params(axis="y", labelcolor="#ff7f0e")
    ax2.set_title(f"Stabilitas Operasi Kontinu ({durasi_sim_total/60.0:.1f} Menit)\nThroughput Akhir = {throughput_akhir:.2f} objek/menit")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="lower right")

    plt.tight_layout()
    png_path = os.path.join(BASE_DIR, "grafik_performa_sorting_soal3.png")
    plt.savefig(png_path, dpi=180)
    plt.close()
    print(f"Grafik disimpan ke: {png_path}")


if __name__ == "__main__":
    main()