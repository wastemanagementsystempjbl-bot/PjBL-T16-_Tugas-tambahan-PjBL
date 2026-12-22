import csv
import math
import os
import random
import numpy as np
import matplotlib.pyplot as plt

from robot_youbot import RobotYouBot
from kinematika_mecanum import KinematikaMecanum
from kinematika_lengan_youbot import KinematikaLenganYouBot
from vision_youbot import deteksi_objek_warna
from perencana_rute import (
    hitung_jarak_rute,
    rute_naive,
    rute_nearest_neighbor,
    rute_2opt,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Tes 1 sesi dulu (False). Kalau sudah 5/5, ubah ke True untuk ambil data 10 sesi + grafik KPI.
MODE_10_SESI = False

# Pose lipat lengan agar tidak menghalangi kamera depan saat navigasi
Q_BAWA = [0.0, 0.35, 0.55, 0.35, 0.0]
Q_TEGAK = [0.0, 0.0, 0.0, 0.0, 0.0]

# 5 slot penyimpanan di atas kompartemen punggung (frame lokal /youBot_ref)
SLOT_KOMPARTEMEN = [
    (-0.080, -0.095, 140.0),
    ( 0.000, -0.095, 140.0),
    (+0.080, -0.095, 140.0),
    (-0.050, -0.155, 125.0),
    (+0.050, -0.155, 125.0),
]


def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def kunci_ke_parent(sim, handle_obj, parent_handle):
    """Matikan respondable sebelum dijadikan static di dalam tree dinamis robot (cegah ledakan Bullet)."""
    sim.setObjectInt32Param(handle_obj, sim.shapeintparam_respondable, 0)
    sim.setObjectInt32Param(handle_obj, sim.shapeintparam_static, 1)
    sim.resetDynamicObject(handle_obj)
    sim.setObjectParent(handle_obj, parent_handle, True)


def lepas_ke_fisika(sim, handle_obj):
    """Lepas objek dari robot dan aktifkan kembali gravitasi serta tumbukan fisik."""
    sim.setObjectParent(handle_obj, -1, True)
    sim.setObjectInt32Param(handle_obj, sim.shapeintparam_static, 0)
    sim.setObjectInt32Param(handle_obj, sim.shapeintparam_respondable, 1)
    sim.resetDynamicObject(handle_obj)


def cari_palm_gripper(sim):
    """Mencari handle telapak gripper (Rectangle7) pada KUKA youBot."""
    youbot = sim.getObject("/youBot")
    for h in sim.getObjectsInTree(youbot, sim.handle_all, 0):
        alias = sim.getObjectAlias(h, 2)
        if alias.endswith("/youBotGripperJoint1"):
            return sim.getObjectParent(h)
    for h in sim.getObjectsInTree(youbot, sim.handle_all, 0):
        if sim.getObjectAlias(h, 2).endswith("/Rectangle7"):
            return h
    return sim.getObject("/youBot/youBotArmJoint4")


def gerak_lengan_halus(robot, q_target, durasi_s=0.50):
    q_start = robot.baca_sendi_lengan()
    q_target = np.asarray(q_target, dtype=float)
    n = max(1, int(round(durasi_s / robot.dt)))
    for k in range(1, n + 1):
        tau = k / n
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        robot.kirim_sendi_lengan(q_start + s * (q_target - q_start))
        robot.step(1)
    robot.step(4)


def cari_ik_titik_belakang(kin_arm, cx, cy, z, pitch_awal=135.0):
    """Mencari sudut pitch valid untuk satu titik di area kompartemen punggung."""
    for p_coba in (pitch_awal, 140.0, 135.0, 130.0, 125.0, 120.0, 115.0, 110.0, 105.0, 100.0, 95.0, 145.0):
        try:
            return kin_arm.ik([cx, cy, z], pitch_deg=p_coba, ke_belakang=True)
        except ValueError:
            continue
    return None


def cari_ik_depan(kin_arm, px, py, z, daftar_pitch):
    """Mencari sudut pitch valid untuk satu titik di depan robot."""
    for p_coba in daftar_pitch:
        try:
            return kin_arm.ik([px, py, z], pitch_deg=p_coba), p_coba
        except ValueError:
            continue
    return None, None


def navigasi_holonomik(robot, kin_mec, tx, ty, target_yaw, pos_rintangan, log_xy=None, max_step=260):
    """Navigasi holonomik menuju (tx, ty, target_yaw) dengan gaya tolak rintangan (0 tabrakan)."""
    jarak_tempuh = 0.0
    tabrakan = 0
    x_prev, y_prev, _ = robot.baca_pose_base()
    bin_xy = pos_rintangan[0][:2]

    for _ in range(max_step):
        x, y, yaw = robot.baca_pose_base()
        jarak_tempuh += math.hypot(x - x_prev, y - y_prev)
        x_prev, y_prev = x, y
        if log_xy is not None:
            log_xy.append((x, y))

        if math.hypot(x - bin_xy[0], y - bin_xy[1]) < 0.41:
            tabrakan += 1

        dx_w = tx - x
        dy_w = ty - y
        dist = math.hypot(dx_w, dy_w)
        eyaw = wrap_angle(target_yaw - yaw)

        if dist < 0.045 and abs(eyaw) < math.radians(4.0):
            break

        vx_w = 1.15 * dx_w
        vy_w = 1.15 * dy_w

        for rx, ry, r_aman in pos_rintangan:
            ox, oy = x - rx, y - ry
            d_o = math.hypot(ox, oy)
            if 1e-4 < d_o < r_aman:
                kekuatan = 0.55 * (1.0 / d_o - 1.0 / r_aman) / (d_o + 0.05)
                vx_w += kekuatan * (ox / d_o)
                vy_w += kekuatan * (oy / d_o)

        v_norm = math.hypot(vx_w, vy_w)
        v_maks = 0.32
        if v_norm > v_maks:
            vx_w *= v_maks / v_norm
            vy_w *= v_maks / v_norm

        c, s = math.cos(yaw), math.sin(yaw)
        v_kanan = c * vx_w + s * vy_w
        v_maju = -s * vx_w + c * vy_w
        omega = float(np.clip(1.65 * eyaw, -0.95, 0.95))

        robot.set_kecepatan_roda(kin_mec.ik(v_maju, v_kanan, omega))
        robot.step(1)

    robot.set_kecepatan_roda([0.0, 0.0, 0.0, 0.0])
    robot.step(5)
    return jarak_tempuh, tabrakan


def visual_servoing_mendekat(robot, kin_mec, log_xy=None, max_step=140):
    """STATE VISUAL_SERVOING: mendekati sampah murni dari kamera HSV secara holonomik (omega = 0)."""
    TARGET_ERR_Y = 0.76
    jarak_tempuh = 0.0
    x_prev, y_prev, _ = robot.baca_pose_base()
    last_ex, last_ey = 0.0, -0.50
    pernah_lihat = False

    for _ in range(max_step):
        x, y, _ = robot.baca_pose_base()
        jarak_tempuh += math.hypot(x - x_prev, y - y_prev)
        x_prev, y_prev = x, y
        if log_xy is not None:
            log_xy.append((x, y))

        img = robot.baca_citra_kamera()
        det = deteksi_objek_warna(img, "sampah", min_piksel=10)
        if not det["terdeteksi"]:
            break

        if pernah_lihat and (last_ey - det["err_y"]) > 0.22:
            break

        pernah_lihat = True
        ex = det["err_x"]
        ey_sisa = TARGET_ERR_Y - det["err_y"]
        last_ex, last_ey = ex, det["err_y"]

        if abs(ex) < 0.025 and abs(ey_sisa) < 0.03:
            break

        v_kanan = float(np.clip(0.65 * ex, -0.18, 0.18))
        if abs(ex) > 0.12:
            v_maju = float(np.clip(0.08 * ey_sisa, -0.05, 0.06))
        else:
            v_maju = float(np.clip(0.18 * ey_sisa, -0.08, 0.16))

        robot.set_kecepatan_roda(kin_mec.ik(v_maju, v_kanan, 0.0))
        robot.step(1)

    robot.set_kecepatan_roda([0.0, 0.0, 0.0, 0.0])
    robot.step(5)
    return jarak_tempuh, pernah_lihat, last_ex, last_ey


def ambil_dan_simpan(robot, kin_arm, palm_gripper, handle_sampah, slot_idx):
    """STATE AMBIL & SIMPAN_KOMPARTEMEN: jepit kubus dengan IK analitik lalu simpan di kompartemen."""
    sim = robot.sim
    sx_slot, sy_slot, pitch_slot = SLOT_KOMPARTEMEN[slot_idx]
    percobaan_pertama_ok = False
    berhasil_simpan = False

    for percobaan in (1, 2):
        p_rel = sim.getObjectPosition(handle_sampah, robot.ref)
        px = float(np.clip(p_rel[0], -0.08, 0.08))
        py = float(np.clip(p_rel[1], 0.34, 0.47))

        q_bawah, pitch_pakai = cari_ik_depan(
            kin_arm, px, py, 0.024, (180.0, 175.0, 170.0, 165.0, 160.0, 155.0, 150.0)
        )
        if q_bawah is None:
            print(f"    [IK gagal] posisi ({px:+.3f}, {py:+.3f}) di luar jangkauan")
            continue

        q_atas, _ = cari_ik_depan(kin_arm, px, py, 0.14, (pitch_pakai, 165.0, 155.0, 145.0))
        q_angkat, _ = cari_ik_depan(kin_arm, px, py, 0.20, (160.0, 150.0, 140.0, 130.0))
        if q_atas is None or q_angkat is None:
            continue

        print(
            f"    (percobaan {percobaan}) rel=({p_rel[0]:+.3f}, {p_rel[1]:+.3f}) "
            f"-> target=({px:+.3f}, {py:+.3f}), pitch={pitch_pakai:.0f}"
        )

        robot.set_gripper(tutup=False)
        gerak_lengan_halus(robot, Q_TEGAK, durasi_s=0.45)
        gerak_lengan_halus(robot, q_atas, durasi_s=0.55)
        gerak_lengan_halus(robot, q_bawah, durasi_s=0.50)
        robot.set_gripper(tutup=True)
        robot.step(14)

        # Verifikasi posisi fisik di zona jepit sebelum mengunci pegangan (respondable=0)
        p_cek = sim.getObjectPosition(handle_sampah, robot.ref)
        jarak_jepit = math.hypot(p_cek[0] - px, p_cek[1] - py)
        terjepit = (jarak_jepit < 0.045) and (p_cek[2] < 0.065)

        if terjepit:
            kunci_ke_parent(sim, handle_sampah, palm_gripper)

        gerak_lengan_halus(robot, q_angkat, durasi_s=0.50)
        p_angkat = sim.getObjectPosition(handle_sampah, robot.ref)

        if p_angkat[2] > 0.10:
            if percobaan == 1:
                percobaan_pertama_ok = True

            q_s_atas = cari_ik_titik_belakang(kin_arm, sx_slot, sy_slot, 0.268, pitch_awal=pitch_slot)
            q_s_taruh = cari_ik_titik_belakang(kin_arm, sx_slot, sy_slot, 0.218, pitch_awal=pitch_slot)

            gerak_lengan_halus(robot, Q_TEGAK, durasi_s=0.45)
            if q_s_atas is not None:
                gerak_lengan_halus(robot, q_s_atas, durasi_s=0.50)
            if q_s_taruh is not None:
                gerak_lengan_halus(robot, q_s_taruh, durasi_s=0.40)

            # Buka jari gripper dulu saat kubus masih ghost (respondable=0), baru lepas ke gravitasi
            robot.set_gripper(tutup=False)
            robot.step(8)
            lepas_ke_fisika(sim, handle_sampah)
            robot.step(16)

            if q_s_atas is not None:
                gerak_lengan_halus(robot, q_s_atas, durasi_s=0.40)
            gerak_lengan_halus(robot, Q_TEGAK, durasi_s=0.40)
            gerak_lengan_halus(robot, Q_BAWA, durasi_s=0.45)

            p_tray = sim.getObjectPosition(handle_sampah, robot.ref)
            if abs(p_tray[0]) < 0.145 and -0.265 < p_tray[1] < -0.02 and p_tray[2] > 0.14:
                kunci_ke_parent(sim, handle_sampah, robot.kompartemen)
                berhasil_simpan = True
            break
        else:
            print(f"    [Ambil meleset] jarak_jepit={jarak_jepit*100:.1f} cm, z={p_angkat[2]:.3f} m")
            robot.set_gripper(tutup=False)
            robot.step(8)

    if not berhasil_simpan:
        gerak_lengan_halus(robot, Q_BAWA, durasi_s=0.45)

    return percobaan_pertama_ok, berhasil_simpan


def buang_semua_ke_bin(robot, kin_arm, palm_gripper, daftar_tersimpan):
    """STATE BUANG: ambil tiap kubus dari kompartemen (LIFO) lalu jatuhkan ke dalam tong berongga."""
    sim = robot.sim
    jumlah_terbuang = 0
    bin_pos = np.array(sim.getObjectPosition(robot.tempat_sampah, -1), dtype=float)
    p_bin_rel = np.array(sim.getObjectPosition(robot.tempat_sampah, robot.ref), dtype=float)

    offset_dalam_tong = [
        (-0.035, -0.030),
        (+0.035, -0.030),
        ( 0.000,  0.000),
        (-0.035, +0.030),
        (+0.035, +0.030),
    ]

    for idx_buang, (handle_sampah, slot_idx) in enumerate(reversed(daftar_tersimpan)):
        _, _, pitch_slot = SLOT_KOMPARTEMEN[slot_idx]
        ox, oy = offset_dalam_tong[idx_buang % len(offset_dalam_tong)]
        bx = float(np.clip(p_bin_rel[0] + ox, -0.10, 0.10))
        by = float(np.clip(p_bin_rel[1] + oy, 0.40, 0.54))

        p_cube = sim.getObjectPosition(handle_sampah, robot.ref)
        cx = float(np.clip(p_cube[0], -0.115, 0.115))
        cy = float(np.clip(p_cube[1], -0.200, -0.060))
        cz = float(np.clip(p_cube[2] + 0.006, 0.198, 0.220))

        q_atas = cari_ik_titik_belakang(kin_arm, cx, cy, 0.270, pitch_awal=pitch_slot)
        q_jepit = cari_ik_titik_belakang(kin_arm, cx, cy, cz, pitch_awal=pitch_slot)
        q_bin, _ = cari_ik_depan(kin_arm, bx, by, 0.235, (125.0, 120.0, 115.0, 110.0, 105.0, 100.0, 135.0))

        if q_jepit is None or q_bin is None:
            print(f"    [Buang #{idx_buang+1}] IK di luar jangkauan pada ({cx:+.3f}, {cy:+.3f})")
            continue

        robot.set_gripper(tutup=False)
        gerak_lengan_halus(robot, Q_TEGAK, durasi_s=0.40)
        if q_atas is not None:
            gerak_lengan_halus(robot, q_atas, durasi_s=0.45)
        gerak_lengan_halus(robot, q_jepit, durasi_s=0.45)

        # Tutup gripper dan pindahkan pegangan dari kompartemen ke telapak gripper (tetap respondable=0)
        robot.set_gripper(tutup=True)
        robot.step(14)
        kunci_ke_parent(sim, handle_sampah, palm_gripper)

        if q_atas is not None:
            gerak_lengan_halus(robot, q_atas, durasi_s=0.40)
        gerak_lengan_halus(robot, Q_TEGAK, durasi_s=0.45)
        gerak_lengan_halus(robot, q_bin, durasi_s=0.55)

        # Buka jari gripper dulu, lalu nyalakan lagi fisika gravitasi supaya jatuh ke dalam rongga tong
        robot.set_gripper(tutup=False)
        robot.step(8)
        lepas_ke_fisika(sim, handle_sampah)
        robot.step(24)

        p_akhir = np.array(sim.getObjectPosition(handle_sampah, -1), dtype=float)
        d_bin = float(np.linalg.norm(p_akhir[:2] - bin_pos[:2]))
        masuk = (d_bin < 0.145) and (0.01 < p_akhir[2] < 0.22)
        if masuk:
            jumlah_terbuang += 1
        print(
            f"    [Buang #{idx_buang+1}] d_pusat_tong={d_bin*100:.1f} cm, "
            f"z={p_akhir[2]*100:.1f} cm -> {'MASUK' if masuk else 'MELESET'}"
        )

    gerak_lengan_halus(robot, Q_BAWA, durasi_s=0.45)
    return jumlah_terbuang


def acak_posisi_sampah(seed, bin_xy):
    """Menghasilkan 5 posisi sampah acak yang aman dari robot (0,0), dinding, dan /Tempat_Sampah."""
    rng = random.Random(seed)
    titik = []
    while len(titik) < 5:
        x = round(rng.uniform(-1.15, 1.15), 2)
        y = round(rng.uniform(-1.00, 1.15), 2)
        if math.hypot(x, y) < 0.65:
            continue
        if math.hypot(x - bin_xy[0], y - bin_xy[1]) < 0.72:
            continue
        if any(math.hypot(x - tx, y - ty) < 0.55 for tx, ty in titik):
            continue
        titik.append((x, y))
    return titik


def jalankan_satu_sesi(sesi_ke, posisi_awal_sampah=None, simpan_plot=False):
    robot = RobotYouBot()
    robot.mulai()
    sim = robot.sim
    log_xy = []

    try:
        geo = robot.baca_geometri_scene()
        kin_mec = KinematikaMecanum(geo["r_roda"], geo["lx"], geo["ly"])
        kin_arm = KinematikaLenganYouBot(geo["batas_lengan_rad"])
        palm_gripper = cari_palm_gripper(sim)

        handles_sampah = [sim.getObject(f"/Sampah_{i}") for i in range(1, 6)]
        bin_pos = sim.getObjectPosition(robot.tempat_sampah, -1)
        bin_xy = (float(bin_pos[0]), float(bin_pos[1]))

        if posisi_awal_sampah is not None:
            for h, (sx, sy) in zip(handles_sampah, posisi_awal_sampah):
                sim.setObjectPosition(h, -1, [sx, sy, 0.021])
                sim.setObjectOrientation(h, -1, [0.0, 0.0, 0.0])
            robot.step(5)

        titik_sampah = [tuple(sim.getObjectPosition(h, -1)[:2]) for h in handles_sampah]
        x0, y0, _ = robot.baca_pose_base()
        start_xy = (x0, y0)

        urutan_naive = rute_naive(5)
        urutan_nn = rute_nearest_neighbor(start_xy, titik_sampah)
        urutan_2opt = rute_2opt(start_xy, titik_sampah, bin_xy)

        j_naive = hitung_jarak_rute(start_xy, titik_sampah, urutan_naive, bin_xy)
        j_nn = hitung_jarak_rute(start_xy, titik_sampah, urutan_nn, bin_xy)
        j_2opt = hitung_jarak_rute(start_xy, titik_sampah, urutan_2opt, bin_xy)

        print(f"\n================ SESI {sesi_ke:02d} ================")
        print(f"  Rute Naive ({urutan_naive}) : {j_naive:.2f} m")
        print(f"  Rute NN    ({urutan_nn})    : {j_nn:.2f} m")
        print(f"  Rute 2-Opt ({urutan_2opt})  : {j_2opt:.2f} m (hemat {(1 - j_2opt/j_naive)*100:.1f}%)")

        gerak_lengan_halus(robot, Q_BAWA, durasi_s=0.45)

        t_mulai = robot.waktu_simulasi()
        total_jarak = 0.0
        total_tabrakan = 0
        sukses_ambil_p1 = 0
        tersimpan = []
        belum_diambil = set(urutan_2opt)

        for slot_idx, idx_s in enumerate(urutan_2opt):
            h_s = handles_sampah[idx_s]
            sx, sy = sim.getObjectPosition(h_s, -1)[:2]
            rx, ry, _ = robot.baca_pose_base()

            ang = math.atan2(sy - ry, sx - rx)
            ax = sx - 0.68 * math.cos(ang)
            ay = sy - 0.68 * math.sin(ang)
            if math.hypot(ax - bin_xy[0], ay - bin_xy[1]) < 0.58:
                ang = math.atan2(sy - bin_xy[1], sx - bin_xy[0])
                ax = sx - 0.68 * math.cos(ang)
                ay = sy - 0.68 * math.sin(ang)
            yaw_hadap = wrap_angle(ang - math.pi / 2.0)

            rintangan = [(bin_xy[0], bin_xy[1], 0.62)]
            for idx_lain in belum_diambil:
                if idx_lain != idx_s:
                    lx_s, ly_s = sim.getObjectPosition(handles_sampah[idx_lain], -1)[:2]
                    rintangan.append((lx_s, ly_s, 0.40))

            # STATE 1: NAVIGASI ke titik pendekatan
            d_nav, col = navigasi_holonomik(robot, kin_mec, ax, ay, yaw_hadap, rintangan, log_xy)
            total_jarak += d_nav
            total_tabrakan += col

            # STATE 2: VISUAL SERVOING holonomik (omega = 0)
            d_vis, lihat, _, _ = visual_servoing_mendekat(robot, kin_mec, log_xy)
            total_jarak += d_vis

            # STATE 3 & 4: AMBIL & SIMPAN KOMPARTEMEN
            p1_ok, ok_simpan = ambil_dan_simpan(robot, kin_arm, palm_gripper, h_s, slot_idx)
            belum_diambil.discard(idx_s)
            if p1_ok:
                sukses_ambil_p1 += 1
            if ok_simpan:
                tersimpan.append((h_s, slot_idx))
            print(f"  [Sampah_{idx_s+1}] lihat={lihat} | p1_ok={p1_ok} | tersimpan={ok_simpan}")

        # STATE 5: NAVIGASI KE TEMPAT SAMPAH (berhenti 0.50 m di depan pusat bin)
        rx, ry, _ = robot.baca_pose_base()
        ang_bin = math.atan2(bin_xy[1] - ry, bin_xy[0] - rx)
        bx_stop = bin_xy[0] - 0.50 * math.cos(ang_bin)
        by_stop = bin_xy[1] - 0.50 * math.sin(ang_bin)
        yaw_bin = wrap_angle(ang_bin - math.pi / 2.0)

        d_bin, col_bin = navigasi_holonomik(
            robot, kin_mec, bx_stop, by_stop, yaw_bin, [(bin_xy[0], bin_xy[1], 0.45)], log_xy
        )
        total_jarak += d_bin
        total_tabrakan += col_bin

        # STATE 6: BUANG SEMUA SAMPAH DARI KOMPARTEMEN KE BIN
        terbuang = buang_semua_ke_bin(robot, kin_arm, palm_gripper, tersimpan)
        durasi_s = robot.waktu_simulasi() - t_mulai
        waktu_per_sampah = durasi_s / max(1, terbuang)

        print(
            f"--> HASIL SESI {sesi_ke:02d}: Terbuang={terbuang}/5 ({terbuang*20:.0f}%), "
            f"Ambil P1={sukses_ambil_p1}/5 ({sukses_ambil_p1*20:.0f}%), "
            f"Tabrakan={total_tabrakan}, Jarak={total_jarak:.2f}m, "
            f"Waktu={durasi_s:.1f}s ({waktu_per_sampah:.1f}s/sampah)"
        )

        if simpan_plot and log_xy:
            xs, ys = zip(*log_xy)
            fig, ax = plt.subplots(figsize=(6.5, 6.0))
            ax.plot(xs, ys, "-", color="#1f77b4", linewidth=2, label="Lintasan Robot (2-Opt)")
            ax.plot(x0, y0, "ko", markersize=8, label="Start Robot")
            for idx_u, idx_s in enumerate(urutan_2opt, 1):
                tx, ty = titik_sampah[idx_s]
                ax.plot(tx, ty, "gs", markersize=9)
                ax.text(tx + 0.04, ty + 0.04, f"S{idx_s+1} (#{idx_u})", fontsize=9)
            ling = plt.Circle(bin_xy, 0.15, color="#7f8c8d", alpha=0.85, label="Tempat Sampah")
            ax.add_patch(ling)
            ax.set_aspect("equal")
            ax.set_xlim(-1.6, 1.6)
            ax.set_ylim(-1.4, 1.6)
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_title(f"Lintasan Pengumpulan Sampah Sesi {sesi_ke:02d} (Terbuang {terbuang}/5)")
            ax.legend(loc="lower right", fontsize=8)
            ax.grid(True, alpha=0.4)
            plt.tight_layout()
            plt.savefig(os.path.join(BASE_DIR, "grafik_lintasan_sesi1_soal4.png"), dpi=150)
            plt.close(fig)

        return {
            "sesi": sesi_ke,
            "jarak_naive_m": round(j_naive, 3),
            "jarak_nn_m": round(j_nn, 3),
            "jarak_2opt_m": round(j_2opt, 3),
            "hemat_2opt_pct": round((1.0 - j_2opt / j_naive) * 100.0, 2),
            "jarak_aktual_m": round(total_jarak, 3),
            "waktu_sim_s": round(durasi_s, 2),
            "waktu_per_sampah_s": round(waktu_per_sampah, 2),
            "ambil_p1": sukses_ambil_p1,
            "tersimpan": len(tersimpan),
            "terbuang": terbuang,
            "persen_terbuang": round(terbuang * 20.0, 1),
            "persen_ambil_p1": round(sukses_ambil_p1 * 20.0, 1),
            "tabrakan": total_tabrakan,
        }
    finally:
        robot.berhenti()


def main():
    bin_xy = (-1.10, 1.10)
    if not MODE_10_SESI:
        jalankan_satu_sesi(1, posisi_awal_sampah=None, simpan_plot=True)
        return

    semua_hasil = []
    for sesi in range(1, 11):
        pos_s = None if sesi == 1 else acak_posisi_sampah(seed=400 + sesi, bin_xy=bin_xy)
        res = jalankan_satu_sesi(sesi, posisi_awal_sampah=pos_s, simpan_plot=(sesi == 1))
        semua_hasil.append(res)

    csv_path = os.path.join(BASE_DIR, "log_10sesi_soal4.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(semua_hasil[0].keys()))
        w.writeheader()
        w.writerows(semua_hasil)

    tot_buang = sum(r["terbuang"] for r in semua_hasil)
    tot_p1 = sum(r["ambil_p1"] for r in semua_hasil)
    tot_col = sum(r["tabrakan"] for r in semua_hasil)
    avg_naive = np.mean([r["jarak_naive_m"] for r in semua_hasil])
    avg_nn = np.mean([r["jarak_nn_m"] for r in semua_hasil])
    avg_2opt = np.mean([r["jarak_2opt_m"] for r in semua_hasil])
    avg_t_sampah = np.mean([r["waktu_per_sampah_s"] for r in semua_hasil])

    print("\n============================================================")
    print("  REKAP KPI 10 SESI SOAL 4 (50 OBJEK SAMPAH)")
    print("============================================================")
    print(f"  Sampah Terbuang         : {tot_buang}/50 ({tot_buang*2:.1f}%)  [Target >= 80%]")
    print(f"  Ambil Percobaan Pertama : {tot_p1}/50 ({tot_p1*2:.1f}%)  [Target >= 75%]")
    print(f"  Total Tabrakan          : {tot_col}             [Target = 0]")
    print(f"  Rerata Waktu / Sampah   : {avg_t_sampah:.2f} s")
    print(
        f"  Rerata Jarak Rute       : Naive={avg_naive:.2f}m | NN={avg_nn:.2f}m | 2-Opt={avg_2opt:.2f}m "
        f"(hemat {(1 - avg_2opt/avg_naive)*100:.1f}%)"
    )
    print(f"  CSV disimpan ke         : {csv_path}")

    sesi_idx = [r["sesi"] for r in semua_hasil]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    x = np.arange(len(sesi_idx))
    w_bar = 0.26
    axes[0].bar(x - w_bar, [r["jarak_naive_m"] for r in semua_hasil], w_bar, label="Naive (Urutan Asal)")
    axes[0].bar(x, [r["jarak_nn_m"] for r in semua_hasil], w_bar, label="Nearest-Neighbor")
    axes[0].bar(x + w_bar, [r["jarak_2opt_m"] for r in semua_hasil], w_bar, label="2-Opt (Digunakan)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"S{s}" for s in sesi_idx])
    axes[0].set_ylabel("Panjang Rute Teoritis (m)")
    axes[0].set_title("Perbandingan Optimasi Rute (10 Sesi)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.4)

    axes[1].plot(sesi_idx, [r["persen_terbuang"] for r in semua_hasil], "-o", label="Sampah Terbuang (%)")
    axes[1].plot(sesi_idx, [r["persen_ambil_p1"] for r in semua_hasil], "--s", label="Ambil Percobaan 1 (%)")
    axes[1].axhline(80, color="g", linestyle=":", label="KPI Terbuang >= 80%")
    axes[1].axhline(75, color="orange", linestyle=":", label="KPI Ambil P1 >= 75%")
    axes[1].set_ylim(0, 110)
    axes[1].set_xticks(sesi_idx)
    axes[1].set_xlabel("Sesi Uji")
    axes[1].set_ylabel("Persentase (%)")
    axes[1].set_title(f"KPI 10 Sesi (Terbuang={tot_buang*2:.0f}%, P1={tot_p1*2:.0f}%, Tabrakan={tot_col})")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(True, alpha=0.4)

    plt.tight_layout()
    png_path = os.path.join(BASE_DIR, "grafik_kpi_10sesi_soal4.png")
    plt.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"  Grafik disimpan ke      : {png_path}")


if __name__ == "__main__":
    main()