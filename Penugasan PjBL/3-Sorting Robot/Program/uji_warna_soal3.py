import csv
import math
import os
import random
import numpy as np
import matplotlib.pyplot as plt
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from klasifikasi_warna import KELAS_WARNA, baca_warna_sensor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPEL_PER_KELAS = 50
SEED = 42

WARNA_DASAR = {
    "Merah": ("/Balok_Merah", [0.95, 0.08, 0.08]),
    "Hijau": ("/Balok_Hijau", [0.08, 0.90, 0.10]),
    "Biru":  ("/Balok_Biru",  [0.10, 0.20, 0.95]),
}

ZONA_X, ZONA_Y, ZONA_Z = 0.040, 0.240, 0.117


def clamp01(val):
    return max(0.0, min(1.0, val))


def main():
    rng = random.Random(SEED)
    client = RemoteAPIClient()
    sim = client.require("sim")

    vis = sim.getObject("/Vision_sensor")
    handles = {k: sim.getObject(path) for k, (path, _) in WARNA_DASAR.items()}

    if sim.getSimulationState() != sim.simulation_stopped:
        sim.stopSimulation()
        while sim.getSimulationState() != sim.simulation_stopped:
            pass

    # Cek objek apa saja di sekitar ujung konveyor (untuk melacak objek merah ekstra)
    print("=== CEK OBJEK DI SEKITAR ZONA AMBIL (y = 0.18..0.38) ===")
    for h in sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 0):
        pos = sim.getObjectPosition(h, -1)
        if -0.10 <= pos[0] <= 0.18 and 0.18 <= pos[1] <= 0.38:
            print(f"  {sim.getObjectAlias(h, 2):<35s} | Pos=({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f})")

    sim.setStepping(True)
    sim.startSimulation()

    for _ in range(2):
        sim.step()

    log_rows = []
    label_to_idx = {k: i for i, k in enumerate(KELAS_WARNA)}
    cm = np.zeros((3, 3), dtype=int)
    jumlah_kosong = 0

    print(f"\nMemulai pengujian klasifikasi warna: {SAMPEL_PER_KELAS} sampel x 3 kelas = {SAMPEL_PER_KELAS * 3} sampel...")

    try:
        for kelas in KELAS_WARNA:
            h_aktif = handles[kelas]
            rgb_base = WARNA_DASAR[kelas][1]

            # Parkirkan 2 balok lain DI LUAR sabuk konveyor (di lantai jauh, x = -0.45)
            parkir_idx = 0
            for k_lain, h_lain in handles.items():
                if k_lain != kelas:
                    sim.setObjectPosition(h_lain, -1, [-0.45, -0.20 - 0.12 * parkir_idx, 0.03])
                    sim.setObjectOrientation(h_lain, -1, [0.0, 0.0, 0.0])
                    sim.resetDynamicObject(h_lain)
                    parkir_idx += 1

            benar_kelas = 0
            for i in range(1, SAMPEL_PER_KELAS + 1):
                dx = rng.uniform(-0.012, 0.012)
                dy = rng.uniform(-0.012, 0.012)
                dyaw = math.radians(rng.uniform(-15.0, 15.0))
                faktor_cahaya = rng.uniform(0.82, 1.12)
                rgb_variasi = [
                    clamp01(c * faktor_cahaya + rng.uniform(-0.04, 0.04))
                    for c in rgb_base
                ]

                sim.setShapeColor(h_aktif, None, sim.colorcomponent_ambient_diffuse, rgb_variasi)
                sim.setObjectPosition(h_aktif, -1, [ZONA_X + dx, ZONA_Y + dy, ZONA_Z])
                sim.setObjectOrientation(h_aktif, -1, [0.0, 0.0, dyaw])
                sim.resetDynamicObject(h_aktif)

                sim.step()
                pred, info = baca_warna_sensor(sim, vis)

                benar = (pred == kelas)
                if benar:
                    benar_kelas += 1

                if pred in label_to_idx:
                    cm[label_to_idx[kelas], label_to_idx[pred]] += 1
                else:
                    jumlah_kosong += 1

                log_rows.append({
                    "sampel": len(log_rows) + 1,
                    "kelas_aktual": kelas,
                    "kelas_prediksi": pred,
                    "benar": int(benar),
                    "dx_mm": round(dx * 1000.0, 2),
                    "dy_mm": round(dy * 1000.0, 2),
                    "yaw_deg": round(math.degrees(dyaw), 2),
                    "hue_deg": round(info["hue_deg"], 2),
                    "sat_mean": round(info["sat_mean"], 3),
                    "val_mean": round(info["val_mean"], 3),
                    "rasio_fg": round(info["rasio_fg"], 3),
                })

            print(f"  Kelas {kelas:<5s}: {benar_kelas}/{SAMPEL_PER_KELAS} benar ({100.0 * benar_kelas / SAMPEL_PER_KELAS:.2f}%)")
    finally:
        sim.stopSimulation()
        while sim.getSimulationState() != sim.simulation_stopped:
            pass

    total = len(log_rows)
    total_benar = sum(r["benar"] for r in log_rows)
    akurasi = 100.0 * total_benar / total

    print("\n=== HASIL UJI KLASIFIKASI WARNA (SOAL 3) ===")
    print(f"Total Sampel   : {total} ({SAMPEL_PER_KELAS}/kelas)")
    print(f"Prediksi Benar : {total_benar}/{total}")
    print(f"Terbaca Kosong : {jumlah_kosong}")
    print(f"Akurasi Total  : {akurasi:.2f}%  (Target KPI >= 98.0%)")
    print("\nConfusion Matrix (Baris = Aktual, Kolom = Prediksi):")
    print(f"{'':<8s} {'Merah':>7s} {'Hijau':>7s} {'Biru':>7s}")
    for idx, nama in enumerate(KELAS_WARNA):
        print(f"{nama:<8s} {cm[idx,0]:7d} {cm[idx,1]:7d} {cm[idx,2]:7d}")

    csv_path = os.path.join(BASE_DIR, "log_uji_warna_soal3.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"\nLog disimpan ke: {csv_path}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks(range(3))
    axes[0].set_yticks(range(3))
    axes[0].set_xticklabels(KELAS_WARNA)
    axes[0].set_yticklabels(KELAS_WARNA)
    axes[0].set_xlabel("Prediksi Sensor")
    axes[0].set_ylabel("Kelas Aktual")
    axes[0].set_title(f"Confusion Matrix Klasifikasi Warna\n(Akurasi = {akurasi:.2f}%, n = {total})")
    for r in range(3):
        for c in range(3):
            val = cm[r, c]
            warna_teks = "white" if val > SAMPEL_PER_KELAS * 0.5 else "black"
            axes[0].text(c, r, str(val), ha="center", va="center", color=warna_teks, fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    warna_plot = {"Merah": "#d62728", "Hijau": "#2ca02c", "Biru": "#1f77b4"}
    for kelas in KELAS_WARNA:
        hues = [r["hue_deg"] for r in log_rows if r["kelas_aktual"] == kelas and r["hue_deg"] >= 0]
        sats = [r["sat_mean"] for r in log_rows if r["kelas_aktual"] == kelas and r["hue_deg"] >= 0]
        axes[1].scatter(hues, sats, label=kelas, color=warna_plot[kelas], alpha=0.75, edgecolors="k", linewidths=0.4)
    axes[1].set_xlim(-5, 365)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel("Hue Rata-Rata (derajat)")
    axes[1].set_ylabel("Saturasi Rata-Rata")
    axes[1].set_title("Distribusi Fitur HSV (150 Sampel Uji)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    png_path = os.path.join(BASE_DIR, "grafik_confusion_matrix_soal3.png")
    plt.savefig(png_path, dpi=180)
    plt.close()
    print(f"Grafik disimpan ke: {png_path}")


if __name__ == "__main__":
    main()