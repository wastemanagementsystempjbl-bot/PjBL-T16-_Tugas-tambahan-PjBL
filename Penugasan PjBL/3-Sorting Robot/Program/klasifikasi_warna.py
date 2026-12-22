import math
import numpy as np

KELAS_WARNA = ["Merah", "Hijau", "Biru"]


def rgb_to_hsv_np(rgb_norm: np.ndarray):
    """Konversi array RGB ter-normalisasi [0..1] (H, W, 3) ke HSV (H dalam 0..360 deg)."""
    r = rgb_norm[..., 0]
    g = rgb_norm[..., 1]
    b = rgb_norm[..., 2]

    cmax = np.max(rgb_norm, axis=-1)
    cmin = np.min(rgb_norm, axis=-1)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-6
    r_max = mask & (cmax == r)
    g_max = mask & (cmax == g) & (~r_max)
    b_max = mask & (~r_max) & (~g_max)

    h[r_max] = 60.0 * (((g[r_max] - b[r_max]) / delta[r_max]) % 6.0)
    h[g_max] = 60.0 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0)
    h[b_max] = 60.0 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0)
    h = np.mod(h, 360.0)

    s = np.zeros_like(cmax)
    nonzero_max = cmax > 1e-6
    s[nonzero_max] = delta[nonzero_max] / cmax[nonzero_max]
    v = cmax
    return h, s, v


def klasifikasi_citra_hsv(
    img_bytes: bytes,
    resolution: list,
    min_sat: float = 0.28,
    min_val: float = 0.18,
    min_rasio_piksel: float = 0.04,
):
    """Klasifikasi citra Vision_sensor berbasis ROI tengah (60%) + voting piksel HSV."""
    res_x, res_y = int(resolution[0]), int(resolution[1])
    img = np.frombuffer(img_bytes, dtype=np.uint8).reshape((res_y, res_x, 3))
    rgb_norm = img.astype(np.float32) / 255.0

    # ROI 60% bagian tengah agar tidak terganggu pinggiran kamera
    y0, y1 = int(res_y * 0.20), int(res_y * 0.80)
    x0, x1 = int(res_x * 0.20), int(res_x * 0.80)
    roi = rgb_norm[y0:y1, x0:x1]

    h, s, v = rgb_to_hsv_np(roi)

    fg_mask = (s >= min_sat) & (v >= min_val)
    rasio_fg = float(np.mean(fg_mask))

    if rasio_fg < min_rasio_piksel:
        return "Kosong", {
            "hue_deg": -1.0,
            "sat_mean": float(np.mean(s)),
            "val_mean": float(np.mean(v)),
            "rasio_fg": rasio_fg,
        }

    h_fg = h[fg_mask]
    s_fg = s[fg_mask]
    v_fg = v[fg_mask]

    mask_merah = (h_fg < 35.0) | (h_fg >= 325.0)
    mask_hijau = (h_fg >= 60.0) & (h_fg < 170.0)
    mask_biru = (h_fg >= 185.0) & (h_fg < 280.0)

    skor = {
        "Merah": int(np.sum(mask_merah)),
        "Hijau": int(np.sum(mask_hijau)),
        "Biru": int(np.sum(mask_biru)),
    }
    label_terbanyak = max(skor, key=skor.get)
    rasio_dominan = skor[label_terbanyak] / max(len(h_fg), 1)
    label = label_terbanyak if rasio_dominan >= 0.45 else "Kosong"

    h_rad = np.deg2rad(h_fg)
    hue_mean = math.degrees(
        math.atan2(float(np.mean(np.sin(h_rad))), float(np.mean(np.cos(h_rad))))
    ) % 360.0

    return label, {
        "hue_deg": hue_mean,
        "sat_mean": float(np.mean(s_fg)),
        "val_mean": float(np.mean(v_fg)),
        "rasio_fg": rasio_fg,
    }


def baca_warna_sensor(sim, vis_handle):
    """Ambil frame terbaru dari Vision_sensor CoppeliaSim dan klasifikasikan warnanya."""
    img_bytes, res = sim.getVisionSensorImg(vis_handle)
    return klasifikasi_citra_hsv(img_bytes, res)