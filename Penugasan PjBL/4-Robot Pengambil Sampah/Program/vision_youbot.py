import numpy as np


def rgb_ke_hsv(img_rgb):
    """Konversi citra RGB uint8 (H, W, 3) ke HSV: H dalam [0, 360), S & V dalam [0, 1]."""
    rgb = img_rgb.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask_d = delta > 1e-6
    mr = mask_d & (cmax == r)
    mg = mask_d & (cmax == g)
    mb = mask_d & (cmax == b)
    h[mr] = (60.0 * ((g[mr] - b[mr]) / delta[mr])) % 360.0
    h[mg] = (60.0 * ((b[mg] - r[mg]) / delta[mg]) + 120.0) % 360.0
    h[mb] = (60.0 * ((r[mb] - g[mb]) / delta[mb]) + 240.0) % 360.0

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return h, s, v


def _ekstrak_blob(mask, min_piksel=10):
    """Memisahkan kelompok piksel terhubung (4-connectivity) tanpa OpenCV/SciPy."""
    tinggi, lebar = mask.shape
    dikunjungi = np.zeros_like(mask, dtype=bool)
    ys, xs = np.where(mask)
    blobs = []

    for y0, x0 in zip(ys, xs):
        if dikunjungi[y0, x0]:
            continue
        antrean = [(int(y0), int(x0))]
        dikunjungi[y0, x0] = True
        kumpul_x, kumpul_y = [], []

        while antrean:
            cy, cx = antrean.pop()
            kumpul_x.append(cx)
            kumpul_y.append(cy)
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < tinggi and 0 <= nx < lebar and mask[ny, nx] and not dikunjungi[ny, nx]:
                    dikunjungi[ny, nx] = True
                    antrean.append((ny, nx))

        if len(kumpul_x) >= min_piksel:
            blobs.append({
                "area": len(kumpul_x),
                "cx": float(np.mean(kumpul_x)),
                "cy": float(np.mean(kumpul_y)),
            })
    return blobs


def deteksi_objek_warna(img_rgb, target="sampah", min_piksel=10):
    """Segmentasi warna HSV dan pemilihan blob target terdekat di tengah-bawah citra."""
    h, s, v = rgb_ke_hsv(img_rgb)
    tinggi, lebar = h.shape

    if target == "sampah":
        mask = (h >= 85.0) & (h <= 165.0) & (s >= 0.35) & (v >= 0.25)
    elif target == "tempat_sampah":
        mask = ((h <= 20.0) | (h >= 340.0)) & (s >= 0.35) & (v >= 0.20)
    else:
        raise ValueError(f"Target warna tidak dikenal: {target}")

    blobs = _ekstrak_blob(mask, min_piksel=min_piksel)
    if not blobs:
        return {
            "terdeteksi": False,
            "cx": 0.0,
            "cy": 0.0,
            "err_x": 0.0,
            "err_y": 0.0,
            "area": 0,
            "mask": mask,
        }

    # Pilih blob yang paling dekat (cy besar / di bagian bawah citra) dan paling dekat sumbu tengah
    def skor_blob(b):
        ex = abs((b["cx"] - lebar / 2.0) / (lebar / 2.0))
        ey_norm = b["cy"] / tinggi  # lebih besar = lebih dekat robot
        return ey_norm - 0.65 * ex + 0.0005 * b["area"]

    terbaik = max(blobs, key=skor_blob)
    cx, cy = terbaik["cx"], terbaik["cy"]
    err_x = (cx - (lebar / 2.0)) / (lebar / 2.0)
    err_y = (cy - (tinggi / 2.0)) / (tinggi / 2.0)

    return {
        "terdeteksi": True,
        "cx": cx,
        "cy": cy,
        "err_x": float(err_x),
        "err_y": float(err_y),
        "area": int(terbaik["area"]),
        "mask": mask,
    }