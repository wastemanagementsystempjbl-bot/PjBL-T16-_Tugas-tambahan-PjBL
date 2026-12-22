import math


def hitung_jarak_rute(start_xy, titik_sampah, urutan, bin_xy):
    """Total jarak Euclidean: start -> sampah[urutan[0]] -> ... -> sampah[urutan[-1]] -> bin."""
    total = 0.0
    pos = start_xy
    for idx in urutan:
        nxt = titik_sampah[idx]
        total += math.hypot(nxt[0] - pos[0], nxt[1] - pos[1])
        pos = nxt
    total += math.hypot(bin_xy[0] - pos[0], bin_xy[1] - pos[1])
    return total


def rute_naive(n):
    """Urutan asal tanpa optimasi [0, 1, ..., n-1]."""
    return list(range(n))


def rute_nearest_neighbor(start_xy, titik_sampah):
    """Strategi rakus (greedy): selalu datangi sampah terdekat dari posisi saat ini."""
    belum = set(range(len(titik_sampah)))
    urutan = []
    pos = start_xy
    while belum:
        terdekat = min(
            belum,
            key=lambda i: math.hypot(titik_sampah[i][0] - pos[0], titik_sampah[i][1] - pos[1]),
        )
        urutan.append(terdekat)
        belum.remove(terdekat)
        pos = titik_sampah[terdekat]
    return urutan


def rute_2opt(start_xy, titik_sampah, bin_xy):
    """Optimasi 2-opt dari rute Nearest-Neighbor untuk meminimalkan jarak total sampai ke tempat sampah."""
    urutan = rute_nearest_neighbor(start_xy, titik_sampah)
    jarak_terbaik = hitung_jarak_rute(start_xy, titik_sampah, urutan, bin_xy)

    membaik = True
    while membaik:
        membaik = False
        n = len(urutan)
        for i in range(n - 1):
            for j in range(i + 1, n):
                kandidat = urutan[:i] + list(reversed(urutan[i : j + 1])) + urutan[j + 1 :]
                jarak_baru = hitung_jarak_rute(start_xy, titik_sampah, kandidat, bin_xy)
                if jarak_baru < jarak_terbaik - 1e-6:
                    urutan = kandidat
                    jarak_terbaik = jarak_baru
                    membaik = True
    return urutan