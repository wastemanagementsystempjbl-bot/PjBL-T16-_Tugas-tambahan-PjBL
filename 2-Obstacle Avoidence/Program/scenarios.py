"""10 skenario uji Soal 2. Koordinat dunia [m], area kerja kira-kira x,y in [-1.8, 1.8]; geser sesuai ukuran arena.

box   = (cx, cy, sx, sy, yaw_deg)   dinding / kotak tipis
plant = (cx, cy, radius)            pot tanaman (silinder)
Robot mulai di start=(x, y, theta_deg); goals = daftar target berurutan.
Skenario 'U' menaruh goal tepat di belakang dinding berbentuk U yang membuka ke arah robot (jalan buntu).
"""


def _u(cx, cy, w=1.2, depth=1.0, t=0.06, opening="-x"):
    """Rintangan U yang bukaannya menghadap -x (ke arah robot yang datang dari kiri). Pusat belakang di (cx, cy)."""
    return [
        (cx, cy, t, w, 0.0),                                    # dinding belakang
        (cx - depth / 2, cy + w / 2, depth, t, 0.0),            # lengan atas
        (cx - depth / 2, cy - w / 2, depth, t, 0.0),            # lengan bawah
    ]


# Langkah 2 penugasan: go-to-goal ke beberapa target berurutan TANPA rintangan (bukan bagian dari 10 skenario uji).
SEQUENCE = dict(id=0, name="berurutan_tanpa_rintangan", start=(-1.0, -1.0, 0),
                goals=[(1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0)], boxes=[], plants=[])

SCENARIOS = [
    dict(id=1, name="bebas", start=(-1.5, -1.0, 0), goals=[(1.2, 0.5)], boxes=[], plants=[]),
    dict(id=2, name="dua_pot", start=(-1.5, -1.0, 0), goals=[(1.0, 0.8)], boxes=[],
         plants=[(-0.3, -0.2, 0.15), (0.4, 0.4, 0.15)]),
    dict(id=3, name="pot_di_garis", start=(-1.5, 0.0, 0), goals=[(1.4, 0.0)], boxes=[],
         plants=[(0.0, 0.0, 0.2)]),
    dict(id=4, name="tiga_target", start=(-1.5, -1.2, 0), goals=[(0.0, -1.0), (1.2, 0.2), (-0.5, 1.2)],
         boxes=[], plants=[(0.5, -0.9, 0.15), (0.6, 0.6, 0.15)]),
    dict(id=5, name="dinding_pendek", start=(-1.5, 0.0, 0), goals=[(1.4, 0.0)],
         boxes=[(0.0, 0.0, 0.06, 1.2, 0.0)], plants=[]),
    dict(id=6, name="koridor_sempit", start=(-1.6, 0.0, 0), goals=[(1.6, 0.0)],
         boxes=[(0.0, 0.55, 1.6, 0.06, 0.0), (0.0, -0.55, 1.6, 0.06, 0.0)], plants=[]),
    dict(id=7, name="U_buntu", start=(-1.5, 0.0, 0), goals=[(1.4, 0.0)], boxes=_u(0.2, 0.0), plants=[]),
    dict(id=8, name="U_dalam", start=(-1.6, 0.1, 0), goals=[(1.5, 0.0)], boxes=_u(0.3, 0.0, w=1.5, depth=1.4), plants=[]),
    dict(id=9, name="U_plus_pot", start=(-1.6, -0.3, 0), goals=[(1.5, 0.3)],
         boxes=_u(0.3, 0.0, w=1.4, depth=1.1), plants=[(-0.9, 0.4, 0.15), (-0.6, -0.9, 0.15)]),
    dict(id=10, name="U_dua_target", start=(-1.6, -1.2, 0), goals=[(1.4, 0.1), (-1.0, 1.2)],
         boxes=_u(0.2, 0.0, w=1.3, depth=1.1), plants=[(0.3, 1.0, 0.15)]),
]
