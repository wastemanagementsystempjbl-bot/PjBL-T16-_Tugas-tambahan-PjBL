import math
import os
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

client = RemoteAPIClient()
sim = client.require("sim")

SHAPE_TYPE = getattr(sim, "sceneobject_shape", 0)
VIS_TYPE = getattr(sim, "sceneobject_visionsensor", getattr(sim, "object_visionsensor_type", 9))


def get_bbox_size(h):
    """Hitung dimensi (dx, dy, dz) lokal sebuah objek secara langsung."""
    dx = sim.getObjectFloatParam(h, sim.objfloatparam_objbbox_max_x) - sim.getObjectFloatParam(h, sim.objfloatparam_objbbox_min_x)
    dy = sim.getObjectFloatParam(h, sim.objfloatparam_objbbox_max_y) - sim.getObjectFloatParam(h, sim.objfloatparam_objbbox_min_y)
    dz = sim.getObjectFloatParam(h, sim.objfloatparam_objbbox_max_z) - sim.getObjectFloatParam(h, sim.objfloatparam_objbbox_min_z)
    return dx, dy, dz


def cari_model_bowl():
    try:
        app_dir = sim.getStringParam(sim.stringparam_application_path)
        models_dir = os.path.join(app_dir, "models")
        for root, _, files in os.walk(models_dir):
            for fn in files:
                if fn.lower() == "bowl.ttm":
                    return os.path.join(root, fn)
    except Exception:
        pass
    return None


# 1. Pastikan posisi konveyor, sensor, dan batas sendi motor1 tetap rapi
conv = sim.getObject("/conveyor")
sim.setObjectPosition(conv, -1, [0.040, -0.160, 0.100])

vis_list = sim.getObjectsInTree(sim.handle_scene, VIS_TYPE, 0)
vis = vis_list[0]
sim.setObjectParent(vis, -1, False)
sim.setObjectAlias(vis, "Vision_sensor")
sim.setObjectPosition(vis, -1, [0.040, 0.240, 0.280])
sim.setObjectOrientation(vis, -1, [math.pi, 0.0, 0.0])
try:
    sim.setObjectFloatParam(vis, sim.visionfloatparam_ortho_size, 0.08)
    sim.setObjectFloatParam(vis, sim.visionfloatparam_near_clipping, 0.01)
    sim.setObjectFloatParam(vis, sim.visionfloatparam_far_clipping, 0.50)
except Exception:
    pass

prox = sim.getObject("/proximitySensor")
sim.setObjectPosition(prox, -1, [0.200, 0.240, 0.115])

m1 = sim.getObject("/Dobot/motor1")
sim.setJointInterval(m1, False, [math.radians(-135.0), math.radians(270.0)])

# 2. Atur 3 balok persegi panjang melintang (5.5 x 3.0 x 3.0 cm) di atas konveyor
balok_cfg = [
    ("Balok_Merah", [0.95, 0.08, 0.08], [0.040, -0.020, 0.117]),
    ("Balok_Hijau", [0.08, 0.90, 0.10], [0.040,  0.090, 0.117]),
    ("Balok_Biru",  [0.10, 0.20, 0.95], [0.040,  0.200, 0.117]),
]
target_x, target_y, target_z = 0.055, 0.030, 0.030

for nama, rgb, pos in balok_cfg:
    h = sim.getObject(f"/{nama}")
    dx, dy, dz = get_bbox_size(h)
    sim.scaleObject(h, target_x / dx, target_y / dy, target_z / dz, 0)
    dx2, dy2, dz2 = get_bbox_size(h)
    sim.setShapeColor(h, None, sim.colorcomponent_ambient_diffuse, rgb)
    sim.setObjectPosition(h, -1, pos)
    sim.setObjectOrientation(h, -1, [0.0, 0.0, 0.0])
    prop = sim.getObjectSpecialProperty(h)
    sim.setObjectSpecialProperty(
        h,
        prop | sim.objectspecialproperty_detectable | sim.objectspecialproperty_renderable,
    )
    print(f"{nama} OK di {pos} | ukuran=({dx2*100:.1f} x {dy2*100:.1f} x {dz2*100:.1f} cm)")

# 3. Buat ulang 3 mangkuk dengan diameter terluar akurat ~15.5 cm & jarak aman
bowl_path = cari_model_bowl()
warna_mangkuk = [0.24, 0.26, 0.52]
wadah_cfg = [
    ("Wadah_Merah", [0.502, 0.342]),  # Kanan-atas (q1 = +112 deg)
    ("Wadah_Hijau", [0.476, 0.109]),  # Kanan-tengah (q1 = +55 deg)
    ("Wadah_Biru",  [0.284, 0.005]),  # Bawah-kiri, berjarak aman dari konveyor (q1 = +2 deg)
]

for nama, (wx, wy) in wadah_cfg:
    try:
        lama = sim.getObject(f"/{nama}")
        sim.removeObjects(sim.getObjectsInTree(lama, sim.handle_all, 0))
    except Exception:
        pass

    h_w = sim.loadModel(bowl_path)
    sim.setObjectAlias(h_w, nama)
    sim.setObjectPosition(h_w, -1, [0.0, 0.0, 0.0])

    # Ukur diameter terluar dari seluruh bagian mangkuk
    tree = sim.getObjectsInTree(h_w, sim.handle_all, 0)
    shapes = sim.getObjectsInTree(h_w, SHAPE_TYPE, 0)
    max_diam = max(max(get_bbox_size(sh)[0], get_bbox_size(sh)[1]) for sh in shapes)
    skala = 0.155 / max_diam
    sim.scaleObjects(tree, skala, False)

    for sh in shapes:
        sim.setShapeColor(sh, None, sim.colorcomponent_ambient_diffuse, warna_mangkuk)
        sim.setObjectInt32Param(sh, sim.shapeintparam_static, 1)
        sim.setObjectInt32Param(sh, sim.shapeintparam_respondable, 1)

    # Tempelkan dasar mangkuk tepat di lantai Z = 0
    sim.setObjectPosition(h_w, -1, [wx, wy, 0.0])
    min_z_world = float("inf")
    for sh in shapes:
        m = sim.getObjectMatrix(sh, -1)
        z_lo = sim.getObjectFloatParam(sh, sim.objfloatparam_objbbox_min_z)
        z_hi = sim.getObjectFloatParam(sh, sim.objfloatparam_objbbox_max_z)
        p_lo = sim.multiplyVector(m, [0.0, 0.0, z_lo])
        p_hi = sim.multiplyVector(m, [0.0, 0.0, z_hi])
        min_z_world = min(min_z_world, p_lo[2], p_hi[2])

    sim.setObjectPosition(h_w, -1, [wx, wy, -min_z_world])
    diam_akhir = max(max(get_bbox_size(sh)[0], get_bbox_size(sh)[1]) for sh in shapes)
    print(f"{nama} OK di ({wx:.3f}, {wy:.3f}) | skala={skala:.2f}x | diameter={diam_akhir*100:.1f} cm")

print("\nSelesai! Cek tampilan CoppeliaSim lalu tekan Ctrl+S untuk menyimpan soal3_sorting.ttt.")