import math
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

client = RemoteAPIClient()
sim = client.require("sim")

if sim.getSimulationState() != sim.simulation_stopped:
    sim.stopSimulation()

youbot = sim.getObject("/youBot")

# 1. Posisikan KUKA youBot ke tengah arena (0, 0) menghadap +Y
sim.setObjectPosition(youbot, -1, [0.0, 0.0, 0.0957])
sim.setObjectOrientation(youbot, -1, [math.radians(-90.0), 0.0, math.radians(-90.0)])

# 2. Matikan skrip demo bawaan /youBot/Script agar tidak bentrok dengan Python
try:
    demo_script = sim.getObject("/youBot/Script")
    sim.setStringProperty(
        demo_script,
        "code",
        "sim=require'sim'\nfunction sysCall_init()\nend\n",
    )
    print("[OK] /youBot/Script demo dinonaktifkan (4 skrip roda mecanum tetap aktif).")
except Exception as e:
    print("[INFO] /youBot/Script:", e)

# 3. Hubungkan skrip gripper ke kontrol Python (customData 'gripper')
for h in sim.getObjectsInTree(youbot, sim.sceneobject_script, 0):
    alias = sim.getObjectAlias(h, 2)
    if "Rectangle7/Script" in alias:
        gripper_code = """sim=require'sim'
function sysCall_init()
    j1=sim.getObject('../youBotGripperJoint1')
    j2=sim.getObject('../youBotGripperJoint2')
    modelBase=sim.getObject('/youBot')
    sim.writeCustomStringData(modelBase, 'gripper', 'open')
end
function sysCall_actuation()
    local cmd = sim.readCustomStringData(modelBase, 'gripper')
    if cmd == 'close' then
        sim.setJointTargetVelocity(j2, 0.04)
    else
        sim.setJointTargetVelocity(j2, -0.04)
    end
    sim.setJointTargetPosition(j1, sim.getJointPosition(j2)*-0.5)
end
"""
        sim.setStringProperty(h, "code", gripper_code)
        print("[OK] Skrip gripper berhasil dihubungkan ke kontrol Python.")

# Hapus objek lama (beserta child-nya) jika skrip dijalankan ulang
for nama in [
    "/youBot/Vision_sensor",
    "/youBot/Kompartemen",
    "/Tempat_Sampah",
    "/Sampah_1",
    "/Sampah_2",
    "/Sampah_3",
    "/Sampah_4",
    "/Sampah_5",
]:
    try:
        h_old = sim.getObject(nama)
        semua_node = sim.getObjectsInTree(h_old, sim.handle_all, 0)
        sim.removeObjects(semua_node)
    except Exception:
        pass

# 4. Pasang Vision Sensor di tepi depan youBot (pandangan bebas ke lantai)
vis_options = 0
int_params = [128, 128, 0, 0]
float_params = [0.02, 3.5, math.radians(60.0), 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
vis = sim.createVisionSensor(vis_options, int_params, float_params)
sim.setObjectAlias(vis, "Vision_sensor")
sim.setObjectPosition(vis, -1, [0.0, 0.30, 0.26])
sim.setObjectOrientation(vis, -1, [math.radians(-132.0), 0.0, math.radians(180.0)])
sim.setObjectParent(vis, youbot, True)
print("[OK] /youBot/Vision_sensor terpasang di depan robot.")

# 5. Pasang Kompartemen (tray datar) di punggung youBot
tray = sim.createPrimitiveShape(sim.primitiveshape_cuboid, [0.24, 0.20, 0.015], 0)
sim.setObjectAlias(tray, "Kompartemen")
sim.setShapeColor(tray, None, sim.colorcomponent_ambient_diffuse, [0.95, 0.95, 0.95])
sim.setObjectPosition(tray, -1, [0.0, -0.15, 0.165])
sim.setObjectOrientation(tray, -1, [0.0, 0.0, 0.0])
sim.setObjectInt32Param(tray, sim.shapeintparam_static, 1)
sim.setObjectInt32Param(tray, sim.shapeintparam_respondable, 1)
sim.setObjectParent(tray, youbot, True)
print("[OK] /youBot/Kompartemen terpasang di punggung robot.")

# 6. Buat Tempat Sampah berongga (alas + 12 dinding silinder terbuka di atas, warna abu-abu)
bx, by = -1.10, 1.10
warna_tong = [0.65, 0.67, 0.70]
alas_h = 0.015
dinding_h = 0.165
r_dinding = 0.132

bin_h = sim.createPrimitiveShape(sim.primitiveshape_cylinder, [0.276, 0.276, alas_h], 0)
sim.setObjectAlias(bin_h, "Tempat_Sampah")
sim.setShapeColor(bin_h, None, sim.colorcomponent_ambient_diffuse, warna_tong)
sim.setObjectPosition(bin_h, -1, [bx, by, alas_h / 2.0])
sim.setObjectInt32Param(bin_h, sim.shapeintparam_static, 1)
sim.setObjectInt32Param(bin_h, sim.shapeintparam_respondable, 1)
prop_bin = sim.getObjectSpecialProperty(bin_h)
sim.setObjectSpecialProperty(bin_h, prop_bin | sim.objectspecialproperty_renderable | sim.objectspecialproperty_detectable)

for k in range(12):
    theta = 2.0 * math.pi * k / 12.0
    w_h = sim.createPrimitiveShape(sim.primitiveshape_cuboid, [0.012, 0.072, dinding_h], 0)
    sim.setObjectAlias(w_h, f"Dinding_Tong_{k+1}")
    sim.setShapeColor(w_h, None, sim.colorcomponent_ambient_diffuse, warna_tong)
    sim.setObjectPosition(w_h, -1, [bx + r_dinding * math.cos(theta), by + r_dinding * math.sin(theta), alas_h + dinding_h / 2.0])
    sim.setObjectOrientation(w_h, -1, [0.0, 0.0, theta])
    sim.setObjectInt32Param(w_h, sim.shapeintparam_static, 1)
    sim.setObjectInt32Param(w_h, sim.shapeintparam_respondable, 1)
    sim.setObjectParent(w_h, bin_h, True)

print("[OK] /Tempat_Sampah berongga (terbuka di atas) dibuat di (-1.10, 1.10).")

# 7. Buat 5 Kubus Sampah (hijau terang agar kontras dengan lantai abu-abu)
posisi_sampah = [
    (0.00,  0.95),
    (0.85,  0.75),
    (0.95, -0.55),
    (-0.75, -0.65),
    (-0.85,  0.25),
]
for i, (sx, sy) in enumerate(posisi_sampah, start=1):
    s_h = sim.createPrimitiveShape(sim.primitiveshape_cuboid, [0.042, 0.042, 0.042], 0)
    sim.setObjectAlias(s_h, f"Sampah_{i}")
    sim.setShapeColor(s_h, None, sim.colorcomponent_ambient_diffuse, [0.10, 0.85, 0.25])
    sim.setObjectPosition(s_h, -1, [sx, sy, 0.021])
    sim.setObjectInt32Param(s_h, sim.shapeintparam_static, 0)
    sim.setObjectInt32Param(s_h, sim.shapeintparam_respondable, 1)
    sim.setShapeMass(s_h, 0.05)
    prop_s = sim.getObjectSpecialProperty(s_h)
    sim.setObjectSpecialProperty(s_h, prop_s | sim.objectspecialproperty_renderable | sim.objectspecialproperty_detectable)

print("[OK] 5 objek sampah (/Sampah_1 s/d /Sampah_5) berhasil ditempatkan.")
print("\nSELESAI! Sekarang klik jendela CoppeliaSim lalu tekan Ctrl + S untuk menyimpan soal4_youbot.ttt.")