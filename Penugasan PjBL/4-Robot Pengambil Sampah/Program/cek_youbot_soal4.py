import math
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

client = RemoteAPIClient()
sim = client.require("sim")

print("=== 1. OBJEK ROOT DI SCENE ===")
for h in sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 1):
    print(f"  {sim.getObjectAlias(h, 2)} (type={sim.getObjectType(h)})")

youbot = sim.getObject("/youBot")
print("\n=== 2. STRUKTUR KUKA YOUBOT (JOINT, GRIPPER, SCRIPT, BASE) ===")
print("Pos:", [round(x, 4) for x in sim.getObjectPosition(youbot, -1)])
print("Ori:", [round(math.degrees(x), 1) for x in sim.getObjectOrientation(youbot, -1)])

for h in sim.getObjectsInTree(youbot, sim.handle_all, 0):
    alias = sim.getObjectAlias(h, 2)
    t = sim.getObjectType(h)
    if t in (sim.sceneobject_joint, sim.sceneobject_script, sim.sceneobject_dummy) or any(
        k in alias.lower() for k in ["wheel", "arm", "grip", "finger", "tip", "target", "box", "ref"]
    ):
        p = sim.getObjectPosition(h, -1)
        print(f"  {alias:<52s} | type={t:2d} | pos=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})")

print("\n=== 3. SKRIP BAWAAN YOUBOT ===")
for h in sim.getObjectsInTree(youbot, sim.sceneobject_script, 0):
    alias = sim.getObjectAlias(h, 2)
    print(f"\n--- {alias} ---")
    try:
        code = sim.getStringProperty(h, "code")
        for line in code.splitlines()[:30]:
            if line.strip():
                print("  |", line)
    except Exception as e:
        print("  (gagal baca:", e, ")")