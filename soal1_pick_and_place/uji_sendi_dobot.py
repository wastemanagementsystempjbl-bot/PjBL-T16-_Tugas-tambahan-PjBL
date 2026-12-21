import time
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

client = RemoteAPIClient()
sim = client.require("sim")

# Ambil handle objek dari scene
base = sim.getObject("/Dobot")
motors = [sim.getObject(f"/Dobot/motor{i}") for i in range(1, 5)]
tip = sim.getObject("/Dobot/suctionCup/DummyB")
aux1 = sim.getObject("/Dobot/auxMotor1")
aux2 = sim.getObject("/Dobot/auxMotor2")

def tunggu_stabil(steps=50):
    for _ in range(steps):
        sim.step()

def uji_pose(nama, target_deg):
    for h, deg in zip(motors, target_deg):
        sim.setJointTargetPosition(h, np.radians(deg))
    tunggu_stabil(60)

    q_actual = [np.degrees(sim.getJointPosition(h)) for h in motors]
    p_world = sim.getObjectPosition(tip, -1)
    p_local = sim.getObjectPosition(tip, base)
    print(
        f"{nama:18s} | q_act=[{q_actual[0]:+5.1f}, {q_actual[1]:+5.1f}, "
        f"{q_actual[2]:+5.1f}, {q_actual[3]:+5.1f}] deg "
        f"| local=({p_local[0]:+.4f}, {p_local[1]:+.4f}, {p_local[2]:+.4f}) "
        f"| world=({p_world[0]:+.4f}, {p_world[1]:+.4f}, {p_world[2]:+.4f})"
    )

sim.setStepping(True)
sim.startSimulation()

try:
    tunggu_stabil(20)
    print("=== PENGUKURAN POSISI AWAL (LOKAL TERHADAP /Dobot) ===")
    for label, h in [
        ("motor1", motors[0]),
        ("motor2", motors[1]),
        ("auxMotor1 (siku)", aux1),
        ("auxMotor2 (wrist)", aux2),
        ("DummyB (tip)", tip),
    ]:
        p = sim.getObjectPosition(h, base)
        print(f"  {label:20s}: ({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}) m")

    print("\n=== UJI ARAH GERAK TIAP SENDI ===")
    uji_pose("HOME [0,0,0,0]", [0, 0, 0, 0])
    uji_pose("motor1 = +30 deg", [30, 0, 0, 0])
    uji_pose("motor2 = +30 deg", [0, 30, 0, 0])
    uji_pose("motor3 = +30 deg", [0, 0, 30, 0])
    uji_pose("m2=+30 & m3=+30", [0, 30, 30, 0])
finally:
    sim.setStepping(False)
    sim.stopSimulation()
    while sim.getSimulationState() != sim.simulation_stopped:
        time.sleep(0.05)

print("\nSelesai uji sendi.")