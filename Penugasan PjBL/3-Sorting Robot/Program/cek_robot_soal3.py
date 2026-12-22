import os
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BASE_DIR)

def cetak_file(judul, path):
    print(f"\n================ {judul} ================")
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        print(f.read())

cetak_file("kinematika_dobot.py", os.path.join(BASE_DIR, "kinematika_dobot.py"))
cetak_file("trajektori_dobot.py", os.path.join(BASE_DIR, "trajektori_dobot.py"))

# Cari robot_dobot.py dari Soal 1 untuk ambil parameter kalibrasi & perintah suction yang sudah terbukti jalan
for root, dirs, files in os.walk(REPO_DIR):
    dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
    if "robot_dobot.py" in files:
        cetak_file("robot_dobot.py (Soal 1)", os.path.join(root, "robot_dobot.py"))
        break

client = RemoteAPIClient()
sim = client.require("sim")
sc_script = sim.getObject("/Dobot/motor1/link/motor2/link/auxMotor1/link/auxMotor2/link/motor4/suctionCup/suctionCup_play/suctionCup_link2/Script")
print("\n================ SUCTION SCRIPT ================")
print(sim.getStringProperty(sc_script, "code"))