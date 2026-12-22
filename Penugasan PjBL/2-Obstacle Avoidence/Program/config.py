"""Konfigurasi Soal 2 (Pioneer P3DX). Cocokkan nama objek dengan hasil tools/dump_scene.py."""
import os

from .navigation import NavParams

SCENE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scenes", "soal2_obstacle.ttt")

ROBOT = "/PioneerP3DX"
LEFT_MOTOR = "/PioneerP3DX/leftMotor"
RIGHT_MOTOR = "/PioneerP3DX/rightMotor"
SONAR_FMT = "/PioneerP3DX/visible/ultrasonicSensor[{}]"
N_SONAR = 16
SONAR_MAX = 1.0           # m, jangkauan sonar pada scene (dipakai untuk memfilter pembacaan)
PHI_MAX = 5.0             # rad/s, batas kecepatan roda untuk kendali
WHEEL_RADIUS = None       # None = ukur dari bounding box roda di scene; isi hanya bila pengukuran gagal
PLANT_KEYWORDS = ["plant", "pot", "tree"]        # alias objek pot/tanaman yang boleh dipindah per skenario
WALL_KEYWORDS = ["wall", "arena", "border"]      # alias dinding arena (ikut dihitung untuk tabrakan)
OBSTACLE_HEIGHT = 0.5     # m, tinggi dinding/kotak yang dibuat per skenario
COLLISION_MARGIN = 0.01   # m: jarak badan-rintangan <= margin dihitung tabrakan
GO_TO_GOAL = NavParams(name="go_to_goal", use_bug2=False, eta=0.0)   # langkah 2: tanpa gaya tolak
TALA = dict(k_rho=2.4, k_alpha=2.5)                                   # K1, K2 terpilih dari matlab/soal2_penalaan.m
GO_TO_GOAL_TALA = NavParams(name="go_to_goal_tala", use_bug2=False, eta=0.0, **TALA)
T_LIMIT = 120.0           # s, batas waktu per skenario

CONFIGS = [
    NavParams(name="apf", use_bug2=False),
    NavParams(name="apf_bug2", use_bug2=True),
    NavParams(name="apf_bug2_lebar", use_bug2=True, eta=0.15, rho0=1.0, d_follow=0.55),   # set parameter kedua
    NavParams(name="apf_bug2_tala", use_bug2=True, **TALA),                             # penguatan hasil penalaan
]
