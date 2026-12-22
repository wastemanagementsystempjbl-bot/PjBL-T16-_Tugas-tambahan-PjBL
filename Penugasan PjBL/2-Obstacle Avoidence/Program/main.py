"""Soal 2 - jalankan 10 skenario x beberapa algoritma di CoppeliaSim, log CSV per percobaan.

    python -m soal2_obstacle.main --info                 # langkah 1: pose 16 sonar, jari-jari roda, jarak roda
    python -m soal2_obstacle.main --sequence             # langkah 2: go-to-goal ke 4 target berurutan tanpa rintangan
    python -m soal2_obstacle.main --turn-test            # laju putar sebenarnya vs perintah (dipakai model Simulink)
    python -m soal2_obstacle.main --run                  # langkah 7: semua skenario x semua konfigurasi
    python -m soal2_obstacle.main --run --scen 7 --algo apf_bug2 --trace   # satu percobaan + lintasan CSV (utk Simulink)
    python -m soal2_obstacle.main --offline              # validasi algoritma di simulator 2D (tanpa CoppeliaSim)
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.logger import TrialLogger  # noqa: E402
from soal2_obstacle import config as cfg  # noqa: E402
from soal2_obstacle.runner import run_scenario  # noqa: E402
from soal2_obstacle.scenarios import SCENARIOS, SEQUENCE  # noqa: E402


def run_all(robot, log, scen_ids, algos, do_trace=False, tag="coppelia", scenarios=SCENARIOS, configs=None):
    for sc in scenarios:
        if scen_ids and sc["id"] not in scen_ids:
            continue
        for p in configs or cfg.CONFIGS:
            if algos and p.name not in algos:
                continue
            trace = [] if do_trace else None
            r = run_scenario(robot, sc, p, cfg.T_LIMIT, trace)
            r.update(source=tag, eta=p.eta, rho0=p.rho0, d_follow=p.d_follow, k_rho=p.k_rho, k_alpha=p.k_alpha)
            log.log(**r)
            print({k: r[k] for k in ("scenario", "algo", "success", "goals_reached", "collisions", "time_s",
                                      "path_m", "min_clearance_m")})
            if trace:
                path = os.path.join(os.path.dirname(log.path), f"soal2_trace_s{sc['id']}_{p.name}_{tag}.csv")
                np.savetxt(path, np.array([t[:8] for t in trace], dtype=object), delimiter=",", fmt="%s",
                           header="t,x,y,theta,v,w,clearance,mode", comments="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--sequence", action="store_true")
    ap.add_argument("--turn-test", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--scen", type=int, nargs="*")
    ap.add_argument("--algo", nargs="*")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--k1", type=float)                    # uji penguatan lain pada konfigurasi APF + Bug2
    ap.add_argument("--k2", type=float)
    ap.add_argument("--ulang", type=int, default=1)
    a = ap.parse_args()

    if a.offline:
        from soal2_obstacle.offline_sim import OfflineRobot
        log = TrialLogger("soal2_offline")
        run_all(OfflineRobot(), log, a.scen, a.algo, a.trace, tag="offline")
        print("log:", log.path)
    elif a.info or a.run or a.sequence or a.turn_test:
        from soal2_obstacle.robot import P3DXRobot
        r = P3DXRobot(cfg)
        r.start()
        r.setup()
        try:
            if a.info:
                print(f"jari-jari roda R = {r.R:.4f} m | jarak antar-roda L = {r.L:.4f} m")
                for i, (p, ang) in enumerate(r.sonar_pose):
                    print(f"sonar[{i:2d}] posisi (x,y) = {p}  arah = {ang:7.1f} deg")
            if a.sequence:
                log = TrialLogger("soal2_berurutan")
                run_all(r, log, None, None, True, scenarios=[SEQUENCE], configs=[cfg.GO_TO_GOAL, cfg.GO_TO_GOAL_TALA])
                print("log:", log.path)
            if a.turn_test:
                log = TrialLogger("soal2_laju_putar")
                for v in (0.0, 0.25):
                    for w in (0.4, 0.8, 1.0, 1.2, 1.5, 1.8):
                        r.load_scenario(SEQUENCE)
                        m = r.turn_rate_test(v, w)
                        log.log(**{k: round(x, 4) for k, x in m.items()})
                        print({k: round(x, 3) for k, x in m.items()})
                print("log:", log.path)
            if a.run:
                log = TrialLogger("soal2")
                uji = None
                if a.k1 and a.k2:
                    uji = [replace(cfg.CONFIGS[1], name=f"apf_bug2_{a.k1:g}_{a.k2:g}", k_rho=a.k1, k_alpha=a.k2)]
                for _ in range(a.ulang):
                    run_all(r, log, a.scen, a.algo, a.trace, configs=uji)
                print("log:", log.path)
        finally:
            r.stop()
    else:
        ap.print_help()
