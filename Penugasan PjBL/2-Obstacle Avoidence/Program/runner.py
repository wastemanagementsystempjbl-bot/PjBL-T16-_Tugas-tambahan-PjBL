"""Menjalankan satu skenario dengan satu konfigurasi algoritma, memakai antarmuka robot (simulator ATAU offline)."""
from __future__ import annotations

import numpy as np

from .navigation import Navigator, NavParams


def run_scenario(robot, spec: dict, params: NavParams, t_limit: float = 120.0, trace: list | None = None) -> dict:
    robot.load_scenario(spec)
    nav = Navigator(params)
    goals = [np.array(g, float) for g in spec["goals"]]
    pose = robot.pose()
    t0 = robot.time()
    path_len, min_clear, collisions, reached, reason = 0.0, np.inf, 0, 0, ""
    in_collision = False
    nav.set_goal(goals[0], pose[:2], 0.0)
    gi = 0
    last = pose[:2].copy()
    while True:
        t = robot.time() - t0
        pose = robot.pose()
        pts = robot.sonar_points()
        v, w, info = nav.step(pose, pts, t)
        robot.drive(v, w)
        robot.step()
        c = robot.clearance()
        min_clear = min(min_clear, c)
        if c <= 0.0 and not in_collision:
            collisions += 1
        in_collision = c <= 0.0
        path_len += float(np.linalg.norm(pose[:2] - last))
        last = pose[:2].copy()
        if trace is not None:
            trace.append((t, *pose, v, w, c, info["mode"]))
        if nav.reached(robot.pose()):
            reached += 1
            gi += 1
            if gi == len(goals):
                break
            nav.set_goal(goals[gi], robot.pose()[:2], robot.time() - t0)
        if t > t_limit:
            reason = "timeout"
            break
    robot.drive(0, 0)
    return dict(
        scenario=spec["id"], name=spec["name"], algo=params.name, goals=len(goals), goals_reached=reached,
        success=int(reached == len(goals) and collisions == 0), collisions=collisions,
        time_s=round(robot.time() - t0, 2), path_m=round(path_len, 3),
        min_clearance_m=round(float(min_clear), 3), wall_entries=nav.stats["wall_entries"], reason=reason,
    )
