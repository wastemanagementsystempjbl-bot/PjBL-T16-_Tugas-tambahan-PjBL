"""Basis kelas Robot: satu-satunya titik kontak ke simulator (ZMQ Remote API, mode stepping).

Aturan penugasan: hanya kelas Robot yang boleh memanggil simulator (arsitektur teach pendant MP3).
Controller, state machine, dan perencana trajektori hanya memakai metode kelas turunan ini.
"""
from __future__ import annotations

import os
import sys

import numpy as np


class SimRobotBase:
    def __init__(self, scene: str | None = None, host: str = "localhost", port: int | None = None):
        port = port or int(os.environ.get("COPPELIA_PORT", 23000))
        try:
            from coppeliasim_zmqremoteapi_client import RemoteAPIClient
        except ImportError:  # pragma: no cover
            sys.exit("Pasang dulu: pip install coppeliasim-zmqremoteapi-client numpy")
        try:
            self.client = RemoteAPIClient(host, port)
            self.sim = self.client.require("sim")
        except Exception as e:  # pragma: no cover
            sys.exit(f"Tidak bisa terhubung ke CoppeliaSim (buka scene dan tekan Play dulu?): {e}")
        if scene:
            self.load_scene(scene)
        self.client.setStepping(True)
        self._running = False

    def load_scene(self, path: str):
        """Hentikan simulasi bila berjalan lalu muat scene (selalu dari berkas, agar tiap percobaan berawal sama)."""
        s = self.sim
        if s.getSimulationState() != s.simulation_stopped:
            self.stop()
        if not os.path.exists(path):
            sys.exit(f"Scene tidak ditemukan: {path}")
        s.loadScene(os.path.abspath(path))

    # ---------------------------------------------------------- siklus simulasi
    def start(self):
        if self.sim.getSimulationState() == self.sim.simulation_stopped:
            self.sim.startSimulation()
        self._running = True
        self.dt = self.sim.getSimulationTimeStep()
        self.step()

    def stop(self):
        self.sim.stopSimulation()
        while self.sim.getSimulationState() != self.sim.simulation_stopped:
            pass
        self._running = False

    def step(self, n: int = 1):
        for _ in range(n):
            self.client.step()

    def time(self) -> float:
        return self.sim.getSimulationTime()

    def wait(self, seconds: float):
        self.step(max(int(round(seconds / self.dt)), 1))

    # ---------------------------------------------------------- pencarian objek
    def obj(self, path: str) -> int:
        return self.sim.getObject(path)

    def alias(self, h: int) -> str:
        return self.sim.getObjectAlias(h, 1)

    def tree(self, root: int, obj_type: int):
        return list(self.sim.getObjectsInTree(root, obj_type, 0))

    def find(self, root: int, obj_type: int, keywords):
        """Cari objek bertipe obj_type di bawah root yang aliasnya memuat salah satu kata kunci."""
        for h in self.tree(root, obj_type):
            a = self.alias(h).lower()
            if any(k.lower() in a for k in keywords):
                return h
        return None

    # ---------------------------------------------------------- pose
    def pos(self, h: int, ref: int | None = None):
        ref = self.sim.handle_world if ref is None else ref
        return np.array(self.sim.getObjectPosition(h, ref))

    def pose2d(self, h: int):
        """(x, y, theta) terhadap dunia."""
        x, y, _ = self.sim.getObjectPosition(h, self.sim.handle_world)
        yaw = self.sim.getObjectOrientation(h, self.sim.handle_world)[2]
        return np.array([x, y, yaw])

    def bbox(self, h: int):
        """Ukuran bounding box objek (dx, dy, dz) dalam frame objek."""
        s = self.sim
        g = lambda p: s.getObjectFloatParam(h, p)
        return np.array([
            g(s.objfloatparam_objbbox_max_x) - g(s.objfloatparam_objbbox_min_x),
            g(s.objfloatparam_objbbox_max_y) - g(s.objfloatparam_objbbox_min_y),
            g(s.objfloatparam_objbbox_max_z) - g(s.objfloatparam_objbbox_min_z),
        ])

    def joint_interval(self, h: int):
        cyc, (lo, rng) = self.sim.getJointInterval(h)
        return (-np.pi, np.pi) if cyc else (lo, lo + rng)

    # ---------------------------------------------------------- dump struktur scene
    def describe_scene(self):
        s = self.sim
        rows = []
        for h in s.getObjectsInTree(s.handle_scene, s.handle_all, 0):
            rows.append((self.alias(h), s.getObjectType(h), list(s.getObjectPosition(h, s.handle_world))))
        return rows
