"""Kelas Robot untuk Dobot Magician + suction cup (dipakai Soal 1 dan Soal 3).

Semua panggilan simulator untuk lengan ada di sini. Konfigurasi path objek diisi di config.py tiap soal
(gunakan tools/dump_scene.py untuk melihat nama sebenarnya). Dimensi tidak diketik: batas sendi dibaca
dari scene, panjang link/offset diidentifikasi dari pengukuran posisi ujung (calibrate()).
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import dobot_kin as K
from .robot_base import SimRobotBase


class DobotRobot(SimRobotBase):
    def __init__(self, cfg):
        super().__init__(cfg.SCENE)
        self.cfg = cfg
        self.geom: K.Geometry | None = None
        self.jmap = K.JointMap()
        self.blocks: list[int] = []
        self.held: int | None = None
        self.trace: list[tuple] = []
        self.min_tip_z = np.inf

    # ------------------------------------------------------------ setup
    def setup(self):
        c, s = self.cfg, self.sim
        model = self.obj(c.BASE)
        self.base = self.obj(c.FRAME)            # frame pengukuran: sejajar dunia, di sumbu yaw
        if c.JOINT_PATHS:
            self.joints = [self.obj(p) for p in c.JOINT_PATHS]
        else:
            allj = self.tree(model, s.object_joint_type)
            self.joints = [allj[i] for i in c.JOINT_INDEX]
        self.tip = self.obj(c.TIP) if c.TIP else self.find(model, s.object_dummy_type, ["tip"])
        if self.tip is None:
            raise RuntimeError("TIP tidak ditemukan; isi config.TIP (lihat tools/dump_scene.py)")
        lims = [self.joint_interval(j) for j in self.joints]
        self.lo = np.array([l[0] for l in lims])
        self.hi = np.array([l[1] for l in lims])
        self.q_home = self.get_q() if c.Q_HOME is None else np.array(c.Q_HOME, float)
        # batas gerak dibaca dari scene; config hanya boleh memperketat
        self.vmax = np.array([min(c.V_MAX, s.getObjectFloatParam(j, s.jointfloatparam_maxvel)) for j in self.joints])
        self.amax = np.array([min(c.A_MAX, s.getObjectFloatParam(j, s.jointfloatparam_maxaccel)) for j in self.joints])
        if os.path.exists(c.GEOMETRY_FILE):
            self.load_geometry(c.GEOMETRY_FILE)

    # ------------------------------------------------------------ sendi
    def get_q(self) -> np.ndarray:
        return np.array([self.sim.getJointPosition(j) for j in self.joints])

    def command_q(self, q):
        for j, v in zip(self.joints, q):
            if self.cfg.KINEMATIC:
                self.sim.setJointPosition(j, float(v))
            else:
                self.sim.setJointTargetPosition(j, float(v))

    def tip_position(self) -> np.ndarray:
        """Posisi ujung suction pada frame basis (referensi pengukuran FK)."""
        p = self.pos(self.tip, self.base)
        self.min_tip_z = min(self.min_tip_z, self.pos(self.tip)[2])
        return p

    def execute(self, t, Q, record: bool = True):
        """Putar trajektori sendi (Q: N x 4, pada langkah dt simulator). Mengembalikan galat pelacakan maksimum."""
        err = 0.0
        for k in range(len(Q)):
            self.command_q(Q[k])
            self.step()
            qa = self.get_q()
            err = max(err, float(np.max(np.abs(qa - Q[k]))))
            if record:
                self.trace.append((self.time(), *Q[k], *qa))
            self.tip_position()  # memperbarui min_tip_z
        return err

    def hold(self, q_target, tol=1e-3, max_s=0.6):
        """Tahan target akhir sampai sendi dinamis menyusul (kompensasi keterlambatan servo sebelum menghisap)."""
        for _ in range(int(max_s / self.dt)):
            if np.max(np.abs(self.get_q() - q_target)) < tol:
                break
            self.command_q(q_target)
            self.step()

    def settle(self, q_target, tol=1e-3, max_s=4.0):
        self.command_q(q_target)
        for _ in range(int(max_s / self.dt)):
            self.step()
            if np.max(np.abs(self.get_q() - q_target)) < tol:
                return True
        return False

    def save_trace(self, path):
        hdr = "t," + ",".join(f"qcmd{i+1}" for i in range(4)) + "," + ",".join(f"qact{i+1}" for i in range(4))
        np.savetxt(path, np.array(self.trace), delimiter=",", header=hdr, comments="")

    # ------------------------------------------------------------ kinematika (memakai model hasil identifikasi)
    def load_geometry(self, path):
        d = json.load(open(path))
        self.geom = K.Geometry(**d["geometry"])
        self.jmap = K.JointMap.from_dict(d["jmap"])

    def fk(self, q_sim=None) -> np.ndarray:
        q = self.get_q() if q_sim is None else q_sim
        return K.fk(self.jmap.to_model(q), self.geom)

    def ik(self, p, q_ref):
        return K.ik_select(np.asarray(p, float), self.geom, self.jmap, self.lo, self.hi, q_ref)

    def fk_error(self) -> float:
        """|FK(q terbaca) - posisi ujung simulator| [m]."""
        return float(np.linalg.norm(self.fk() - self.tip_position()))

    def calibrate(self, n: int = 60, seed: int = 0):
        """Ukur n pose acak aman lalu identifikasi geometri + pemetaan sendi (tanpa dimensi manual)."""
        rng = np.random.default_rng(seed)
        mid, half = (self.lo + self.hi) / 2, (self.hi - self.lo) / 2 * 0.7
        Q, P = [], []
        for _ in range(n):
            q = mid + rng.uniform(-1, 1, 4) * half
            q[3] = self.q_home[3]
            if self.settle(q) and self.pos(self.tip)[2] > 0.01:   # buang pose yang menyentuh lantai
                Q.append(self.get_q())
                P.append(self.tip_position())
        self.geom, self.jmap, rms = K.fit_geometry(np.array(Q), np.array(P))
        with open(self.cfg.GEOMETRY_FILE, "w") as f:
            json.dump({"geometry": self.geom.to_dict(), "jmap": self.jmap.to_dict(), "rms_m": rms}, f, indent=2)
        self.settle(self.q_home)
        return rms

    def safe_random_q(self, rng, z_min: float = 0.11):
        """Pose acak yang ujungnya (menurut model) cukup tinggi agar tidak menabrak balok/konveyor/wadah."""
        mid, half = (self.lo + self.hi) / 2, (self.hi - self.lo) / 2 * 0.7
        while True:
            q = mid + rng.uniform(-1, 1, 4) * half
            q[3] = self.q_home[3]
            if self.fk(q)[2] > z_min:
                return q

    def teach_pendant_check(self, dq: float = 0.15):
        """Langkah 1 soal: gerakkan tiap sendi +dq dan laporkan arah gerak ujung (uji arah sendi)."""
        out = []
        self.settle(self.q_home)
        p0 = self.tip_position()
        for i in range(4):
            q = self.q_home.copy()
            q[i] += dq
            self.settle(q)
            out.append((i + 1, (self.tip_position() - p0).round(4).tolist()))
            self.settle(self.q_home)
        return out

    # ------------------------------------------------------------ suction (ujung = tip)
    def suction_on(self, max_dist: float | None = None):
        """Aktifkan suction. Mengembalikan handle balok yang terhisap, atau None bila tidak ada dalam jangkauan."""
        c, s = self.cfg, self.sim
        max_dist = c.ATTACH_DIST if max_dist is None else max_dist
        if c.SUCTION_SIGNAL:
            s.setInt32Signal(c.SUCTION_SIGNAL, 1)
        tp = self.pos(self.tip)
        cand = [(np.linalg.norm(self.pos(b) + [0, 0, self.block_height(b) / 2] - tp), b)  # jarak ke sisi atas
                for b in self.blocks]
        if not cand:
            return None
        d, b = min(cand)
        if d > max_dist:
            return None
        s.setObjectInt32Param(b, s.shapeintparam_static, 1)
        s.setObjectInt32Param(b, s.shapeintparam_respondable, 0)
        s.setObjectParent(b, self.tip, True)
        self.held = b
        return b

    def suction_off(self):
        c, s = self.cfg, self.sim
        if c.SUCTION_SIGNAL:
            s.setInt32Signal(c.SUCTION_SIGNAL, 0)
        if self.held is not None:
            b = self.held
            s.setObjectParent(b, -1, True)
            s.setObjectInt32Param(b, s.shapeintparam_static, 0)
            s.setObjectInt32Param(b, s.shapeintparam_respondable, 1)
            s.resetDynamicObject(b)
            self.held = None
            return b
        return None

    # ------------------------------------------------------------ blok
    def block_pos_base(self, b: int) -> np.ndarray:
        return self.pos(b, self.base)

    def block_height(self, b: int) -> float:
        return float(self.bbox(b)[2])

    def snapshot_blocks(self):
        s = self.sim
        self._block_poses = {b: s.getObjectPose(b, s.handle_world) for b in self.blocks}

    def reset_blocks(self):
        s = self.sim
        for b, pose in self._block_poses.items():
            s.setObjectParent(b, -1, True)
            s.setObjectInt32Param(b, s.shapeintparam_static, 0)
            s.setObjectInt32Param(b, s.shapeintparam_respondable, 1)
            s.setObjectPose(b, pose, s.handle_world)
            s.resetDynamicObject(b)
        self.held = None
        self.step(3)

    # ------------------------------------------------------------ konveyor
    def set_conveyor(self, speed: float):
        """Atur kecepatan sabuk [m/s]. Mendukung custom data '__ctrl__' (model konveyor CoppeliaSim) atau signal."""
        c, s = self.cfg, self.sim
        if getattr(c, "CONVEYOR_SIGNAL", None):
            s.setFloatSignal(c.CONVEYOR_SIGNAL, float(speed))
            return
        h = self.obj(c.CONVEYOR)
        s.writeCustomTableData(h, "__ctrl__", {"vel": float(speed)})

    def proximity_detect(self, h: int) -> bool:
        res = self.sim.readProximitySensor(h)
        return bool(res[0])
