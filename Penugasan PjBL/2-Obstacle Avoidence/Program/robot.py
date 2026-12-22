"""Robot Soal 2: Pioneer P3DX + 16 sonar. Satu-satunya kelas yang memanggil simulator.

Antarmuka sama dengan OfflineRobot (offline_sim.py) sehingga runner.run_scenario berjalan di keduanya.
Dimensi dibaca dari scene: jari-jari roda dari bounding box, jarak antar-roda dari posisi motor,
pose dan arah 16 sonar dari matriks transformasi sensor -> robot (MP1).
"""
from __future__ import annotations

import numpy as np

from common.robot_base import SimRobotBase
from .navigation import sonar_points_robot, unicycle_to_wheels


class P3DXRobot(SimRobotBase):
    def __init__(self, cfg):
        super().__init__(cfg.SCENE)
        self.cfg = cfg
        self.created: list[int] = []
        self.obstacles: list[int] = []

    def setup(self):
        c, s = self.cfg, self.sim
        self.robot = self.obj(c.ROBOT)
        self.left, self.right = self.obj(c.LEFT_MOTOR), self.obj(c.RIGHT_MOTOR)
        self.sonars = [self.obj(c.SONAR_FMT.format(i)) for i in range(c.N_SONAR)]
        # transformasi sensor -> robot (3x4), dibaca sekali
        self.T = [np.array(s.getObjectMatrix(h, self.robot)).reshape(3, 4) for h in self.sonars]
        self.sonar_pose = [(t[:2, 3].round(3).tolist(), float(np.degrees(np.arctan2(t[1, 2], t[0, 2])).round(1)))
                           for t in self.T]   # (posisi xy, arah) untuk laporan langkah 1
        # geometri roda
        self.L = float(np.linalg.norm(self.pos(self.left)[:2] - self.pos(self.right)[:2]))
        self.R = c.WHEEL_RADIUS or self._wheel_radius()
        # robot pose awal, plant & dinding
        self.z0 = float(self.pos(self.robot)[2])
        every = s.getObjectsInTree(s.handle_scene, s.object_shape_type, 0)
        al = lambda h: self.alias(h).lower()
        self.plants = [h for h in every if any(k in al(h) for k in c.PLANT_KEYWORDS)]
        self.walls = [h for h in every if any(k in al(h) for k in c.WALL_KEYWORDS)]
        self.robot_coll = s.createCollection(0)
        s.addItemToCollection(self.robot_coll, s.handle_tree, self.robot, 0)
        self._plant_z = {h: float(self.pos(h)[2]) for h in self.plants}

    def _wheel_radius(self) -> float:
        child = self.sim.getObjectChild(self.left, 0)
        if child == -1:
            raise RuntimeError("Roda tidak ditemukan di bawah motor kiri; isi config.WHEEL_RADIUS")
        d = np.sort(self.bbox(child))[::-1]        # dua dimensi terbesar = diameter roda silinder
        return float(d[:2].mean() / 2)

    # ------------------------------------------------------------ sensor & aktuator
    def pose(self):
        return self.pose2d(self.robot)

    def sonar_points(self) -> np.ndarray:
        pts = []
        for h, T in zip(self.sonars, self.T):
            res, dist, pt, *_ = self.sim.readProximitySensor(h)
            if res > 0 and dist <= self.cfg.SONAR_MAX:
                pts.append(sonar_points_robot(T, pt)[:2])
        return np.array(pts).reshape(-1, 2)

    def sonar_readings(self):
        """Bacaan mentah tiap sonar dan hasil transformasinya (MP1): [(indeks, jarak, titik di frame robot)]."""
        out = []
        for i, (h, T) in enumerate(zip(self.sonars, self.T)):
            res, dist, pt, *_ = self.sim.readProximitySensor(h)
            if res > 0 and dist <= self.cfg.SONAR_MAX:
                out.append((i, float(dist), sonar_points_robot(T, pt)[:2].tolist()))
        return out

    def turn_rate_test(self, v: float, w: float, seconds: float = 3.0):
        """Beri perintah (v, w) tetap lalu ukur laju sebenarnya dari pose dan dari putaran roda.

        Mengembalikan dict: w dari pose, v dari pose, serta w yang seharusnya terjadi bila roda tidak selip.
        """
        s = self.sim
        self.drive(v, w)
        self.step(20)                                    # lewati 1 s pertama (percepatan)
        n = int(seconds / self.dt)
        ang = lambda: np.array([s.getJointPosition(self.left), s.getJointPosition(self.right)])
        p0, a0, turn, dphi, path = self.pose(), ang(), 0.0, np.zeros(2), 0.0
        wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
        for _ in range(n):
            self.step()
            p1, a1 = self.pose(), ang()
            turn += wrap(p1[2] - p0[2])
            dphi += wrap(a1 - a0)
            path += float(np.hypot(*(p1[:2] - p0[:2])))
            p0, a0 = p1, a1
        T = n * self.dt
        self.drive(0.0, 0.0)
        self.step(20)
        return dict(v_cmd=v, w_cmd=w, w_pose=turn / T, v_pose=path / T,
                    w_wheel=self.R * (dphi[1] - dphi[0]) / self.L / T, v_wheel=self.R * dphi.sum() / 2 / T)

    def drive(self, v, w):
        pl, pr = unicycle_to_wheels(v, w, self.R, self.L, self.cfg.PHI_MAX)
        self.sim.setJointTargetVelocity(self.left, float(pl))
        self.sim.setJointTargetVelocity(self.right, float(pr))

    def clearance(self) -> float:
        """Jarak badan robot ke rintangan terdekat dikurangi margin; <= 0 berarti tabrakan."""
        best = np.inf
        for h in self.obstacles:
            res, data, _ = self.sim.checkDistance(self.robot_coll, h, 1.5)
            if res > 0:
                best = min(best, data[6])
        return float(best - self.cfg.COLLISION_MARGIN)

    # ------------------------------------------------------------ skenario
    def load_scenario(self, spec):
        s, c = self.sim, self.cfg
        for h in self.created:
            s.removeObjects([h])
        self.created = []
        self.drive(0, 0)
        # pot: pindahkan sesuai skenario, sisanya disingkirkan jauh dari arena
        for i, h in enumerate(self.plants):
            if i < len(spec["plants"]):
                x, y, _ = spec["plants"][i]
                s.setObjectPosition(h, [x, y, self._plant_z[h]], s.handle_world)
            else:
                s.setObjectPosition(h, [50.0 + i, 50.0, self._plant_z[h]], s.handle_world)
        # dinding / kotak
        for cx, cy, sx, sy, yaw in spec["boxes"]:
            h = s.createPrimitiveShape(s.primitiveshape_cuboid, [sx, sy, c.OBSTACLE_HEIGHT], 0)
            s.setObjectPosition(h, [cx, cy, c.OBSTACLE_HEIGHT / 2], s.handle_world)
            s.setObjectOrientation(h, [0, 0, np.deg2rad(yaw)], s.handle_world)
            s.setObjectInt32Param(h, s.shapeintparam_static, 1)
            s.setObjectInt32Param(h, s.shapeintparam_respondable, 1)
            s.setObjectSpecialProperty(h, s.objectspecialproperty_renderable | s.objectspecialproperty_detectable
                                       | s.objectspecialproperty_collidable | s.objectspecialproperty_measurable)
            s.setShapeColor(h, None, s.colorcomponent_ambient_diffuse, [0.6, 0.6, 0.65])
            self.created.append(h)
        for gx, gy in spec["goals"]:                       # penanda target (untuk video demo)
            m = s.createDummy(0.12)
            s.setObjectPosition(m, [gx, gy, self.z0], s.handle_world)
            self.created.append(m)
        used_plants = self.plants[: len(spec["plants"])]
        self.obstacles = [h for h in self.created if s.getObjectType(h) == s.object_shape_type] + used_plants + self.walls
        # pose awal robot
        x, y, th = spec["start"]
        q = [0, 0, float(np.sin(np.deg2rad(th) / 2)), float(np.cos(np.deg2rad(th) / 2))]
        s.setObjectPose(self.robot, [x, y, self.z0, *q], s.handle_world)
        s.resetDynamicObject(self.robot)
        self.step(10)
