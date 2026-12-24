import time
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient


class RobotSorting:
    """Antarmuka CoppeliaSim untuk sistem sortir warna otomatis (Soal 3)."""

    def __init__(self):
        self.client = RemoteAPIClient()
        self.sim = self.client.require("sim")

        self.base = self.sim.getObject("/Dobot")
        self.motors = [self.sim.getObject(f"/Dobot/motor{i}") for i in range(1, 5)]
        self.aux_elbow = self.sim.getObject("/Dobot/auxMotor1")
        self.aux_wrist = self.sim.getObject("/Dobot/auxMotor2")
        self.tip = self.sim.getObject("/Dobot/suctionCup/DummyB")
        self.suction_link = self.sim.getObject("/Dobot/suctionCup/suctionCup_link2")
        self.conveyor = self.sim.getObject("/conveyor")
        self.prox_sensor = self.sim.getObject("/proximitySensor")
        self.vis_sensor = self.sim.getObject("/Vision_sensor")

        self.wadah = {
            "Merah": self.sim.getObject("/Wadah_Merah"),
            "Hijau": self.sim.getObject("/Wadah_Hijau"),
            "Biru":  self.sim.getObject("/Wadah_Biru"),
        }
        self.balok_induk = {
            "Merah": self.sim.getObject("/Balok_Merah"),
            "Hijau": self.sim.getObject("/Balok_Hijau"),
            "Biru":  self.sim.getObject("/Balok_Biru"),
        }
        self.dt = self.sim.getSimulationTimeStep()

    def mulai(self):
        if self.sim.getSimulationState() != self.sim.simulation_stopped:
            self.sim.stopSimulation()
            while self.sim.getSimulationState() != self.sim.simulation_stopped:
                time.sleep(0.05)

        self.sim.setStepping(True)
        self.sim.startSimulation()
        self.dt = self.sim.getSimulationTimeStep()
        self.set_suction(False)
        self.set_conveyor(0.0)
        self.step(10)

    def berhenti(self):
        try:
            self.set_suction(False)
            self.set_conveyor(0.0)
        except Exception:
            pass
        self.sim.setStepping(False)
        self.sim.stopSimulation()
        while self.sim.getSimulationState() != self.sim.simulation_stopped:
            time.sleep(0.05)

    def step(self, n=1):
        for _ in range(n):
            self.sim.step()

    def waktu_simulasi(self):
        return float(self.sim.getSimulationTime())

    def siapkan_pool_balok(self, jumlah_per_warna=3):
        """
        Membuat pool balok (default 3/warna = 9 balok) selama simulasi berlangsung.
        Salinan otomatis hilang saat simulasi berhenti sehingga scene tetap bersih.
        """
        pool_per_warna = {}
        warna_dari_handle = {}
        prop_wajib = (
            self.sim.objectspecialproperty_detectable
            | self.sim.objectspecialproperty_renderable
        )

        for warna, h_induk in self.balok_induk.items():
            daftar = [h_induk]
            for _ in range(jumlah_per_warna - 1):
                h_baru = self.sim.copyPasteObjects([h_induk], 0)[0]
                daftar.append(h_baru)

            for h in daftar:
                prop = self.sim.getObjectSpecialProperty(h)
                self.sim.setObjectSpecialProperty(h, prop | prop_wajib)
                warna_dari_handle[h] = warna

            pool_per_warna[warna] = daftar

        return pool_per_warna, warna_dari_handle

    def baca_parameter_scene(self):
        """Membaca panjang link & batas sendi Dobot langsung dari scene."""
        self.kirim_sendi([0.0, 0.0, 0.0, 0.0])
        self.step(20)

        p_m1 = self.sim.getObjectPosition(self.motors[0], -1)
        p_m2 = self.sim.getObjectPosition(self.motors[1], -1)
        p_elbow = self.sim.getObjectPosition(self.aux_elbow, -1)
        p_wrist = self.sim.getObjectPosition(self.aux_wrist, -1)
        p_tip = self.sim.getObjectPosition(self.tip, -1)

        x_b, y_b = p_m1[0], p_m1[1]
        z_sh = p_m2[2]
        L2 = p_elbow[2] - z_sh
        r_wrist = np.hypot(p_wrist[0] - x_b, p_wrist[1] - y_b)
        r_tip = np.hypot(p_tip[0] - x_b, p_tip[1] - y_b)
        L3 = r_wrist
        L_ee = r_tip - r_wrist
        d_ee = p_elbow[2] - p_tip[2]

        limits = []
        for h in self.motors:
            _, interval = self.sim.getJointInterval(h)
            limits.append((float(interval[0]), float(interval[0] + interval[1])))

        return {
            "x_b": float(x_b),
            "y_b": float(y_b),
            "z_sh": float(z_sh),
            "L2": float(L2),
            "L3": float(L3),
            "L_ee": float(L_ee),
            "d_ee": float(d_ee),
            "limits": limits,
        }

    def baca_posisi_wadah(self):
        """Mengembalikan koordinat pusat (x, y) tiap wadah sortir."""
        hasil = {}
        for warna, h in self.wadah.items():
            p = self.sim.getObjectPosition(h, -1)
            hasil[warna] = np.array([p[0], p[1]], dtype=float)
        return hasil

    def baca_sendi(self):
        return np.array([self.sim.getJointPosition(h) for h in self.motors], dtype=float)

    def kirim_sendi(self, q):
        for h, val in zip(self.motors, q):
            self.sim.setJointTargetPosition(h, float(val))

    def baca_posisi_tip(self):
        return np.array(self.sim.getObjectPosition(self.tip, -1), dtype=float)

    def set_suction(self, aktif: bool):
        status = "on" if aktif else "off"
        self.sim.writeCustomStringData(self.suction_link, "activity", status)

    def set_conveyor(self, vel: float):
        packed = self.sim.packTable({"vel": float(vel)})
        self.sim.setBufferProperty(self.conveyor, "customData.__ctrl__", packed)

    def baca_proximity(self):
        """Mengembalikan (terdeteksi: bool, handle_terdeteksi: int)."""
        res = self.sim.readProximitySensor(self.prox_sensor)
        if isinstance(res, (tuple, list)):
            det = bool(res[0] > 0)
            h_det = int(res[3]) if (det and len(res) >= 4) else -1
            return det, h_det
        return bool(res > 0), -1

    def posisi_objek(self, handle):
        return np.array(self.sim.getObjectPosition(handle, -1), dtype=float)

    def set_pose_objek(self, handle, pos, ori=(0.0, 0.0, 0.0)):
        if self.sim.getObjectParent(handle) != -1:
            self.sim.setObjectParent(handle, -1, True)
        self.sim.setObjectPosition(handle, -1, [float(v) for v in pos])
        self.sim.setObjectOrientation(handle, -1, [float(v) for v in ori])
        self.sim.resetDynamicObject(handle)