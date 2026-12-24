import time
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient


class Robot:
    """Satu-satunya kelas yang mengakses API CoppeliaSim untuk Soal 1 (Dobot Magician)."""

    def __init__(self):
        self.client = RemoteAPIClient()
        self.sim = self.client.require("sim")

        # Handle komponen utama scene
        self.base = self.sim.getObject("/Dobot")
        self.motors = [self.sim.getObject(f"/Dobot/motor{i}") for i in range(1, 5)]
        self.aux_elbow = self.sim.getObject("/Dobot/auxMotor1")
        self.aux_wrist = self.sim.getObject("/Dobot/auxMotor2")
        self.tip = self.sim.getObject("/Dobot/suctionCup/DummyB")
        self.suction_link = self.sim.getObject("/Dobot/suctionCup/suctionCup_link2")
        self.conveyor = self.sim.getObject("/conveyor")
        self.prox_sensor = self.sim.getObject("/proximitySensor")
        self.cuboids = [
            self.sim.getObject("/Dobot/Cuboid"),
            self.sim.getObject("/Cuboid[0]"),
            self.sim.getObject("/Cuboid[1]"),
        ]
        self.dt = self.sim.getSimulationTimeStep()

    def mulai(self):
        self.sim.setStepping(True)
        self.sim.startSimulation()
        self.dt = self.sim.getSimulationTimeStep()
        for h in self.cuboids:
            try:
                prop = self.sim.getObjectSpecialProperty(h)
                self.sim.setObjectSpecialProperty(h, prop | self.sim.objectspecialproperty_detectable)
            except Exception:
                pass
        self.step(15)

    def berhenti(self):
        self.sim.setStepping(False)
        self.sim.stopSimulation()
        while self.sim.getSimulationState() != self.sim.simulation_stopped:
            time.sleep(0.05)

    def step(self, n=1):
        for _ in range(n):
            self.sim.step()

    def waktu_simulasi(self):
        return float(self.sim.getSimulationTime())

    def baca_parameter_scene(self):
        """Membaca panjang link & batas sendi langsung dari scene (tanpa ketik manual)."""
        # Pastikan posisi di [0, 0, 0, 0] sebelum mengukur dimensi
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

    def cek_sensor_zona(self):
        res = self.sim.readProximitySensor(self.prox_sensor)
        if isinstance(res, (tuple, list)):
            return bool(res[0] > 0)
        return bool(res > 0)

    def baca_posisi_balok(self, idx):
        return np.array(self.sim.getObjectPosition(self.cuboids[idx], -1), dtype=float)

    def set_pose_balok(self, idx, pos, ori=(0.0, 0.0, 0.0)):
        h = self.cuboids[idx]
        self.sim.setObjectPosition(h, -1, [float(v) for v in pos])
        self.sim.setObjectOrientation(h, -1, [float(v) for v in ori])
        self.sim.resetDynamicObject(h)


if __name__ == "__main__":
    from kinematika_dobot import KinematikaDobot

    robot = Robot()
    robot.mulai()
    try:
        params = robot.baca_parameter_scene()
        kin = KinematikaDobot(params)

        print("=== PARAMETER DOBOT YANG DIBACA DARI SCENE ===")
        print(
            f"Base=({params['x_b']:.4f}, {params['y_b']:.4f}), z_sh={params['z_sh']:.4f} m | "
            f"L2={params['L2']*1000:.2f} mm, L3={params['L3']*1000:.2f} mm, "
            f"L_ee={params['L_ee']*1000:.2f} mm, d_ee={params['d_ee']*1000:.2f} mm"
        )

        print("\n=== UJI 1: GALAT FK BUATAN SENDIRI VS SIMULATOR (TARGET <= 1.0 mm) ===")
        uji_q_deg = [
            [0, 0, 0, 0],
            [30, 20, 15, 0],
            [-60, 25, 20, 0],
            [45, 45, 50, 0],
            [-73, 20, 19, 0],
        ]
        max_fk_err = 0.0
        for q_deg in uji_q_deg:
            robot.kirim_sendi(np.radians(q_deg))
            robot.step(70)
            q_act = robot.baca_sendi()
            p_sim = robot.baca_posisi_tip()
            p_fk = kin.fk(q_act)
            err_mm = np.linalg.norm(p_fk - p_sim) * 1000.0
            max_fk_err = max(max_fk_err, err_mm)
            print(
                f"q={str(q_deg):18s} | FK=({p_fk[0]:+.4f},{p_fk[1]:+.4f},{p_fk[2]:+.4f}) "
                f"| SIM=({p_sim[0]:+.4f},{p_sim[1]:+.4f},{p_sim[2]:+.4f}) | err={err_mm:.3f} mm"
            )
        print(f"--> Galat FK maksimum: {max_fk_err:.3f} mm")

        print("\n=== UJI 2: VERIFIKASI FK(IK(p)) = p & GERAK KE TITIK TARGET ===")
        target_pts = [
            ("Balok 1 (atas)", robot.baca_posisi_balok(0) + np.array([0, 0, 0.06])),
            ("Balok 2 (atas)", robot.baca_posisi_balok(1) + np.array([0, 0, 0.06])),
            ("Balok 3 (atas)", robot.baca_posisi_balok(2) + np.array([0, 0, 0.06])),
            ("Zona Konveyor", np.array([0.040, 0.180, 0.145])),
        ]
        for nama, p_tgt in target_pts:
            q_sol = kin.ik(p_tgt)
            p_back = kin.fk(q_sol)
            err_math = np.linalg.norm(p_back - p_tgt) * 1000.0

            robot.kirim_sendi(q_sol)
            robot.step(80)
            p_sim = robot.baca_posisi_tip()
            err_sim = np.linalg.norm(p_sim - p_tgt) * 1000.0
            print(
                f"{nama:15s} | q_ik={[round(v,1) for v in np.degrees(q_sol[:3])]} deg "
                f"| err fk(ik)={err_math:.5f} mm | err sim={err_sim:.3f} mm"
            )
    finally:
        robot.berhenti()