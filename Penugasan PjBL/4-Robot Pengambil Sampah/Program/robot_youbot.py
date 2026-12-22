import math
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient


class RobotYouBot:
    """Satu-satunya kelas antarmuka ke CoppeliaSim untuk KUKA youBot (Soal 4)."""

    def __init__(self):
        self.client = RemoteAPIClient()
        self.sim = self.client.require("sim")
        self.dt = 0.05

        self.youbot = self.sim.getObject("/youBot")
        self.ref = self.sim.getObject("/youBot/youBot_ref")
        self.vis_sensor = self.sim.getObject("/youBot/Vision_sensor")
        self.kompartemen = self.sim.getObject("/youBot/Kompartemen")
        self.tempat_sampah = self.sim.getObject("/Tempat_Sampah")

        # 4 roda mecanum: [FL, RL, RR, FR]
        self.wheel_joints = [
            self.sim.getObject("/youBot/Joint/Rectangle0/rollingJoint_fl"),
            self.sim.getObject("/youBot/rollingJoint_rl"),
            self.sim.getObject("/youBot/rollingJoint_rr"),
            self.sim.getObject("/youBot/Joint/Rectangle0/rollingJoint_fr"),
        ]

        # 5 sendi lengan manipulator
        self.arm_joints = [
            self.sim.getObject("/youBot/youBotArmJoint0"),
            self.sim.getObject("/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1"),
            self.sim.getObject("/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/youBotArmJoint2"),
            self.sim.getObject("/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/youBotArmJoint2/Rectangle9/youBotArmJoint3"),
            self.sim.getObject("/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/youBotArmJoint2/Rectangle9/youBotArmJoint3/Rectangle8/youBotArmJoint4"),
        ]

    def mulai(self):
        if self.sim.getSimulationState() != self.sim.simulation_stopped:
            self.sim.stopSimulation()
            while self.sim.getSimulationState() != self.sim.simulation_stopped:
                pass
        self.sim.setStepping(True)
        self.sim.startSimulation()
        self.dt = float(self.sim.getSimulationTimeStep())
        self.step(2)

    def berhenti(self):
        self.set_kecepatan_roda([0.0, 0.0, 0.0, 0.0])
        self.sim.stopSimulation()
        while self.sim.getSimulationState() != self.sim.simulation_stopped:
            pass
        self.sim.setStepping(False)

    def step(self, n=1):
        for _ in range(n):
            self.sim.step()

    def waktu_simulasi(self):
        return float(self.sim.getSimulationTime())

    def baca_geometri_scene(self):
        """Membaca dimensi roda, wheelbase, dan batas sendi langsung dari scene."""
        p_fl = np.array(self.sim.getObjectPosition(self.wheel_joints[0], -1))
        p_rl = np.array(self.sim.getObjectPosition(self.wheel_joints[1], -1))
        p_rr = np.array(self.sim.getObjectPosition(self.wheel_joints[2], -1))
        p_fr = np.array(self.sim.getObjectPosition(self.wheel_joints[3], -1))

        # Jari-jari roda = ketinggian pusat roda dari lantai (Z)
        r_roda = float(np.mean([p_fl[2], p_rl[2], p_rr[2], p_fr[2]]))
        # Setengah panjang (lx) dan setengah lebar (ly) wheelbase
        lx = 0.5 * float(np.linalg.norm(p_fl[:2] - p_rl[:2]))
        ly = 0.5 * float(np.linalg.norm(p_fl[:2] - p_fr[:2]))

        # Parameter kamera
        res = self.sim.getVisionSensorImg(self.vis_sensor)[1]
        fov_rad = float(self.sim.getObjectFloatParam(self.vis_sensor, self.sim.visionfloatparam_perspective_angle))

        # Batas sendi lengan
        batas_lengan = []
        for j in self.arm_joints:
            cyclic, interval = self.sim.getJointInterval(j)
            batas_lengan.append((float(interval[0]), float(interval[0] + interval[1])))

        return {
            "r_roda": r_roda,
            "lx": lx,
            "ly": ly,
            "res_kamera": tuple(res),
            "fov_deg": math.degrees(fov_rad),
            "batas_lengan_rad": batas_lengan,
        }

    def baca_pose_base(self):
        """Mengembalikan (x, y, yaw) base di frame dunia. yaw=0 saat menghadap +Y."""
        pos = self.sim.getObjectPosition(self.ref, -1)
        m = self.sim.getObjectMatrix(self.ref, -1)
        # Sumbu +Y lokal /youBot_ref adalah arah hadap depan robot
        fx = m[1]
        fy = m[5]
        yaw = math.atan2(fy, fx) - math.pi / 2.0
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        return float(pos[0]), float(pos[1]), float(yaw)

    def set_kecepatan_roda(self, omega_fl_rl_rr_fr):
        """Kirim kecepatan sudut [FL, RL, RR, FR] dalam rad/s."""
        for j, w in zip(self.wheel_joints, omega_fl_rl_rr_fr):
            self.sim.setJointTargetVelocity(j, float(w))

    def baca_sendi_lengan(self):
        return np.array([self.sim.getJointPosition(j) for j in self.arm_joints], dtype=float)

    def kirim_sendi_lengan(self, q_rad):
        for j, val in zip(self.arm_joints, q_rad):
            self.sim.setJointTargetPosition(j, float(val))

    def set_gripper(self, tutup=True):
        cmd = "close" if tutup else "open"
        self.sim.writeCustomStringData(self.youbot, "gripper", cmd)

    def baca_citra_kamera(self):
        """Membaca citra RGB (H, W, 3) uint8 dari /youBot/Vision_sensor (baris 0 = atas)."""
        img_bytes, res = self.sim.getVisionSensorImg(self.vis_sensor)
        w, h = int(res[0]), int(res[1])
        img = np.frombuffer(img_bytes, dtype=np.uint8).reshape((h, w, 3))
        # CoppeliaSim mengembalikan citra dari bawah ke atas, jadi dibalik vertikal
        return np.flipud(img).copy()