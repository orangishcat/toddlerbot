"""Real-world robot interface for hardware integration.

Provides RealWorld class to interface with physical ToddlerBot hardware,
including Dynamixel motor control and IMU sensor integration.
"""

import time
from typing import Dict

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation as R

from toddlerbot.actuation import dynamixel_cpp
from toddlerbot.actuation.motor_id_map import create_mapped_controllers
from toddlerbot.sim import BaseSim, Obs
from toddlerbot.sim.robot import Robot

try:
    from toddlerbot.sensing.IMU import ThreadedIMU
except Exception as e:
    print(f"IMU module not found: {e}")


class RealWorld(BaseSim):
    """Real-world robot interface class."""

    def __init__(self, robot: Robot, max_target_step: float = 0.05):
        """Initializes the real-world robot interface.

        Args:
            robot (Robot): An instance of the Robot class containing configuration details.
            max_target_step (float, optional): Maximum change in commanded motor
                position per control step, in radians. Acts as a velocity limit
                (0.05 rad/step at 50 Hz == 2.5 rad/s). Defaults to 0.05.

        Attributes:
            has_imu (bool): Indicates if the robot is equipped with an Inertial Measurement Unit (IMU).
            has_dynamixel (bool): Indicates if the robot uses Dynamixel motors.
            negated_motor_names (List[str]): A list of motor names that require direction negation due to URDF configuration issues.
        """
        super().__init__("real_world")

        self.robot = robot
        # Safety: never command a large jump in a single control step.
        self.max_target_step = float(max_target_step)
        self._last_motor_target: npt.NDArray[np.float32] | None = None
        self._last_obs_motor_pos: npt.NDArray[np.float32] | None = None
        self._clamped_steps = 0

        self.imu = None
        try:
            self.imu = ThreadedIMU()
            self.imu.start()

        except Exception as e:
            print(f"IMU not found: {e}")

        self.controllers = []
        self.present_motor_idx = np.array([], dtype=int)
        self.motor_lens = []
        try:
            (
                self.controllers,
                self.motor_ports,
                self.physical_motor_ids,
                logical_motor_ids,
            ) = create_mapped_controllers(
                robot,
                "ttyCH9344USB[0-9]+",  # "ttyUSB0",
                2000000,
            )
            dynamixel_cpp.initialize(self.controllers)
            # Physical IDs are what the hardware answers on; logical IDs are
            # indices into the robot configuration (joint order). The two can
            # differ on robots whose motors were flashed in a different order.
            self.present_motor_idx = np.array(
                sum(logical_motor_ids, []), dtype=int
            )
            self.motor_lens = [len(ids) for ids in logical_motor_ids]

        except Exception as e:
            print(f"Dynamixel controller not found: {e}")

        # Warm up the observation retrieval
        if self.imu is not None:
            imu_data = self.imu.get_latest_state()
            counter = 0
            while not imu_data:
                counter += 1
                print(
                    f"\rWaiting for real-world observation data... [{counter}]",
                    end="",
                    flush=True,
                )
                imu_data = self.imu.get_latest_state()

            print("\nData received.")

    def step(self):
        """Perform a simulation step (no-op for real world interface)."""
        pass

    def motor_cur_to_tor(
        self, motor_cur: npt.NDArray[np.float32], motor_vel: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        """Convert motor current to torque using motor characteristics.

        Args:
            motor_cur: Motor current values in milliamps.
            motor_vel: Motor velocity values.

        Returns:
            Calculated motor torque values.
        """
        motor_cur_amp = motor_cur / 1000
        motor_tor = (
            np.maximum(np.abs(motor_cur_amp) - self.robot.motor_bi, 0)
            / self.robot.motor_ki
            * np.sign(motor_cur_amp)
        )
        motor_tor[motor_cur_amp * motor_vel < 0] *= 3
        motor_tor = np.where(
            self.robot.cur_sensor_mask == 1,
            motor_tor,
            motor_cur_amp * self.robot.motor_tau_max,
        )
        return motor_tor

    # @profile()
    def get_observation(self, retries: int = 2):
        """Retrieve and process sensor observations asynchronously.

        This method collects data from available sensors, such as Dynamixel motors and IMU, using asynchronous calls. It processes the collected data to generate a comprehensive observation object.

        Args:
            retries (int, optional): The number of retry attempts for obtaining motor state data. Defaults to 0.

        Returns:
            An observation object containing processed sensor data, including motor states and, if available, IMU angular velocity and Euler angles.
        """
        motor_state = dynamixel_cpp.get_motor_states(self.controllers, retries)

        all_motor_pos = []
        all_motor_vel = []
        all_motor_cur = []

        for key in sorted(motor_state.keys()):
            data = motor_state[key]
            pos = data["pos"]
            vel = data["vel"]
            cur = data["cur"]

            # Append all ids and corresponding data
            all_motor_pos.extend(pos)
            all_motor_vel.extend(vel)
            all_motor_cur.extend(cur)

        # Convert to numpy arrays, padding absent joints with zeros so the
        # observation has the full robot.nu length expected by policies.
        motor_pos = np.zeros(self.robot.nu, dtype=np.float32)
        motor_vel = np.zeros(self.robot.nu, dtype=np.float32)
        motor_cur = np.zeros(self.robot.nu, dtype=np.float32)
        idx = self.present_motor_idx
        # all_motor_* are collected in controller order, which is exactly the
        # order of idx. Do NOT re-sort them here: sorting the values but
        # assigning them to unsorted joint indices scrambles the observation.
        motor_pos[idx] = np.array(all_motor_pos, dtype=np.float32)
        motor_vel[idx] = np.array(all_motor_vel, dtype=np.float32)
        motor_cur[idx] = np.array(all_motor_cur, dtype=np.float32)
        self._last_obs_motor_pos = motor_pos
        motor_tor = self.motor_cur_to_tor(motor_cur, motor_vel)

        # Get the IMU data (optional)
        quat, ang_vel = None, None
        if self.imu:
            _, _, quat, _, _, ang_vel = self.imu.get_latest_state()

        return Obs(
            time=time.monotonic(),
            motor_pos=motor_pos,
            motor_vel=motor_vel,
            motor_cur=motor_cur,
            motor_tor=motor_tor,
            ang_vel=np.array(ang_vel, dtype=np.float32)
            if ang_vel is not None
            else None,
            rot=R.from_quat(quat, scalar_first=True) if quat is not None else None,
        )

    # @profile()
    def set_motor_target(
        self, motor_angles: Dict[str, float] | npt.NDArray[np.float32]
    ):
        """Sets the target angles for the robot's motors, adjusting for any negated motor directions and updating the positions of Dynamixel motors if present.

        Args:
            motor_angles (Dict[str, float]): A dictionary mapping motor names to their target angles in degrees.
        """
        if isinstance(motor_angles, dict):
            motor_pos = np.array(list(motor_angles.values()), dtype=np.float32)
        else:
            motor_pos = np.array(motor_angles, dtype=np.float32)

        # Rate-limit the command so a bad observation or policy output cannot
        # command a large jump in one control step. Start from the last
        # observed position so the very first command is also bounded.
        if self._last_motor_target is None:
            start = self._last_obs_motor_pos
            self._last_motor_target = (
                start.copy() if start is not None else motor_pos.copy()
            )
        delta = motor_pos - self._last_motor_target
        max_step = self.max_target_step
        if np.any(np.abs(delta) > max_step):
            self._clamped_steps += 1
            if self._clamped_steps == 1:
                worst = int(np.argmax(np.abs(delta)))
                print(
                    f"[RealWorld] target clamp active: "
                    f"{self.robot.motor_ordering[worst]} requested "
                    f"{delta[worst]:+.3f} rad, limited to {max_step:.3f} rad/step"
                )
        motor_pos = self._last_motor_target + np.clip(delta, -max_step, max_step)
        self._last_motor_target = motor_pos

        # Select only the assembled motors and reorder joint-space commands
        # into each controller's physical-ID order.
        reordered_pos = motor_pos[self.present_motor_idx]
        splits = np.split(reordered_pos, np.cumsum(self.motor_lens)[:-1])
        pos_vecs = [x.tolist() for x in splits]
        dynamixel_cpp.set_motor_pos(self.controllers, pos_vecs)

    def set_motor_kps(self, motor_kps: Dict[str, float]):
        """Sets the proportional gain (Kp) values for motors of type 'dynamixel'.

        If the robot has Dynamixel motors, this method updates their Kp values based on the provided dictionary. If a motor's Kp is not specified in the dictionary, it defaults to the value in the robot's configuration.

        Args:
            motor_kps (Dict[str, float]): A dictionary mapping motor names to their desired Kp values.
        """
        dynamixel_kps = np.array(self.robot.motor_kp_real, dtype=np.float32)
        for i, k in enumerate(self.robot.motor_ordering):
            if k in motor_kps:
                dynamixel_kps[i] = motor_kps[k]

        raise NotImplementedError(
            "Setting motor Kp values is not implemented in the real world interface."
        )

    def close(self):
        """Closes all active components.

        This method checks for active components such as Dynamixel motors and IMU sensors. It safely closes the connections to these components, ensuring that resources are released properly.
        """
        if self.imu:
            self.imu.close()

        dynamixel_cpp.close(self.controllers)
