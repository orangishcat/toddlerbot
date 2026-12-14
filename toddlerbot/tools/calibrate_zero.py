"""Tool for calibrating robot joint zero positions."""

import argparse
import os
from typing import List

import numpy as np
import yaml

from toddlerbot.actuation import dynamixel_cpp
from toddlerbot.actuation.motor_id_map import create_mapped_controllers
from toddlerbot.sim.robot import Robot

# This script is used to calibrate the zero points of the Dynamixel motors.


def main(robot: Robot, parts: List[str]):
    """Calibrates the robot's motors based on specified parts and updates the configuration.

    This function prompts the user to confirm the installation of calibration parts,
    calibrates the Dynamixel motors if present, and updates the motor configuration
    file with the initial positions of the specified parts.

    Args:
        robot (Robot): The robot instance containing configuration and joint attributes.
        parts (List[str]): A list of parts to calibrate. Can include specific parts
            like 'left_arm', 'right_arm', or 'all' to calibrate all parts.

    Raises:
        ValueError: If an invalid part is specified in the `parts` list.
        FileNotFoundError: If the motor configuration file is not found.
    """
    while True:
        response = input("Have you installed the calibration parts? (y/n) > ")
        response = response.strip().lower()
        if response == "y" or response[0] == "y":
            break
        if response == "n" or response[0] == "n":
            return

        print("Please answer 'yes' or 'no'.")

    (
        controllers,
        _ports,
        physical_ids_by_controller,
        logical_ids_by_controller,
    ) = create_mapped_controllers(
        robot,
        "ttyCH9344USB[0-9]+",  # "ttyUSB0",
        2000000,
        zero_pos=np.zeros(robot.nu, dtype=np.float32),
    )
    dynamixel_cpp.initialize(controllers)

    motor_state = dynamixel_cpp.get_motor_states(controllers, -1)

    if len(motor_state) == 0 or not controllers:
        raise RuntimeError("No motors found. Please check the connections.")

    motor_pos = np.zeros(robot.nu, dtype=np.float32)
    found_ids = set()
    for i, (physical_ids, logical_ids) in enumerate(
        zip(physical_ids_by_controller, logical_ids_by_controller)
    ):
        data = motor_state[f"controller_{i}"]
        pos = data["pos"]
        for j, (physical_id, logical_id) in enumerate(zip(physical_ids, logical_ids)):
            if logical_id in found_ids:
                print(
                    f"[calibrate_zero] Duplicate logical motor ID {logical_id} "
                    f"(controller {i}, physical ID {physical_id}); skipping."
                )
                continue
            motor_pos[logical_id] = pos[j]
            found_ids.add(logical_id)

    zero_pos = []
    for i, (name, pos) in enumerate(zip(robot.motor_ordering, motor_pos)):
        zero_pos.append(pos)

    dynamixel_cpp.close(controllers)

    # Generate the motor mask based on the specified parts
    all_parts = {
        "left_arm": [16, 17, 18, 19, 20, 21, 22],
        "right_arm": [23, 24, 25, 26, 27, 28, 29],
        "left_gripper": [30],
        "right_gripper": [31],
        "hip": [2, 3, 4, 5, 6, 10, 11, 12],
        "knee": [7, 13],
        "left_ankle": [8, 9],
        "right_ankle": [14, 15],
        "neck": [0, 1],
    }
    if "all" in parts:
        motor_mask = robot.motor_ids
    else:
        motor_mask = []
        for part in parts:
            if part not in all_parts:
                raise ValueError(f"Invalid part: {part}")

            motor_mask.extend(all_parts[part])

    motor_config_path = os.path.join(
        "toddlerbot", "descriptions", robot.name, "motors.yml"
    )
    if os.path.exists(motor_config_path):
        motor_config = yaml.safe_load(open(motor_config_path, "r"))
        if motor_config is None:
            motor_config = {"motors": {}}
    else:
        motor_config = {"motors": {}}

    max_name_len = max(
        len(name)
        for id, name in zip(robot.motor_ids, robot.motor_ordering)
        if id in motor_mask
    )
    print(f"Updating motor zero point at {motor_config_path}...")
    for id, name, pos in zip(robot.motor_ids, robot.motor_ordering, zero_pos):
        if id in motor_mask:
            if id not in found_ids:
                print(f"{name:<{max_name_len}} : not responding, skipping")
                continue
            if name not in motor_config["motors"]:
                motor_config["motors"][name] = {}
                motor_config["motors"][name]["zero_pos"] = 0.0

            pos = round(float(pos), 6)
            print(
                f"{name:<{max_name_len}} : {motor_config['motors'][name]['zero_pos']:<6} -> {pos}"
            )
            motor_config["motors"][name]["zero_pos"] = pos

    with open(motor_config_path, "w") as f:
        yaml.dump(motor_config, f, indent=4, default_flow_style=False, sort_keys=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the zero point calibration.")
    parser.add_argument(
        "--robot",
        type=str,
        default="toddlerbot_2xc",
        help="The name of the robot. Need to match the name in descriptions.",
    )
    parser.add_argument(
        "--parts",
        type=str,
        default="all",
        help="Specify parts to calibrate. Use 'all' or a subset of [left_arm, right_arm, left_gripper, right_gripper, hip, knee, left_ankle, right_ankle, neck], split by space.",
    )
    args = parser.parse_args()

    # Parse parts into a list
    parts = args.parts.split(" ") if args.parts != "all" else ["all"]

    robot = Robot(args.robot)

    main(robot, parts)
