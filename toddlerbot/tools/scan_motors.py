"""Scan the robot's serial ports to find which Dynamixel motors respond.

This tool pings every motor ID on each matching serial port (read-only: it does
not enable torque, reboot, or change any motor state) and reports which motors
answered. IDs are mapped to joint names using the selected robot description so
missing or disconnected joints are easy to spot.

Example:
    python toddlerbot/tools/scan_motors.py --robot toddlerbot_2xc

    # Restrict to a single port and use a different baudrate
    python toddlerbot/tools/scan_motors.py --port-pattern 'ttyCH9344USB5' --baudrate 1000000
"""

import argparse
import glob
import re
from typing import Dict, List

from toddlerbot.actuation import dynamixel_cpp
from toddlerbot.sim.robot import Robot


def scan_ports(
    port_pattern: str,
    baudrate: int,
    protocol_version: int,
    max_motor_id: int,
) -> Dict[str, List[int]]:
    """Ping all motor IDs on each port matching ``port_pattern``.

    Args:
        port_pattern: Regular expression matched against ``/dev`` entry names.
        baudrate: Serial baudrate used by the motors.
        protocol_version: Dynamixel protocol version (2.0 for X-series).
        max_motor_id: Exclusive upper bound of the IDs to scan (scans 0..max-1).

    Returns:
        Mapping from device path to the sorted list of responding motor IDs.
    """
    pattern = re.compile(port_pattern)
    ports = sorted(
        path
        for path in glob.glob("/dev/*")
        if pattern.fullmatch(path.rsplit("/", 1)[-1])
    )

    results: Dict[str, List[int]] = {}
    for port in ports:
        try:
            ids = dynamixel_cpp.scan_port(
                port, baudrate, protocol_version, max_motor_id
            )
        except Exception as exc:  # pragma: no cover - hardware dependent
            print(f"[scan_motors] Error scanning {port}: {exc}")
            continue
        results[port] = sorted(ids)
        print(f"{port}: ids={sorted(ids)}")

    return results


def main():
    """Scan the robot's motors and report responding vs. missing joints."""
    parser = argparse.ArgumentParser(
        description="Scan serial ports for responding Dynamixel motors."
    )
    parser.add_argument(
        "--robot",
        type=str,
        default="toddlerbot_2xc",
        help="The name of the robot. Need to match the name in descriptions.",
    )
    parser.add_argument(
        "--port-pattern",
        type=str,
        default="ttyCH9344USB[0-9]+",
        help="Regex matched against /dev entry names. Defaults to the CH9344 ports.",
    )
    parser.add_argument(
        "--baudrate",
        type=int,
        default=2000000,
        help="Motor baudrate.",
    )
    parser.add_argument(
        "--protocol-version",
        type=int,
        default=2,
        help="Dynamixel protocol version (2 for X-series motors).",
    )
    parser.add_argument(
        "--max-id",
        type=int,
        default=32,
        help="Exclusive upper bound of motor IDs to scan (scans 0..max_id-1).",
    )
    parser.add_argument(
        "--fail-on-missing",
        action="store_true",
        help="Exit with a non-zero status if any expected motor does not respond.",
    )
    args = parser.parse_args()

    robot = Robot(args.robot)
    id_to_name = dict(zip(robot.motor_ids, robot.motor_ordering))
    expected = list(robot.motor_ids)

    print(
        f"Robot: {args.robot}  expected {len(expected)} motors "
        f"(IDs {expected[0]}..{expected[-1]})"
    )

    results = scan_ports(
        args.port_pattern, args.baudrate, args.protocol_version, args.max_id
    )
    if not results:
        raise RuntimeError(
            f"No ports matched pattern {args.port_pattern!r}. "
            "Check the connection and the port pattern."
        )

    responded: Dict[int, List[str]] = {}
    for port, ids in results.items():
        for motor_id in ids:
            responded.setdefault(motor_id, []).append(port)

    found = sorted(responded)
    missing = [motor_id for motor_id in expected if motor_id not in responded]
    extra = [motor_id for motor_id in found if motor_id not in expected]

    print("\n=== RESPONDING ===")
    for motor_id in found:
        name = id_to_name.get(motor_id, "<unknown>")
        print(f"  id {motor_id:2d}  {name:<24} on {', '.join(responded[motor_id])}")

    print("\n=== NOT RESPONDING (expected but silent) ===")
    for motor_id in missing:
        print(f"  id {motor_id:2d}  {id_to_name.get(motor_id, '?')}")

    if extra:
        print("\n=== UNEXPECTED (responding but not in config) ===")
        for motor_id in extra:
            print(f"  id {motor_id:2d} on {', '.join(responded[motor_id])}")

    print(f"\nSummary: {len(found)}/{len(expected)} motors responding")

    if args.fail_on_missing and missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
