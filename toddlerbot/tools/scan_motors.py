"""Scan the robot's serial ports to find which Dynamixel motors respond.

This tool pings every motor ID on each matching serial port (read-only: it does
not enable torque, reboot, or change any motor state) and reports which motors
answered. IDs are mapped to joint names using the selected robot description so
missing or disconnected joints are easy to spot.

Example:
    python toddlerbot/tools/scan_motors.py --robot toddlerbot_2xc

    # Restrict to a single port and use a different baudrate
    python toddlerbot/tools/scan_motors.py --port-pattern 'ttyCH9344USB5' --baudrate 1000000

    # Map /dev names to the physical channel labels by watching the LEDs
    python toddlerbot/tools/scan_motors.py --identify

The scan applies the physical -> logical motor ID corrections from
``toddlerbot.actuation.motor_id_map`` (documented in the README). Use
``--no-remap`` to report the raw IDs flashed on the motors instead.
"""

import argparse
import errno
import glob
import os
import re
import time
from typing import Dict, List

from toddlerbot.actuation import dynamixel_cpp
from toddlerbot.actuation.motor_id_map import mapping_description, physical_to_logical
from toddlerbot.sim.robot import Robot


def port_open_error(port: str) -> str | None:
    """Return a human-readable reason if ``port`` cannot be opened."""
    try:
        fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM):
            hint = (
                "permission denied; add your user to the dialout group "
                "(sudo usermod -aG dialout $USER) and log in again"
            )
        elif exc.errno == errno.EBUSY:
            hint = (
                "port is busy; close Dynamixel Wizard or any other program "
                "using this serial port"
            )
        else:
            hint = exc.strerror or str(exc)
        return hint
    else:
        os.close(fd)
        return None


def find_ports(port_pattern: str) -> List[str]:
    """Return the sorted ``/dev`` entries whose name matches ``port_pattern``."""
    pattern = re.compile(port_pattern)
    return sorted(
        path
        for path in glob.glob("/dev/*")
        if pattern.fullmatch(path.rsplit("/", 1)[-1])
    )


def identify_channels(
    port_pattern: str,
    baudrate: int,
    protocol_version: int,
    max_motor_id: int,
    seconds: float,
    cooldown: float,
) -> None:
    """Blink each port's activity LED in turn to map /dev names to labels.

    Pings are harmless (read-only), but the serial traffic makes the per-channel
    TX/RX LED flash. Watch the board and note which physical label lights up for
    each printed device path, then pass that mapping to ``--port-pattern``.
    """
    ports = find_ports(port_pattern)
    if not ports:
        raise RuntimeError(f"No ports matched pattern {port_pattern!r}.")

    print(
        "Watch the board's channel LEDs. Each device path is driven for "
        f"{seconds:.1f}s, then pauses {cooldown:.1f}s.\n"
    )
    for port in ports:
        print(f">>> Driving {port} — watch which LED flashes ...", flush=True)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                dynamixel_cpp.scan_port(port, baudrate, protocol_version, max_motor_id)
            except Exception as exc:  # pragma: no cover - hardware dependent
                print(f"[scan_motors] Error driving {port}: {exc}")
                break
        time.sleep(cooldown)

    print("\nDone. Record the /dev path -> physical label mapping above.")


def scan_ports(
    port_pattern: str,
    baudrate: int,
    protocol_version: int,
    max_motor_id: int,
) -> Dict[str, List[int]]:
    """Ping all motor IDs on each port matching ``port_pattern``.

    Returns raw physical IDs as flashed on the motors; the caller is responsible
    for translating them to logical joint indices.

    Args:
        port_pattern: Regular expression matched against ``/dev`` entry names.
        baudrate: Serial baudrate used by the motors.
        protocol_version: Dynamixel protocol version (2.0 for X-series).
        max_motor_id: Exclusive upper bound of the IDs to scan (scans 0..max-1).

    Returns:
        Mapping from device path to the sorted list of responding motor IDs.
    """
    ports = find_ports(port_pattern)

    results: Dict[str, List[int]] = {}
    failed_ports: List[str] = []
    for port in ports:
        error = port_open_error(port)
        if error is not None:
            print(f"[scan_motors] Cannot open {port}: {error}")
            failed_ports.append(port)
            continue

        try:
            ids = dynamixel_cpp.scan_port(
                port, baudrate, protocol_version, max_motor_id
            )
        except Exception as exc:  # pragma: no cover - hardware dependent
            print(f"[scan_motors] Error scanning {port}: {exc}")
            failed_ports.append(port)
            continue
        results[port] = sorted(ids)
        print(f"{port}: ids={sorted(ids)}")

    if not results and failed_ports:
        raise RuntimeError(
            "Could not open or scan any matching port:\n  "
            + "\n  ".join(failed_ports)
        )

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
    parser.add_argument(
        "--no-remap",
        action="store_true",
        help="Report raw physical motor IDs without applying the known "
        "physical -> logical ID corrections.",
    )
    parser.add_argument(
        "--identify",
        action="store_true",
        help="Drive each port in turn so its LED flashes, to map /dev names to "
        "the board's physical channel labels. No motor scanning/reporting.",
    )
    parser.add_argument(
        "--identify-seconds",
        type=float,
        default=2.0,
        help="How long to drive each port in --identify mode (default: 2s).",
    )
    parser.add_argument(
        "--identify-cooldown",
        type=float,
        default=1.0,
        help="Pause between ports in --identify mode (default: 1s).",
    )
    args = parser.parse_args()

    if args.identify:
        identify_channels(
            args.port_pattern,
            args.baudrate,
            args.protocol_version,
            args.max_id,
            args.identify_seconds,
            args.identify_cooldown,
        )
        return

    robot = Robot(args.robot)
    id_to_name = dict(zip(robot.motor_ids, robot.motor_ordering))
    expected = list(robot.motor_ids)

    print(
        f"Robot: {args.robot}  expected {len(expected)} motors "
        f"(IDs {expected[0]}..{expected[-1]})"
    )

    if not args.no_remap:
        rows = mapping_description()
        if rows:
            print("\nApplying physical -> logical motor ID corrections:")
            for port, physical_id, logical_id in rows:
                name = id_to_name.get(logical_id, "<unknown>")
                print(f"  {port}: id {physical_id:2d} -> {logical_id:2d}  {name}")

    results = scan_ports(
        args.port_pattern, args.baudrate, args.protocol_version, args.max_id
    )
    if not results:
        raise RuntimeError(
            f"No ports matched pattern {args.port_pattern!r}. "
            "Check the connection and the port pattern."
        )

    responded: Dict[int, List[str]] = {}
    raw_ids = set()
    for port, ids in results.items():
        raw_ids.update(ids)
        for physical_id in ids:
            logical_id = (
                physical_id
                if args.no_remap
                else physical_to_logical(port, physical_id)
            )
            label = f"{port} (physical {physical_id})"
            responded.setdefault(logical_id, []).append(label)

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

    print(
        f"\nSummary: {len(found)}/{len(expected)} expected joints responding "
        f"({len(raw_ids)} unique physical IDs seen)"
    )

    if args.fail_on_missing and missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
