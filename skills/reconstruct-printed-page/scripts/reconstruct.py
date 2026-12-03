"""Reconstruct one printed page using the three bundled processing stages."""

import argparse
import math
from pathlib import Path
import subprocess
import sys


SCRIPTS = Path(__file__).resolve().parent


def sample_rate(value):
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0:
        raise argparse.ArgumentTypeError("sample rate must be finite and positive")
    return rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True, help="new output directory")
    parser.add_argument("--orientation-rate", type=sample_rate, default=4,
                        help="frames per second to inspect for the target and upright reference")
    parser.add_argument("--registration-rate", type=sample_rate, default=1,
                        help="frames per second to sample for alignment")
    parser.add_argument("--coherent-strokes", action="store_true",
                        help="prefer one clean source for a word or connected line")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"video does not exist: {args.video}")
    output = args.output_dir
    report = output / "reference.json"
    registered = output / "registered"
    composite = output / "composite"
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.exit(1, f"Could not create the output directory: {error}\n")

    try:
        orientation = subprocess.run(
            [sys.executable, SCRIPTS / "orient.py", args.video, "--output", output / "reference.png",
             "--sample-rate", str(args.orientation_rate)], check=True, stdout=subprocess.PIPE,
        )
        report.write_bytes(orientation.stdout)
        subprocess.run(
            [sys.executable, SCRIPTS / "register.py", args.video, "--orientation-report", report,
             "--sample-rate", str(args.registration_rate), "--output-dir", registered], check=True,
        )
        command = [sys.executable, SCRIPTS / "composite.py", registered / "registration.json",
                   "--output-dir", composite]
        if args.coherent_strokes:
            command.append("--coherent-strokes")
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Reconstruction stopped: {error}\nWork directory: {output}\n")
    print(composite / "composite.png")


if __name__ == "__main__":
    main()
