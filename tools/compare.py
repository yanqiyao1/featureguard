"""Run the same generated cases against two analyzers with python3 -m tools.compare."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "19bc49b"


def evaluate(package):
    # Python can import the package directly from Git's zip file. Run the same
    # driver in separate interpreters so neither reuses the other's modules.
    result = subprocess.run(
        [sys.executable, "-B", "-S", str(ROOT / "tools" / "experiment.py")],
        env={**os.environ, "PYTHONPATH": str(package)}, capture_output=True, text=True,
    )
    if result.returncode not in (0, 1) or not result.stdout:
        raise SystemExit(result.stderr or "Experiment failed without a report.")
    return json.loads(result.stdout)


def false_passes(report):
    # Keep explicit uncertainty (FG003) separate from silently verified errors.
    return sum(1 for case in report["failures"]
               if case["verified"] and {"FG001", "FG002", "FG004"}.intersection(case["expected"]))


def main():
    with TemporaryDirectory() as directory:
        archive = Path(directory) / "baseline.zip"
        try:
            subprocess.run(["git", "archive", "--format=zip", "-o", str(archive),
                            BASELINE, "featureguard/"], cwd=ROOT, check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            raise SystemExit(f"Comparison requires Git and the local commit {BASELINE}.") from None
        baseline = evaluate(archive)
    current = evaluate(ROOT)

    print(f"{'Group':<18}{'Cases':>8}{BASELINE:>11}{'Current':>11}")
    totals = [0, 0, 0]
    for group, values in current["groups"].items():
        row = (values["cases"], baseline["groups"][group]["matched"], values["matched"])
        totals = [a + b for a, b in zip(totals, row)]
        print(f"{group:<18}{row[0]:>8}{row[1]:>11}{row[2]:>11}")
    print(f"{'Total matched':<18}{totals[0]:>8}{totals[1]:>11}{totals[2]:>11}")
    print(f"{'False passes':<26}{false_passes(baseline):>11}{false_passes(current):>11}")
    return int(bool(current["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
