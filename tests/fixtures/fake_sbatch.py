"""Run a submitted batch script locally and write its Slurm-style logs."""

import os
import subprocess
import sys
from pathlib import Path


def main():
    arguments = sys.argv[1:]
    options = {}
    while arguments[0].startswith("--"):
        option = arguments.pop(0)
        if "=" in option:
            name, value = option.split("=", 1)
            options[name] = value

    output_path = Path(options["--output"].replace("%j", "314"))
    error_path = Path(options["--error"].replace("%j", "314"))
    sys.stdout.buffer.write(b"314\n")
    sys.stdout.buffer.flush()

    with output_path.open("w") as output, error_path.open("w") as error:
        result = subprocess.run(
            [os.environ.get("FIXTURE_BASH", "bash"), *arguments],
            cwd=options["--chdir"],
            env=dict(os.environ, SLURM_JOB_ID="314"),
            stdout=output,
            stderr=error,
        )
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
