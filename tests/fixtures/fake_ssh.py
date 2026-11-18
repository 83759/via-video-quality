"""Execute SSH commands locally, with a fixed response for job monitoring."""

import os
import subprocess
import sys


def main():
    command = sys.argv[-1]
    if " --resume " in command:
        if os.environ.get("FIXTURE_SETUP_LOG"):
            print(os.environ["FIXTURE_SETUP_LOG"], file=sys.stderr, flush=True)
        print("314", flush=True)
        return int(os.environ.get("FIXTURE_JOB_STATUS", "0"))
    return subprocess.call(["bash", "-c", command])


if __name__ == "__main__":
    sys.exit(main())
