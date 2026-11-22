"""Execute SSH commands locally, with a fixed response for job monitoring."""

import os
import subprocess
import sys


def main():
    command = sys.argv[-1]
    if " --resume " in command:
        if os.environ.get("FIXTURE_SETUP_LOG"):
            print(os.environ["FIXTURE_SETUP_LOG"], file=sys.stderr, flush=True)
        sys.stdout.buffer.write(b"314\n")
        sys.stdout.buffer.flush()
        return int(os.environ.get("FIXTURE_JOB_STATUS", "0"))
    environment = dict(os.environ)
    environment.pop("MSYS2_ARG_CONV_EXCL", None)
    return subprocess.call(
        [environment.get("FIXTURE_BASH", "bash"), "-c", command], env=environment
    )


if __name__ == "__main__":
    sys.exit(main())
