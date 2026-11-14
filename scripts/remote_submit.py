"""Submit a Slurm job and stream its logs over the SSH connection."""

import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path


def prepare_environment(work_dir: Path) -> Path:
    """Create the project environment and refresh changed requirements."""
    environment_dir = work_dir / ".venv"
    python = environment_dir / "bin" / "python"
    requirements = work_dir / "requirements.txt"
    fingerprint = hashlib.sha256(requirements.read_bytes()).hexdigest()
    installed_requirements = environment_dir / ".requirements.sha256"

    with (work_dir / ".venv.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        if not python.is_file() or not (environment_dir / "bin" / "pip").is_file():
            subprocess.run(
                [sys.executable, "-m", "venv", str(environment_dir)],
                check=True,
                stdout=sys.stderr,
            )

        if (
            not installed_requirements.is_file()
            or installed_requirements.read_text() != fingerprint
        ):
            subprocess.run(
                [
                    str(python),
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "-r",
                    str(requirements),
                ],
                check=True,
                stdout=sys.stderr,
            )
            installed_requirements.write_text(fingerprint)

    return python


def stream_logs(process: subprocess.Popen, log_paths: list[Path]) -> int:
    streams = {}

    with ExitStack() as stack:
        while True:
            finished = process.poll() is not None

            for path in log_paths:
                if path not in streams:
                    try:
                        streams[path] = stack.enter_context(path.open("rb"))
                    except FileNotFoundError:
                        continue

                shutil.copyfileobj(streams[path], sys.stdout.buffer)

            sys.stdout.buffer.flush()

            if finished:
                return process.wait()

            time.sleep(0.2)


def main() -> int:
    (
        remote_dir,
        remote_log_dir,
        python_bin,
        script_name,
        batch_name,
        config_name,
    ) = sys.argv[1:7]
    script_arguments = sys.argv[7:]

    work_dir = Path(remote_dir).expanduser().resolve()
    os.chdir(work_dir)

    log_dir = Path(remote_log_dir).expanduser().resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    if not python_bin:
        python_bin = str(prepare_environment(work_dir))

    job_command = [
        str(work_dir / batch_name),
        python_bin,
        str(work_dir / script_name),
    ]

    if config_name:
        job_command.extend(["--config", str(work_dir / config_name)])

    job_command.extend(script_arguments)

    command = [
        "sbatch",
        "--parsable",
        "--wait",
        f"--chdir={work_dir}",
        f"--output={log_dir}/%j.out",
        f"--error={log_dir}/%j.err",
        *job_command,
    ]

    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            submission = process.stdout.readline()

            if not submission:
                return process.wait() or 1

            job_id = submission.decode("ascii").strip().split(";", 1)[0]

            if not job_id.isdigit():
                raise ValueError(f"Invalid Slurm job ID: {submission!r}")

            sys.stdout.buffer.write(submission)
            sys.stdout.buffer.flush()

            log_paths = [log_dir / f"{job_id}.out", log_dir / f"{job_id}.err"]
            return stream_logs(process, log_paths)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        print(
            f"Python environment setup failed (exit {error.returncode}).",
            file=sys.stderr,
        )
        sys.exit(error.returncode)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
