"""Submit or reconnect to a Slurm job and stream its logs over SSH."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO

JOB_POLL_INTERVAL = 15.0
ACCOUNTING_ATTEMPTS = 3
TERMINAL_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}


class JobMonitor:
    """Poll an existing job without tying its lifetime to the SSH session."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.next_poll = 0.0
        self.accounting_attempts = 0

    def poll(self) -> int | None:
        now = time.monotonic()
        if now < self.next_poll:
            return None
        self.next_poll = now + JOB_POLL_INTERVAL

        queue = subprocess.run(
            [
                "squeue",
                "--noheader",
                f"--user={os.getuid()}",
                "--states=all",
                "--format=%A|%T",
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        for line in queue.stdout.splitlines():
            job_id, state = line.strip().split("|")
            if job_id == self.job_id and state not in TERMINAL_STATES:
                self.accounting_attempts = 0
                return None

        accounting = subprocess.run(
            [
                "sacct",
                f"--jobs={self.job_id}",
                "--allocations",
                "--noheader",
                "--parsable2",
                "--format=JobIDRaw,State%40,ExitCode",
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        for line in accounting.stdout.splitlines():
            job_id, state, exit_code = line.strip().split("|")
            if job_id != self.job_id:
                continue
            state = state.split()[0]
            if state not in TERMINAL_STATES:
                continue

            status, signal = map(int, exit_code.split(":"))
            print(f"Job {self.job_id}: {state}", flush=True)
            if signal:
                return min(128 + signal, 255)
            if status:
                return min(status, 255)
            return 0 if state == "COMPLETED" else 1

        # Accounting can lag behind the job disappearing from the queue.
        self.accounting_attempts += 1
        if self.accounting_attempts >= ACCOUNTING_ATTEMPTS:
            raise ValueError(
                f"Job {self.job_id} is absent from the queue and its final status "
                "is unavailable in accounting. Check the job ID or retry later."
            )
        return None


def prepare_environment(work_dir: Path) -> Path:
    """Create the project environment and refresh changed requirements."""
    import fcntl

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


def stream_logs(
    poll_exit_code: Callable[[], int | None],
    log_paths: list[Path],
) -> int:
    streams = {}

    with ExitStack() as stack:
        while True:
            exit_code = poll_exit_code()

            for path in log_paths:
                if path not in streams:
                    try:
                        streams[path] = stack.enter_context(path.open("rb"))
                    except FileNotFoundError:
                        continue

                shutil.copyfileobj(streams[path], sys.stdout.buffer)

            sys.stdout.buffer.flush()

            if exit_code is not None:
                return exit_code

            time.sleep(0.2)


def job_result_paths(results_dir: Path, job_id: str) -> list[tuple[Path, str]]:
    """Resolve and validate all source paths before starting the archive stream."""
    if not job_id.isascii() or not job_id.isdigit() or int(job_id) < 1:
        raise ValueError("Job ID must be a positive integer")

    manifest_path = results_dir / "jobs" / f"{job_id}.json"
    if not manifest_path.is_file():
        print(
            f"No experiment mapping for job {job_id}; no experiment results downloaded. "
            "The job may predate mapping support or have failed before creating a run.",
            file=sys.stderr,
        )
        return []

    manifest = json.loads(manifest_path.read_text())
    if manifest["job_id"] != job_id:
        raise ValueError("Experiment mapping does not match the requested job")

    paths = [(manifest_path, "job.json")]
    experiments_dir = (results_dir / "experiments").resolve()
    for name in manifest["run_dirs"]:
        relative_path = Path(name)
        if (
            relative_path.is_absolute()
            or ".." in relative_path.parts
            or len(relative_path.parts) != 3
            or relative_path.parts[0] != "experiments"
        ):
            raise ValueError(f"Invalid experiment directory in mapping: {name}")

        run_dir = results_dir / relative_path
        run_dir.resolve().relative_to(experiments_dir)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Experiment directory is missing: {run_dir}")
        paths.append((run_dir, relative_path.as_posix()))
    return paths


def write_results_archive(work_dir: Path, job_id: str, output: BinaryIO) -> None:
    """Archive only this job's registered runs, preserving their directory layout."""
    results_dir = work_dir.expanduser().resolve() / "results"
    paths = job_result_paths(results_dir, job_id)
    with tarfile.open(fileobj=output, mode="w|") as archive:
        for source_path, archive_path in paths:
            archive.add(source_path, arcname=archive_path)


def resolve_log_dir(work_dir: Path, remote_log_dir: str) -> Path:
    log_dir = Path(remote_log_dir).expanduser()
    if not log_dir.is_absolute():
        log_dir = work_dir / log_dir
    return log_dir.resolve()


def resume_job(remote_dir: str, remote_log_dir: str, job_id: str) -> int:
    if not job_id.isascii() or not job_id.isdigit() or int(job_id) < 1:
        raise ValueError("Job ID must be a positive integer")

    log_dir = resolve_log_dir(Path(remote_dir).expanduser(), remote_log_dir)
    print(job_id, flush=True)
    monitor = JobMonitor(job_id)
    log_paths = [log_dir / f"{job_id}.out", log_dir / f"{job_id}.err"]
    return stream_logs(monitor.poll, log_paths)


def main() -> int:
    if sys.argv[1:2] == ["--download-results"]:
        remote_dir, job_id = sys.argv[2:4]
        write_results_archive(Path(remote_dir), job_id, sys.stdout.buffer)
        return 0

    if sys.argv[1:2] == ["--resume"]:
        return resume_job(*sys.argv[2:5])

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

    log_dir = resolve_log_dir(work_dir, remote_log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    if not python_bin:
        python_bin = str(prepare_environment(work_dir))
    elif "/" in python_bin or "\\" in python_bin:
        # Resolving the executable symlink would bypass the chosen virtual environment.
        python_bin = str(Path(python_bin).expanduser().absolute())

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
            return stream_logs(process.poll, log_paths)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        print(
            f"Remote command failed (exit {error.returncode}): {error.cmd}",
            file=sys.stderr,
        )
        sys.exit(error.returncode)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
