"""Job mappings and result downloads without SSH or a Slurm installation."""

import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.common import create_run_dir
from submission_support import bash_executable, shell_path

REPOSITORY = Path(__file__).resolve().parents[1]


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.remote = self.root / "remote work"
        self.remote.mkdir()
        self.previous_directory = Path.cwd()
        os.chdir(self.remote)

    def tearDown(self):
        os.chdir(self.previous_directory)
        self.temporary.cleanup()

    def create_run(self, job_id="314", experiment="cnn"):
        with patch.dict(os.environ, SLURM_JOB_ID=job_id):
            with contextlib.redirect_stdout(io.StringIO()):
                run = create_run_dir(experiment)
        (run / "test").mkdir()
        (run / "test" / "plot.png").write_bytes(b"plot")
        (run / "test" / "metrics.csv").write_text("label,f1\nblood,0.5\n")
        (run / "settings.json").write_text('{"epochs": 5}\n')
        (run / "best_cnn.pt").write_bytes(b"checkpoint")
        return run

    def archive(self, job_id="314"):
        return subprocess.run(
            [
                sys.executable,
                str(REPOSITORY / "scripts" / "remote_submit.py"),
                "--download-results",
                str(self.remote),
                job_id,
            ],
            capture_output=True,
            check=False,
        )

    def test_mapping_records_multiple_runs_and_archive_excludes_other_jobs(self):
        runs = [self.create_run(), self.create_run(experiment="branched_cnn")]
        other = self.create_run(job_id="315")
        (self.remote / "stale.png").write_bytes(b"old result")
        manifest = json.loads(Path("results/jobs/314.json").read_text())
        self.assertEqual(manifest["job_id"], "314")
        self.assertEqual(
            manifest["run_dirs"],
            [run.relative_to("results").as_posix() for run in runs],
        )

        result = self.archive()
        self.assertEqual(result.returncode, 0, result.stderr)
        with tarfile.open(fileobj=io.BytesIO(result.stdout)) as archive:
            self.assertEqual(json.load(archive.extractfile("job.json")), manifest)
            for run in runs:
                relative = run.relative_to("results")
                for name in (
                    "test/plot.png",
                    "test/metrics.csv",
                    "settings.json",
                    "best_cnn.pt",
                ):
                    self.assertEqual(
                        archive.extractfile((relative / name).as_posix()).read(),
                        (run / name).read_bytes(),
                    )
            self.assertNotIn(
                other.relative_to("results").as_posix(), archive.getnames()
            )
            self.assertNotIn("stale.png", archive.getnames())

    def test_local_runs_do_not_create_a_job_mapping(self):
        with patch.dict(os.environ, clear=True):
            with contextlib.redirect_stdout(io.StringIO()):
                run = create_run_dir("cnn")
        self.assertTrue(run.is_dir())
        self.assertFalse(Path("results/jobs").exists())

    def test_job_without_mapping_returns_empty_archive_and_explanation(self):
        self.create_run(job_id="315")
        result = self.archive()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"No experiment mapping for job 314", result.stderr)
        with tarfile.open(fileobj=io.BytesIO(result.stdout)) as archive:
            self.assertEqual(archive.getnames(), [])

    def test_invalid_or_missing_mapped_directory_fails(self):
        run = self.create_run()
        manifest_path = Path("results/jobs/314.json")
        for name in ("../outside", "/tmp/outside", "experiments/cnn/missing"):
            with self.subTest(name=name):
                manifest_path.write_text(
                    json.dumps({"job_id": "314", "run_dirs": [name]})
                )
                result = self.archive()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
        self.assertTrue(run.is_dir())

    def setup_submission(self):
        if not bash_executable():
            self.skipTest("Bash is required (Git Bash on Windows)")
        self.binary_dir = self.root / "bin"
        self.binary_dir.mkdir()
        self.install_command("ssh", "fake_ssh.py")
        self.install_command("sbatch", "fake_sbatch.py")

        self.config = self.root / "ssh.env"
        self.config.write_text(
            "SSH_HOST=fixture\nSSH_USER=fixture\nSSH_PORT=22\n", newline="\n"
        )
        self.logs = self.root / "remote logs"
        self.logs.mkdir()
        (self.logs / "314.out").write_text("training output\n")
        (self.logs / "314.err").write_text("")
        self.destination = self.root / "downloaded results" / "314"
        self.environment = dict(
            os.environ,
            PATH=os.pathsep.join(
                [
                    str(self.binary_dir),
                    str(Path(bash_executable()).parent),
                    os.environ["PATH"],
                ]
            ),
            PYTHONPATH=str(REPOSITORY / "src"),
            FIXTURE_BASH=bash_executable(),
        )
        if os.name == "nt":
            # Windows cannot execute the extensionless fake sbatch directly.
            # Redirect only that process to its Python fixture; other processes
            # still execute the production submission/download code normally.
            shim = self.root / "python fixtures"
            shim.mkdir()
            fixture = REPOSITORY / "tests/fixtures/fake_sbatch.py"
            (shim / "sitecustomize.py").write_text(
                "import subprocess, sys\n"
                "class FixturePopen(subprocess.Popen):\n"
                "    def __init__(self, command, *args, **kwargs):\n"
                "        if command[0] == 'sbatch':\n"
                f"            command = [sys.executable, {str(fixture)!r}, *command[1:]]\n"
                "        super().__init__(command, *args, **kwargs)\n"
                "subprocess.Popen = FixturePopen\n"
            )
            self.environment["PYTHONPATH"] = os.pathsep.join(
                [
                    str(shim),
                    str(REPOSITORY / "src"),
                ]
            )

    def install_command(self, name, fixture):
        source = REPOSITORY / "tests" / "fixtures" / fixture
        executable = self.binary_dir / name
        python = shlex.quote(shell_path(sys.executable))
        fixture_path = shlex.quote(str(source))
        # An SSH command is one opaque argument, not a Windows filesystem path.
        conversion = "MSYS2_ARG_CONV_EXCL='*' " if name == "ssh" else ""
        executable.write_text(
            f'#!/usr/bin/env bash\n{conversion}exec {python} {fixture_path} "$@"\n',
            newline="\n",
        )
        executable.chmod(0o755)

    def run_submission(self, *arguments, job_status=0, use_config_paths=False):
        command = [
            bash_executable(),
            shell_path(REPOSITORY / "scripts" / "submit.sh"),
            *[
                shell_path(argument) if Path(argument).exists() else argument
                for argument in arguments
            ],
            "--env",
            shell_path(self.config),
            "--results-dir",
            shell_path(self.destination.parent),
            "--python",
            shell_path(sys.executable),
        ]
        if not use_config_paths:
            command.extend(
                [
                    "--remote-dir",
                    shell_path(self.remote),
                    "--log-dir",
                    shell_path(self.logs),
                ]
            )
        return subprocess.run(
            command,
            env=dict(self.environment, FIXTURE_JOB_STATUS=str(job_status)),
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_successful_setup_logs_are_saved_without_being_displayed(self):
        self.create_run()
        self.setup_submission()
        message = "Installing environment dependencies"
        self.environment["FIXTURE_SETUP_LOG"] = message
        result = self.run_submission("--resume", "314")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn(message, result.stdout + result.stderr)
        self.assertEqual((self.destination / "resume.log").read_text(), message + "\n")

    def test_resume_uses_configured_paths_and_command_line_overrides(self):
        self.create_run()
        self.setup_submission()
        with self.config.open("a", newline="\n") as config:
            config.write(f"REMOTE_DIR={shlex.quote(shell_path(self.remote))}\n")
            config.write(f"REMOTE_LOG_DIR={shlex.quote(shell_path(self.logs))}\n")

        result = self.run_submission("--resume", "314", use_config_paths=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.destination / "job.json").is_file())

        with self.config.open("a", newline="\n") as config:
            config.write("REMOTE_DIR=/unused\nREMOTE_LOG_DIR=/unused\n")
        result = self.run_submission("--resume", "314")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_cancel_sends_only_job_id_and_propagates_failure(self):
        self.setup_submission()
        cancelled_job = self.root / "cancelled_job"
        scancel = self.binary_dir / "scancel"
        scancel.write_text(
            "#!/usr/bin/env bash\n"
            f"printf '%s\\n' \"$@\" > {shlex.quote(shell_path(cancelled_job))}\n"
            'exit "${FIXTURE_JOB_STATUS:-0}"\n',
            newline="\n",
        )
        scancel.chmod(0o755)

        for status in (0, 1):
            with self.subTest(status=status):
                result = self.run_submission("--cancel", "314", job_status=status)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual(cancelled_job.read_text(), "314\n")
                self.assertEqual("Cancellation requested" in result.stdout, status == 0)
        self.assertFalse(self.destination.exists())

    def test_cancel_rejects_invalid_ids_and_conflicting_actions(self):
        self.setup_submission()
        for arguments in (
            ("--cancel", "0"),
            ("--cancel", "--all"),
            ("--cancel", "314; echo unexpected"),
            ("--cancel", "314", "--resume", "314"),
            ("--cancel", "314", "--batch", "anything.sbatch"),
        ):
            with self.subTest(arguments=arguments):
                result = self.run_submission(*arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Cancellation requested", result.stdout)

    def test_resume_downloads_results_and_can_repeat_after_job_failure(self):
        run = self.create_run()
        self.setup_submission()
        for status in (1, 0):
            with self.subTest(job_status=status):
                result = self.run_submission("--resume", "314", job_status=status)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual(
                    (self.destination / "314.out").read_text(), "training output\n"
                )
                manifest = json.loads((self.destination / "job.json").read_text())
                downloaded = self.destination / manifest["run_dirs"][0]
                self.assertEqual(
                    (downloaded / "best_cnn.pt").read_bytes(), b"checkpoint"
                )
                self.assertEqual((downloaded / "test/plot.png").read_bytes(), b"plot")
        self.assertFalse((self.remote / "best_cnn.pt").exists())
        self.assertTrue(run.is_dir())

    def test_download_failure_is_not_reported_as_success(self):
        self.create_run()
        Path("results/jobs/314.json").write_text(
            json.dumps({"job_id": "314", "run_dirs": ["experiments/cnn/missing"]})
        )
        self.setup_submission()
        result = self.run_submission("--resume", "314")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Experiment result download failed", result.stderr)
        self.assertTrue((self.destination / "314.out").is_file())

    def test_submission_downloads_the_registered_run(self):
        self.setup_submission()
        with self.config.open("a", newline="\n") as config:
            config.write(f"REMOTE_DIR={shlex.quote(shell_path(self.remote))}\n")
        source = self.root / "source"
        source.mkdir()
        entry = source / "experiment.py"
        entry.write_text(
            "from experiments.common import create_run_dir\n"
            "output = create_run_dir('fixture')\n"
            "(output / 'report.html').write_text('experiment report')\n"
        )
        batch = self.root / "fixture.sbatch"
        batch.write_text('#!/usr/bin/env bash\nexec "$@"\n', newline="\n")
        result = self.run_submission(
            str(entry), "--batch", str(batch), use_config_paths=True
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.remote / "logs" / "314.out").is_file())
        manifest = json.loads((self.destination / "job.json").read_text())
        self.assertEqual(manifest["job_id"], "314")
        downloaded = self.destination / manifest["run_dirs"][0]
        self.assertEqual((downloaded / "report.html").read_text(), "experiment report")
        self.assertIn("Experiment results:", (self.destination / "314.out").read_text())


if __name__ == "__main__":
    unittest.main()
