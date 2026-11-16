"""Offline submission/retrieval checks; SSH and Slurm never contact a cluster."""

import hashlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


REPO = Path(__file__).resolve().parents[1]


def bash_executable():
    if os.name == "nt":
        git = shutil.which("git")
        if git:
            candidate = Path(git).resolve().parents[1] / "bin" / "bash.exe"
            if candidate.is_file():
                return str(candidate)
        return None
    return shutil.which("bash")


def file_hashes(root):
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


class RemoteSubmissionTests(unittest.TestCase):
    def test_each_job_gets_a_private_cwd_and_exact_persistent_mapping(self):
        spec = importlib.util.spec_from_file_location(
            "remote_submit", REPO / "scripts" / "remote_submit.py"
        )
        remote = importlib.util.module_from_spec(spec)
        # fcntl is used only by Linux environment installation, mocked here.
        with patch.dict(sys.modules, {"fcntl": types.ModuleType("fcntl")}):
            spec.loader.exec_module(remote)

        previous_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary).resolve()
            run_dirs = []
            try:
                for job_id in ("101", "202"):
                    process = MagicMock()
                    process.stdout.readline.return_value = f"{job_id};jed\n".encode()
                    process.poll.return_value = 0
                    process.__enter__.return_value = process
                    arguments = [
                        "remote_submit.py", str(work), "custom logs", "",
                        "main.py", "cnn.sbatch", "config.json",
                        "--experiment", "cnn",
                    ]
                    stdout = types.SimpleNamespace(buffer=io.BytesIO())
                    with (
                        patch.object(sys, "argv", arguments),
                        patch.object(sys, "stdout", stdout),
                        patch.object(
                            remote, "prepare_environment",
                            return_value=work / ".venv/bin/python",
                        ),
                        patch.object(
                            remote.subprocess, "Popen", return_value=process
                        ) as popen,
                        patch.object(remote, "stream_logs", return_value=0),
                    ):
                        self.assertEqual(remote.main(), 0)
                    command = popen.call_args.args[0]
                    run_dir = Path(next(
                        arg.split("=", 1)[1]
                        for arg in command if arg.startswith("--chdir=")
                    ))
                    run_dirs.append(run_dir)
                    self.assertTrue(run_dir.is_dir())
                    self.assertEqual(run_dir.parent, work / "runs")
                    self.assertEqual(
                        (work / "custom logs" / f"{job_id}.artifacts")
                        .read_text().strip(),
                        str(run_dir),
                    )
                    self.assertEqual(
                        stdout.buffer.getvalue(), f"{job_id};jed\n".encode()
                    )
                    self.assertIn(str(work / "main.py"), command)
                    self.assertIn(str(work / "config.json"), command)
                    self.assertEqual(command[-2:], ["--experiment", "cnn"])
                self.assertNotEqual(run_dirs[0], run_dirs[1])
            finally:
                os.chdir(previous_cwd)


@unittest.skipUnless(bash_executable(), "Bash is required (Git Bash on Windows)")
class ArtifactRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.local = self.root / "local workspace"
        self.remote_home = self.root / "remote home"
        self.work = self.remote_home / "remote work"
        self.logs = self.work / "custom logs"
        self.logs.mkdir(parents=True)
        self.local.mkdir()
        self.bash = bash_executable()
        self.outputs = {}
        jobs = (("101", "20000101T000000Z"), ("202", "20990101T000000Z"))
        for job_id, timestamp in jobs:
            output = self.work / "runs" / f"job-{job_id}"
            bundle = output / "results" / "experiments" / "cnn" / timestamp
            for name in (
                "settings.json", "history.json", "splits.csv", "best_cnn.pt",
                "test/predictions.csv", "test/metrics_summary.csv",
                "test/roc_curves.png", "test/confusion_matrices.png",
                "test/metrics_bar_chart.png",
            ):
                path = bundle / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"job {job_id}: {name}\n".encode())
            for name in ("legacy.png", "legacy.csv", "best_cnn.pt"):
                (output / name).write_bytes(f"legacy job {job_id}: {name}\n".encode())
            self.outputs[job_id] = output
            (self.logs / f"{job_id}.artifacts").write_text(
                self.shell_path(output) + "\n", newline="\n"
            )
            for suffix in ("out", "err"):
                (self.logs / f"{job_id}.{suffix}").write_text(f"job {job_id} {suffix}\n")

        # A decoy in the old shared location must never be collected.
        (self.work / "best_cnn.pt").write_bytes(b"unowned shared checkpoint")
        (self.local / "main.py").write_text("# offline upload fixture\n")
        (self.local / "cnn.sbatch").write_text("# offline batch fixture\n")
        (self.local / "config.json").write_text("{}\n")
        (self.local / "connection.env").write_text(
            "SSH_HOST=offline\nSSH_USER=test\nSSH_PORT=22\n"
        )
        self.harness = self.root / "offline.sh"
        self.harness.write_text(
            r'''#!/usr/bin/env bash
set -euo pipefail
ssh() {
    local command="${!#}"
    if [[ $command == 'python3 - '* ]]; then
        cat > /dev/null
        if [[ ${TEST_MONITOR_FAILURE:-0} == 1 ]]; then
            printf 'Simulated monitoring disconnect\n' >&2
            return 17
        fi
        printf '%s\n' "$TEST_JOB_ID"
        return 0
    fi
    if [[ $command == *'.artifacts'* && ${TEST_ARTIFACT_FAILURE:-0} == 1 ]]; then
        # Even a valid archive must not be installed when SSH reports failure.
        tar -C "$TEST_OTHER_OUTPUT" -cf - .
        printf 'Simulated interrupted artifact transfer\n' >&2
        return 23
    fi
    if [[ $command == 'tar -C '* && ${TEST_LOG_FAILURE:-0} == 1 ]]; then
        printf 'Simulated log transfer failure\n' >&2
        return 24
    fi
    (cd -- "$TEST_REMOTE_HOME" && bash -c "$command")
}
export -f ssh
exec bash "$TEST_SUBMIT_SCRIPT" "$@"
''',
            encoding="utf-8", newline="\n",
        )

    def shell_path(self, path):
        if os.name != "nt":
            return str(path)
        return subprocess.check_output(
            [self.bash, "-c", 'cygpath -u "$1"', "--", str(path)], text=True
        ).strip()

    def retrieve(self, *, resume=True, **overrides):
        environment = dict(os.environ)
        environment.update(
            TEST_JOB_ID="101",
            TEST_REMOTE_HOME=self.shell_path(self.remote_home),
            TEST_OTHER_OUTPUT=self.shell_path(self.outputs["202"]),
            TEST_SUBMIT_SCRIPT=self.shell_path(REPO / "scripts/submit.sh"),
        )
        environment.update(overrides)
        arguments = ["--resume", "101"] if resume else [
            "main.py", "--batch", "cnn.sbatch", "--config", "config.json"
        ]
        return subprocess.run(
            [self.bash, self.shell_path(self.harness), *arguments,
             "--env", "connection.env", "--remote-dir", "remote work",
             "--log-dir", "custom logs", "--results-dir", "downloaded results"],
            cwd=self.local, env=environment, capture_output=True, text=True, timeout=60,
        )

    @property
    def destination(self):
        return self.local / "downloaded results" / "101"

    def assert_job_a_complete(self):
        expected = file_hashes(self.outputs["101"])
        actual = file_hashes(self.destination)
        for name, digest in expected.items():
            self.assertEqual(actual.get(name), digest, name)
        self.assertEqual(
            {name for name in actual if name.startswith("results/")},
            {name for name in expected if name.startswith("results/")},
        )
        self.assertEqual((self.destination / "job-id").read_text(), "101\n")
        for suffix in ("out", "err"):
            self.assertEqual(
                (self.destination / f"101.{suffix}").read_bytes(),
                (self.logs / f"101.{suffix}").read_bytes(),
            )
        for name in ("legacy.png", "legacy.csv", "best_cnn.pt"):
            self.assertEqual(
                (self.local / name).read_bytes(),
                (self.outputs["101"] / name).read_bytes(),
            )
        self.assertFalse(list(self.destination.glob(".download.*")))

    def test_submission_and_repeated_reconnect_recover_only_job_a_with_matching_hashes(self):
        for resume in (False, True, True):
            result = self.retrieve(resume=resume)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assert_job_a_complete()

    def test_failed_artifact_transfer_keeps_previous_bundle_and_retry_recovers(self):
        self.assertEqual(self.retrieve().returncode, 0)
        before = file_hashes(self.destination)
        result = self.retrieve(TEST_ARTIFACT_FAILURE="1")
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertIn("Artifact download failed for job 101", result.stderr)
        self.assertIn("--resume 101", result.stderr)
        self.assertEqual(file_hashes(self.destination), before)
        self.assert_job_a_complete()
        self.assertEqual(self.retrieve().returncode, 0)
        self.assert_job_a_complete()

    def test_log_failure_is_visible_and_does_not_prevent_artifact_recovery(self):
        result = self.retrieve(TEST_LOG_FAILURE="1")
        self.assertEqual(result.returncode, 24, result.stderr)
        self.assertIn("Log download failed for job 101", result.stderr)
        for name, digest in file_hashes(self.outputs["101"]).items():
            self.assertEqual(file_hashes(self.destination).get(name), digest)
        self.assertEqual(self.retrieve().returncode, 0)
        self.assert_job_a_complete()

    def test_reconnect_disconnect_keeps_known_job_id_and_recovers_outputs(self):
        result = self.retrieve(TEST_MONITOR_FAILURE="1")
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertIn("Simulated monitoring disconnect", result.stderr)
        self.assert_job_a_complete()

    def test_legacy_job_without_mapping_keeps_logs_and_rejects_unowned_outputs(self):
        (self.logs / "101.artifacts").unlink()
        result = self.retrieve()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No artifact mapping for job 101", result.stderr)
        self.assertTrue((self.destination / "101.out").is_file())
        self.assertEqual((self.destination / "job-id").read_text(), "101\n")
        self.assertFalse((self.destination / "results").exists())
        self.assertFalse((self.destination / "best_cnn.pt").exists())


if __name__ == "__main__":
    unittest.main()
