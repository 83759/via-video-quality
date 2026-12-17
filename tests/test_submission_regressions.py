"""Retain local transfer/reconnect coverage with the shared job manifests."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.common import create_run_dir
from submission_support import bash_executable, file_hashes, shell_path

REPO = Path(__file__).resolve().parents[1]


@unittest.skipUnless(bash_executable(), "Bash is required (Git Bash on Windows)")
class SubmissionRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.local = self.root / "local workspace"
        self.remote_home = self.root / "remote home"
        self.work = self.remote_home / "remote work"
        self.logs = self.work / "custom logs"
        self.logs.mkdir(parents=True)
        self.local.mkdir()
        self.outputs = {}
        previous_directory = Path.cwd()
        try:
            os.chdir(self.work)
            for job_id in ("101", "202"):
                with patch.dict(os.environ, SLURM_JOB_ID=job_id):
                    with contextlib.redirect_stdout(io.StringIO()):
                        bundle = create_run_dir("cnn").resolve()
                for name in (
                    "settings.json",
                    "history.json",
                    "splits.csv",
                    "best_cnn.pt",
                    "test/predictions.csv",
                    "test/metrics_summary.csv",
                    "test/roc_curves.png",
                    "test/confusion_matrices.png",
                    "test/metrics_bar_chart.png",
                ):
                    path = bundle / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(f"job {job_id}: {name}\n".encode())
                self.outputs[job_id] = bundle
                for suffix in ("out", "err"):
                    (self.logs / f"{job_id}.{suffix}").write_text(
                        f"job {job_id} {suffix}\n"
                    )
        finally:
            os.chdir(previous_directory)
        (self.work / "best_cnn.pt").write_bytes(b"unowned shared checkpoint")
        for job_id in self.outputs:
            self.make_archive(job_id)
        (self.local / "main.py").write_text("# offline upload fixture\n")
        (self.local / "cnn.sbatch").write_text("# offline batch fixture\n")
        (self.local / "config.json").write_text('{"sentinel": "private fixture"}\n')
        (self.local / "connection.env").write_text(
            "SSH_HOST=offline\nSSH_USER=test\nSSH_PORT=22\n", newline="\n"
        )
        self.harness = self.root / "offline.sh"
        self.harness.write_text(
            r"""#!/usr/bin/env bash
set -euo pipefail
ssh() {
    local command="${!#}"
    if [[ $command == *' --download-results '* ]]; then
        cat > /dev/null
        if [[ ${TEST_ARTIFACT_FAILURE:-0} == 1 ]]; then
            cat "$TEST_ARCHIVE_B"
            printf 'Simulated interrupted artifact transfer\n' >&2
            return 23
        fi
        cat "$TEST_ARCHIVE_WARNING" >&2
        cat "$TEST_ARCHIVE_A"
        return 0
    fi
    if [[ $command == *' - --resume '* || $command == 'python3 - '* ]]; then
        cat > /dev/null
        if [[ ${TEST_MONITOR_FAILURE:-0} == 1 ]]; then
            printf 'Simulated monitoring disconnect\n' >&2
            return 17
        fi
        printf '101\n'
        return 0
    fi
    if [[ $command == *'tar'*'-xf'* ]]; then
        if [[ ${TEST_UPLOAD_WARNING:-0} == 1 ]]; then
            printf 'sacctmgr: error: slurm_persist_conn_open: No response to persist_init\n' >&2
        fi
        if [[ ${TEST_SOURCE_UPLOAD_FAILURE:-0} == 1 ]]; then
            cat > /dev/null
            return 31
        fi
        if [[ ${TEST_ARCHIVE_FAILURE:-0} == 1 ]]; then
            cat > /dev/null
            return 0
        fi
    fi
    if [[ $command == *'cat'*'cnn.sbatch'* && ${TEST_FILE_UPLOAD_FAILURE:-0} == 1 ]]; then
        cat > /dev/null
        return 33
    fi
    if [[ $command == 'tar -C '* && ${TEST_LOG_FAILURE:-0} == 1 ]]; then
        printf 'Simulated log transfer failure\n' >&2
        return 24
    fi
    (cd -- "$TEST_REMOTE_HOME" && bash -c "$command")
}
tar() {
    if [[ ${TEST_ARCHIVE_FAILURE:-0} == 1 && " $* " == *' --no-xattrs '* ]]; then
        cat > /dev/null
        return 32
    fi
    command tar "$@"
}
export -f ssh tar
exec bash "$TEST_SUBMIT_SCRIPT" "$@"
""",
            encoding="utf-8",
            newline="\n",
        )

    def make_archive(self, job_id):
        result = subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts/remote_submit.py"),
                "--download-results",
                str(self.work),
                job_id,
            ],
            capture_output=True,
            check=True,
        )
        (self.root / f"{job_id}.tar").write_bytes(result.stdout)
        (self.root / f"{job_id}.warning").write_bytes(result.stderr)

    def retrieve(self, *, resume=True, batch_script="cnn.sbatch", **overrides):
        environment = dict(os.environ)
        environment.update(
            TEST_REMOTE_HOME=shell_path(self.remote_home),
            TEST_ARCHIVE_A=shell_path(self.root / "101.tar"),
            TEST_ARCHIVE_B=shell_path(self.root / "202.tar"),
            TEST_ARCHIVE_WARNING=shell_path(self.root / "101.warning"),
            TEST_SUBMIT_SCRIPT=shell_path(REPO / "scripts/submit.sh"),
        )
        environment.update(overrides)
        arguments = (
            ["--resume", "101"]
            if resume
            else ["main.py", "--batch", batch_script, "--config", "config.json"]
        )
        return subprocess.run(
            [
                bash_executable(),
                shell_path(self.harness),
                *arguments,
                "--env",
                "connection.env",
                "--remote-dir",
                "remote work",
                "--log-dir",
                "custom logs",
                "--results-dir",
                "downloaded results",
            ],
            cwd=self.local,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )

    @property
    def destination(self):
        return self.local / "downloaded results" / "101"

    def assert_job_a_complete(self):
        relative = self.outputs["101"].relative_to(self.work / "results")
        downloaded = self.destination / relative
        self.assertEqual(file_hashes(downloaded), file_hashes(self.outputs["101"]))
        self.assertEqual(
            file_hashes(self.destination / "experiments"),
            {
                f"cnn/{self.outputs['101'].name}/{name}": digest
                for name, digest in file_hashes(self.outputs["101"]).items()
            },
        )
        self.assertFalse(
            (
                self.destination
                / self.outputs["202"].relative_to(self.work / "results")
            ).exists()
        )
        self.assertEqual((self.destination / "job-id").read_text(), "101\n")
        self.assertTrue((self.destination / "job.json").is_file())
        for suffix in ("out", "err"):
            self.assertEqual(
                (self.destination / f"101.{suffix}").read_bytes(),
                (self.logs / f"101.{suffix}").read_bytes(),
            )
        self.assertFalse((self.destination / "best_cnn.pt").exists())
        self.assertFalse((self.local / "best_cnn.pt").exists())
        self.assertFalse(list(self.destination.glob(".download.*")))

    def test_submission_and_repeated_reconnect_recover_only_job_a_with_matching_hashes(
        self,
    ):
        for resume in (False, True, True):
            result = self.retrieve(resume=resume)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assert_job_a_complete()

    def test_failed_artifact_transfer_keeps_previous_bundle_and_retry_recovers(self):
        self.assertEqual(self.retrieve().returncode, 0)
        before = file_hashes(self.destination)
        result = self.retrieve(TEST_ARTIFACT_FAILURE="1")
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertIn("Experiment result download failed", result.stderr)
        self.assertIn("--resume 101", result.stderr)
        self.assertEqual(file_hashes(self.destination), before)
        self.assert_job_a_complete()
        self.assertEqual(self.retrieve().returncode, 0)
        self.assert_job_a_complete()

    def test_log_failure_is_visible_and_does_not_prevent_artifact_recovery(self):
        result = self.retrieve(TEST_LOG_FAILURE="1")
        self.assertEqual(result.returncode, 24, result.stderr)
        self.assertIn("Log download failed", result.stderr)
        relative = self.outputs["101"].relative_to(self.work / "results")
        self.assertEqual(
            file_hashes(self.destination / relative), file_hashes(self.outputs["101"])
        )
        self.assertEqual(self.retrieve().returncode, 0)
        self.assert_job_a_complete()

    def test_reconnect_disconnect_keeps_known_job_id_and_recovers_outputs(self):
        result = self.retrieve(TEST_MONITOR_FAILURE="1")
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertIn("Simulated monitoring disconnect", result.stderr)
        self.assert_job_a_complete()

    def test_submission_failure_without_job_id_reports_remote_diagnostics(self):
        result = self.retrieve(resume=False, TEST_MONITOR_FAILURE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Simulated monitoring disconnect", result.stderr)
        self.assertIn("Remote connection did not return a job ID", result.stderr)
        self.assertNotIn("private fixture", result.stdout + result.stderr)
        self.assertFalse(self.destination.exists())

    def test_job_without_mapping_keeps_logs_and_reports_no_experiment_results(self):
        (self.work / "results/jobs/101.json").unlink()
        self.make_archive("101")
        result = self.retrieve()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("No experiment mapping for job 101", result.stderr)
        self.assertTrue((self.destination / "101.out").is_file())
        self.assertEqual((self.destination / "job-id").read_text(), "101\n")
        self.assertFalse((self.destination / "experiments").exists())

    def test_source_ssh_failure_reports_both_pipeline_statuses_without_submitting(self):
        result = self.retrieve(resume=False, TEST_SOURCE_UPLOAD_FAILURE="1")
        self.assertEqual(result.returncode, 31, result.stderr)
        self.assertIn("archive exit 0, SSH exit 31", result.stderr)
        self.assertNotIn("Preparing environment", result.stdout)
        self.assertNotIn("private fixture", result.stdout + result.stderr)

    def test_source_archive_failure_reports_producer_status_without_submitting(self):
        result = self.retrieve(resume=False, TEST_ARCHIVE_FAILURE="1")
        self.assertEqual(result.returncode, 32, result.stderr)
        self.assertIn("archive exit 32, SSH exit 0", result.stderr)
        self.assertNotIn("Preparing environment", result.stdout)

    def test_individual_file_upload_failure_names_the_step_and_exit(self):
        result = self.retrieve(resume=False, TEST_FILE_UPLOAD_FAILURE="1")
        self.assertEqual(result.returncode, 33, result.stderr)
        self.assertIn("Upload failed for cnn.sbatch (exit 33)", result.stderr)
        self.assertNotIn("Preparing environment", result.stdout)
        self.assertNotIn("private fixture", result.stdout + result.stderr)

    def test_accounting_warning_with_successful_upload_does_not_stop_submission(self):
        result = self.retrieve(resume=False, TEST_UPLOAD_WARNING="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("sacctmgr: error:", result.stderr)
        self.assertIn("Preparing environment and submitting job", result.stdout)
        self.assert_job_a_complete()

    def test_real_dummy_batch_upload_preserves_lf_working_tree_bytes(self):
        batch = REPO / "slurm/jed.sbatch"
        before = batch.read_bytes()
        self.assertNotIn(b"\r", before)
        result = self.retrieve(resume=False, batch_script=shell_path(batch))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.work / batch.name).read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
