"""Regression checks for local and downloaded cross-validation runs."""

import json
import tempfile
import unittest
from pathlib import Path

from report.scripts.build_manifest import all_runs, runs


class ReportRunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.results = Path(temporary.name)

    def make_run(self, parent, timestamp):
        run = parent / "experiments" / "model_comparison" / timestamp
        run.mkdir(parents=True)
        (run / "settings.json").write_text(json.dumps({"split": "fold1"}))
        return run

    def test_local_runs_are_sorted_by_timestamp(self):
        latest = self.make_run(self.results, "002")
        first = self.make_run(self.results, "001")
        found = all_runs(self.results, "model_comparison")
        self.assertEqual(found[("fold1", False)], [first, latest])

    def test_local_runs_do_not_override_downloaded_jobs(self):
        self.make_run(self.results, "003")
        latest = self.make_run(self.results / "123", "002")
        self.make_run(self.results / "124", "001")
        self.assertEqual(
            runs(self.results, "model_comparison"), {("fold1", False): latest}
        )
