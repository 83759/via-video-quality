# via-video-quality

Copy the configuration templates.

```sh
cp .env.example .env
cp config.example.json config.json
```

Set your SCITAS SSH details in `.env` and the dataset directory in
`config.json`. Both files are ignored by Git.

Run these submission commands in Bash (Git Bash on Windows). Set `dataset.root`
to a dataset path accessible on Jed. Submit the CNN experiment:

```sh
./scripts/submit.sh src/main.py --batch slurm/jed.sbatch --config config.json -- --experiment cnn
```

For an explicit untrained dummy smoke baseline on the same dataset:

```sh
./scripts/submit.sh src/main.py --batch slurm/jed.sbatch --config config.json -- --experiment dummy
```

The script creates the remote `.venv`, installs dependencies, and streams output.
Keep the terminal open while it runs. Each experiment registers its exact run
directory in `results/jobs/<job-id>.json` using `SLURM_JOB_ID`. One job can
register multiple runs. Submission and reconnect download only those registered
directories; timestamp ordering is never used to select a job's outputs.
The remote working directory, uploaded source, and Python environment are shared.

`slurm/jed.sbatch` requests CPU resources on Jed; `slurm/izar.sbatch` requests
one GPU on Izar. Set `REMOTE_DIR` and `REMOTE_LOG_DIR` in the selected env file,
or override them with `--remote-dir` and `--log-dir`. Defaults are
`via-video-quality` under the remote home and `logs` under that working directory.
To retrieve an older job, use its original remote directories.

Logs, the retained `job-id`, and the complete output tree are downloaded into
`results/<job-id>/`. Relative paths are preserved. For CNN training this includes:

```text
results/<job-id>/
  job-id
  <job-id>.out
  <job-id>.err
  job.json
  experiments/cnn/<timestamp>/
    settings.json
    history.json
    splits.csv
    thresholds.json
    best_cnn.pt
    test/
      predictions.csv
      metrics_summary.csv
      roc_curves.png
      confusion_matrices.png
      metrics_bar_chart.png
```

Other experiments retain their own output structure inside their registered run.
Files outside registered runs are not attributed to a job or copied into the
repository root. Dataset paths in `config.json` resolve relative to that uploaded
config.

To reconnect or retry a failed download without submitting another job:

```sh
./scripts/submit.sh --resume <job-id>
```

To cancel a job, select the same cluster env file used for submission:

```sh
./scripts/submit.sh --cancel <job-id> --env .env
```

Cancellation does not download results; use resume afterward for partial
outputs. Resume monitors and retrieves a job; it does not resume model training.

Use the original `--env`, `--remote-dir`, `--log-dir`, and `--results-dir` overrides
if any. Downloads are safe to repeat; a failed SSH transfer is reported and does
not extract its partial archive over a previous download. Logs are retrieved even
if artifact retrieval fails. Jobs submitted before this mapping existed can
still have their logs retrieved; a warning explains that no experiment results
were downloaded rather than attributing files from the shared directory to a job.

If execution stops after `Uploading files...`, the script identifies the failed
source archive or individual file upload and reports its exit code before any
submission is attempted. SSH startup warnings alone do not identify the cause;
keep the upload-step diagnostic with the warning when investigating a failure.
Successful setup diagnostics are saved in `submission.log` or `resume.log`
inside the job destination. Failed connections also print their diagnostics,
including failures that return no job ID.
Shell and batch files are checked out with LF endings through `.gitattributes`,
as required by Slurm batch scripts.

Offline regression checks (no Slurm submission), from PowerShell:

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s tests -v
```

Run `./scripts/submit.sh --help` for options.
