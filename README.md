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
./scripts/submit.sh src/main.py --batch slurm/cnn.sbatch --config config.json -- --experiment cnn
```

For an explicit untrained dummy smoke baseline on the same dataset:

```sh
./scripts/submit.sh src/main.py --batch slurm/jed.example.sbatch --config config.json -- --experiment dummy
```

The script creates the remote `.venv`, installs dependencies, and streams output.
Keep the terminal open while it runs. Each submission gets a private working
directory under `<remote-dir>/runs/`; its exact path is recorded as
`<log-dir>/<job-id>.artifacts`. Concurrent jobs therefore have separate output
trees. Uploaded source and the Python environment remain shared.

Logs, the retained `job-id`, and the complete output tree are downloaded into
`results/<job-id>/`. Relative paths are preserved. For CNN training this includes:

```text
results/<job-id>/
  job-id
  <job-id>.out
  <job-id>.err
  results/experiments/cnn/<timestamp>/
    settings.json
    history.json
    splits.csv
    best_cnn.pt
    test/
      predictions.csv
      metrics_summary.csv
      roc_curves.png
      confusion_matrices.png
      metrics_bar_chart.png
```

Other experiments retain their own output structure. Legacy top-level outputs
are also downloaded; root PNG/CSV files and `best_cnn.pt` are additionally copied
to the local workspace as before. Relative output paths now start in the private
job directory. Pass absolute remote paths for existing inputs such as checkpoints;
dataset paths in `config.json` still resolve relative to that uploaded config.

To reconnect or retry a failed download without submitting another job:

```sh
./scripts/submit.sh --resume <job-id>
```

Use the original `--env`, `--remote-dir`, `--log-dir`, and `--results-dir` overrides
if any. Downloads are safe to repeat; a failed SSH transfer is reported and does
not extract its partial archive over a previous download. Logs are retrieved even
if artifact retrieval fails. Jobs submitted before this mapping existed can
still have their logs retrieved, but artifact retrieval reports an error rather
than attributing files from the old shared directory to a job.

Offline regression checks (no Slurm submission), from PowerShell:

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s tests -v
```

Run `./scripts/submit.sh --help` for options.
