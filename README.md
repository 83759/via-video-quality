# via-video-quality

Copy the configuration templates.

```sh
cp .env.example .env
cp config.example.json config.json
```

In `.env`, set `SSH_HOST=jed.hpc.epfl.ch` and set `SSH_USER` to your GASPAR
username. Set `SSH_KEY` if you use a specific private key.

In `config.json`, set `dataset.root` to the dataset directory on SCITAS. Both
config files are ignored by Git. Relative dataset paths start in the run
configuration file's directory.

Submit `main.py` to Jed's academic partition.

```sh
./scripts/submit.sh src/main.py --batch slurm/jed.sbatch --config config.json
```

The command waits while the job is queued, shows its output and errors live
while it runs, then downloads its logs to `results/<job-id>/`.
Open `<job-id>.out` for output and `<job-id>.err` for
errors. Failed runs also download their logs and return the job's exit code.
Scheduler diagnostics are saved alongside them in `submission.log`.

The job runs in `/scratch/<SSH_USER>/via-video-quality`. Remote logs are kept
in `/home/<SSH_USER>/via-video-quality/logs`.

The submit script uploads the run configuration. The dataset must already be
available on SCITAS.

Keep the terminal open while waiting.
Run `./scripts/submit.sh --help` for options.
