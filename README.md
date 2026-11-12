# via-video-quality

Copy the SSH configuration template.

```sh
cp .env.example .env
```

In `.env`, set `SSH_HOST=jed.hpc.epfl.ch` and set `SSH_USER` to your GASPAR
username. Set `SSH_KEY` if you use a specific private key.

Submit `main.py` to Jed's academic partition.

```sh
./scripts/submit.sh src/main.py --batch slurm/jed.sbatch
```

The command waits while the job is queued and running, then downloads its logs
to `results/<job-id>/`. Open `<job-id>.out` for output and `<job-id>.err` for
errors. Failed runs also download their logs and return the job's exit code.
Scheduler diagnostics are saved alongside them in `submission.log`.

The job runs in `/scratch/<SSH_USER>/via-video-quality`. Remote logs are kept
in `/home/<SSH_USER>/via-video-quality/logs`.

To select another Python file or local results directory, run the script directly.

```sh
./scripts/submit.sh src/main.py --batch slurm/jed.sbatch --results-dir results
```

Keep the terminal open while waiting.
Run `./scripts/submit.sh --help` for options.
