# via-video-quality

Copy the SSH configuration template.

```sh
cp .env.example .env
```

In `.env`, set `SSH_HOST=jed.hpc.epfl.ch` and set `SSH_USER` to your GASPAR
username. Set `SSH_KEY` if you use a specific private key.

Submit `main.py` to Jed's academic partition.

```sh
./submit.sh main.py --batch slurm/jed.sbatch
```

The job runs in `/scratch/<SSH_USER>/via-video-quality`. Slurm writes
`<job-id>.out` and `<job-id>.err` to `/home/<SSH_USER>/via-video-quality/logs`
when the job starts. The submission command prints how to check the job and
read its logs.

Run `./submit.sh --help` for options.
