# via-video-quality

Copy the configuration templates.

```sh
cp .env.example .env
cp config.example.json config.json
```

Set your SCITAS SSH details in `.env` and the dataset directory in
`config.json`. Both files are ignored by Git.

Submit the example method to Jed.

```sh
./scripts/submit.sh src/main.py --batch slurm/jed.sbatch --config config.json
```

The script creates the remote `.venv`, installs dependencies, streams output,
and saves logs in `results/<job-id>/`. Keep the terminal open while it runs.

See [the dummy method](src/methods/dummy/method.py) for a runnable example of
dataset loading, preprocessing, batching, and a model forward pass.

Run `./scripts/submit.sh --help` for options.
