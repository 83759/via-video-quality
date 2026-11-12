#!/usr/bin/env bash
# SSH settings come from .env; workload settings are command-line arguments.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: ./scripts/submit.sh SCRIPT.py --batch FILE.sbatch
       [--remote-dir DIR] [--log-dir DIR] [--results-dir DIR]
       [--config FILE] [--python EXECUTABLE] [--env FILE] [-- sbatch options...]

Submits the job, waits until it finishes, and downloads its output and error logs.
--config uploads a run configuration and passes its path to the Python script.
Local script and batch paths are relative to your current directory.
Remote working paths are relative to the remote home, or absolute.
Log paths are relative to the remote working directory, or absolute.
Default working directory: /scratch/$SSH_USER/via-video-quality
Default log directory: /home/$SSH_USER/via-video-quality/logs
Default local destination: results/<job-id>/
--python defaults to python3. Only SSH settings are read from .env.
USAGE
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
config_file="$script_dir/../.env"
local_script=
batch_script=
run_config=
remote_dir=
remote_log_dir=
results_dir=results
python_bin=python3
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        --env|--batch|--config|--remote-dir|--log-dir|--results-dir|--python)
            if [[ $# -lt 2 || -z $2 ]]; then
                printf 'Missing value for %s\n' "$1" >&2
                exit 1
            fi
            case "$1" in
                --env) config_file="$2" ;;
                --batch) batch_script="$2" ;;
                --config) run_config="$2" ;;
                --remote-dir) remote_dir="$2" ;;
                --log-dir) remote_log_dir="$2" ;;
                --results-dir) results_dir="$2" ;;
                --python) python_bin="$2" ;;
            esac
            shift 2
            ;;
        -*) printf 'Unknown option: %s. Put sbatch options after --.\n' "$1" >&2; exit 1 ;;
        *)
            if [[ -n $local_script ]]; then usage >&2; exit 1; fi
            local_script="$1"
            shift
            ;;
    esac
done
if [[ -z $local_script || -z $batch_script ]]; then
    usage >&2
    exit 1
fi

if [[ ! -f $config_file ]]; then
    printf 'Config not found: %s\nCopy .env.example to .env and fill in your settings.\n' "$config_file" >&2
    exit 1
fi
config_dir="$(cd -- "$(dirname -- "$config_file")" && pwd)"
# The config is a trusted Bash file, so quoted values and $HOME work.
source "$config_file"

for name in SSH_HOST SSH_USER SSH_PORT; do
    if [[ -z ${!name:-} ]]; then
        printf 'Missing setting in %s: %s\n' "$config_file" "$name" >&2
        exit 1
    fi
done

remote_dir="${remote_dir:-/scratch/$SSH_USER/via-video-quality}"
remote_log_dir="${remote_log_dir:-/home/$SSH_USER/via-video-quality/logs}"

upload_files=("$local_script" "$batch_script")
run_config_name=
if [[ -n $run_config ]]; then
    upload_files+=("$run_config")
    run_config_name="$(basename -- "$run_config")"
fi
for file in "${upload_files[@]}"; do
    if [[ ! -f $file ]]; then
        printf 'File not found: %s\n' "$file" >&2
        exit 1
    fi
done
script_name="$(basename -- "$local_script")"
batch_name="$(basename -- "$batch_script")"

target="$SSH_USER@$SSH_HOST"
connection_options=(-o ForwardX11=no -o LogLevel=ERROR -p "$SSH_PORT")
if [[ -n ${SSH_KEY:-} ]]; then
    key_path="$SSH_KEY"
    if [[ $key_path != /* ]]; then key_path="$config_dir/$key_path"; fi
    connection_options+=(-i "$key_path")
fi

# Stream the file over SSH so remote paths with spaces work too.
printf 'Uploading files...\n'
for file in "${upload_files[@]}"; do
    printf -v upload_command 'bash -c %q -- %q %q' \
        'set -euo pipefail; mkdir -p -- "$1"; cat > "$1/$2"' \
        "$remote_dir" "$(basename -- "$file")"
    ssh "${connection_options[@]}" "$target" "$upload_command" < "$file"
done

remote_command='bash -s --'
for argument in "$remote_dir" "$remote_log_dir" "$python_bin" "$script_name" "$batch_name" "$run_config_name" "$@"; do
    printf -v quoted_argument '%q' "$argument"
    remote_command+=" $quoted_argument"
done

submission_file="$(mktemp)"
diagnostics_file="$(mktemp)"
trap 'rm -f -- "$submission_file" "$diagnostics_file"' EXIT
job_status=0
printf 'Submitting job...\n'
{
    ssh "${connection_options[@]}" "$target" "$remote_command" <<'REMOTE'
set -euo pipefail
cd -- "$1"
log_dir="$2"
python_bin="$3"
script_name="$4"
batch_name="$5"
run_config_name="$6"
shift 6
if [[ $log_dir != /* ]]; then log_dir="$PWD/$log_dir"; fi
mkdir -p -- "$log_dir"

job_command=("$PWD/$batch_name" "$python_bin" "$PWD/$script_name")
if [[ -n $run_config_name ]]; then
    job_command+=(--config "$PWD/$run_config_name")
fi
sbatch --parsable "$@" --wait --chdir="$PWD" \
    --output="$log_dir/%j.out" --error="$log_dir/%j.err" \
    "${job_command[@]}"
REMOTE
} 2>"$diagnostics_file" | tee "$submission_file" |
    awk -F';' '{ print "Job " $1 " submitted. Waiting for completion..."; fflush(); }' || job_status=$?
job_id="$(cat -- "$submission_file")"
job_id=${job_id%%;*}
if [[ $job_status -ne 0 || ! $job_id =~ ^[0-9]+$ ]]; then
    cat -- "$diagnostics_file" >&2
fi
if [[ ! $job_id =~ ^[0-9]+$ ]]; then
    printf 'Submission did not return a job ID.\n' >&2
    exit 1
fi

log_dir="$remote_log_dir"
if [[ $log_dir != /* ]]; then log_dir="${remote_dir%/}/$log_dir"; fi
destination="$results_dir/$job_id"
mkdir -p -- "$destination"
cp -- "$diagnostics_file" "$destination/submission.log"

printf -v fetch_command 'tar -C %q -cf - -- %q %q' \
    "$log_dir" "$job_id.out" "$job_id.err"
printf 'Job %s finished (exit %s). Downloading logs...\n' "$job_id" "$job_status"
fetch_status=0
ssh "${connection_options[@]}" "$target" "$fetch_command" | \
    tar -xf - -C "$destination" || fetch_status=$?
if [[ $fetch_status -eq 0 ]]; then
    printf 'Logs saved to %s/\n' "$destination"
else
    printf 'Log download failed. Remote logs are in %s on %s.\n' "$log_dir" "$target" >&2
fi
if [[ $job_status -ne 0 ]]; then exit "$job_status"; fi
exit "$fetch_status"
