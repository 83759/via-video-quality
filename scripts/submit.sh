#!/usr/bin/env bash
# SSH settings come from .env; workload settings are command-line arguments.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: ./submit.sh SCRIPT.py --batch FILE.sbatch [--remote-dir DIR] [--log-dir DIR]
                   [--python EXECUTABLE] [--env FILE] [-- sbatch options...]

Local script and batch paths are relative to your current directory.
Remote working paths are relative to the remote home, or absolute.
Log paths are relative to the remote working directory, or absolute.
Default working directory: /scratch/$SSH_USER/via-video-quality
Default log directory: /home/$SSH_USER/via-video-quality/logs
--python defaults to python3. Only SSH settings are read from .env.
USAGE
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
config_file="$script_dir/.env"
local_script=
batch_script=
remote_dir=
remote_log_dir=
python_bin=python3
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        --env|--batch|--remote-dir|--log-dir|--python)
            if [[ $# -lt 2 || -z $2 ]]; then
                printf 'Missing value for %s\n' "$1" >&2
                exit 1
            fi
            case "$1" in
                --env) config_file="$2" ;;
                --batch) batch_script="$2" ;;
                --remote-dir) remote_dir="$2" ;;
                --log-dir) remote_log_dir="$2" ;;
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

for file in "$local_script" "$batch_script"; do
    if [[ ! -f $file ]]; then
        printf 'File not found: %s\n' "$file" >&2
        exit 1
    fi
done
script_name="$(basename -- "$local_script")"
batch_name="$(basename -- "$batch_script")"

target="$SSH_USER@$SSH_HOST"
connection_options=(-o ForwardX11=no -p "$SSH_PORT")
if [[ -n ${SSH_KEY:-} ]]; then
    key_path="$SSH_KEY"
    if [[ $key_path != /* ]]; then key_path="$config_dir/$key_path"; fi
    connection_options+=(-i "$key_path")
fi

# Stream the file over SSH so remote paths with spaces work too.
for file in "$local_script" "$batch_script"; do
    printf -v upload_command 'bash -c %q -- %q %q' \
        'set -euo pipefail; mkdir -p -- "$1"; cat > "$1/$2"' \
        "$remote_dir" "$(basename -- "$file")"
    ssh "${connection_options[@]}" "$target" "$upload_command" < "$file"
done

remote_command='bash -s --'
for argument in "$remote_dir" "$remote_log_dir" "$python_bin" "$script_name" "$batch_name" "$@"; do
    printf -v quoted_argument '%q' "$argument"
    remote_command+=" $quoted_argument"
done

job_id=$(ssh "${connection_options[@]}" "$target" "$remote_command" <<'REMOTE'
set -euo pipefail
cd -- "$1"
log_dir="$2"
python_bin="$3"
script_name="$4"
batch_name="$5"
shift 5
if [[ $log_dir != /* ]]; then log_dir="$PWD/$log_dir"; fi
mkdir -p -- "$log_dir"

sbatch --parsable "$@" --chdir="$PWD" \
    --output="$log_dir/%j.out" --error="$log_dir/%j.err" \
    "$PWD/$batch_name" "$python_bin" "$PWD/$script_name"
REMOTE
)
job_id=${job_id%%;*}

log_dir="$remote_log_dir"
if [[ $log_dir != /* ]]; then log_dir="${remote_dir%/}/$log_dir"; fi
printf -v ssh_command '%q ' ssh "${connection_options[@]}" "$target"
printf 'Submitted job %s\n' "$job_id"
for command in \
    "squeue -j $job_id" \
    "sacct -j $job_id --format=JobID,State,ExitCode"; do
    printf '%s%q\n' "$ssh_command" "$command"
done
for extension in out err; do
    printf -v command 'cat -- %q' "$log_dir/$job_id.$extension"
    printf '%s%q\n' "$ssh_command" "$command"
done
