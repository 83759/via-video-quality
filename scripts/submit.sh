#!/usr/bin/env bash
# SSH settings and remote paths come from .env or command-line arguments.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: ./scripts/submit.sh SCRIPT.py --batch FILE.sbatch
       [--remote-dir DIR] [--log-dir DIR] [--results-dir DIR]
       [--config FILE] [--python EXECUTABLE] [--env FILE]
       [-- python arguments...]
       ./scripts/submit.sh --resume JOB_ID
       [--remote-dir DIR] [--log-dir DIR] [--results-dir DIR]
       [--python EXECUTABLE] [--env FILE]
       ./scripts/submit.sh --cancel JOB_ID [--env FILE]

Submits the job, streams live output, and downloads logs and experiment results.
--config uploads a run configuration and passes its path to the Python script.
-- passes all remaining arguments unchanged to the Python script.
Cluster resource settings belong in the batch file.
--resume reconnects to an existing job, replays its logs, and follows new output.
--cancel cancels a remote job with scancel and exits.
Submission and resume download runs listed in results/jobs/<job-id>.json.
Use the same --remote-dir and --log-dir overrides as the original submission.
Local script and batch paths are relative to your current directory.
Python files under the selected script's directory are uploaded together.
Remote working paths are relative to the remote home, or absolute.
Log paths are relative to the remote working directory, or absolute.
Working directory: --remote-dir overrides REMOTE_DIR in .env.
Default working directory: via-video-quality under the remote home directory.
Log directory: --log-dir overrides REMOTE_LOG_DIR in .env.
Default log directory: logs under the remote working directory.
Default local destination: results/<job-id>/
The destination contains logs, job.json, and experiments/<name>/<timestamp>/.
The remote .venv is created and dependencies installed automatically.
--python selects an existing interpreter instead of the managed environment.
SSH settings, REMOTE_DIR, and REMOTE_LOG_DIR are read from .env.
USAGE
}

display_job_output() {
    local submission_path="$1"
    local submission

    if ! IFS= read -r submission; then
        return 0
    fi

    printf '%s\n' "$submission" > "$submission_path"
    local job_id="${submission%%;*}"
    if [[ ! $job_id =~ ^[1-9][0-9]*$ ]]; then
        printf 'Invalid submission response: %s\n' "$submission" >&2
        return 1
    fi
    mkdir -p -- "$results_dir/$job_id"
    printf '%s\n' "$job_id" > "$results_dir/$job_id/job-id"
    printf 'Following job %s. Waiting for output...\n' "${submission%%;*}"
    printf '\n----- Live job output -----\n'
    cat
    printf '\n----- End job output -----\n\n'
}

download_archive() {
    local command="$1"
    local input_file="${2:-/dev/null}"
    local archive
    local status=0
    archive="$(mktemp "$destination/.download.XXXXXX")" || return

    # An interrupted stream must not overwrite a previous successful download.
    ssh "${connection_options[@]}" "$target" "$command" < "$input_file" > "$archive" &&
        tar -tf "$archive" > /dev/null &&
        tar -xf "$archive" -C "$destination" || status=$?
    rm -f -- "$archive"
    return "$status"
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
config_file="$script_dir/../.env"
local_script=
batch_script=
run_config=
remote_dir=
remote_log_dir=
results_dir=results
python_bin=
resume_job_id=
cancel_job_id=
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        --env|--batch|--config|--remote-dir|--log-dir|--results-dir|--python|--resume|--cancel)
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
                --resume) resume_job_id="$2" ;;
                --cancel) cancel_job_id="$2" ;;
            esac
            shift 2
            ;;
        -*)
            printf 'Unknown option: %s. Put Python arguments after --.\n' "$1" >&2
            exit 1
            ;;
        *)
            if [[ -n $local_script ]]; then usage >&2; exit 1; fi
            local_script="$1"
            shift
            ;;
    esac
done
if [[ -n $resume_job_id && -n $cancel_job_id ]]; then
    printf '%s\n' '--resume and --cancel cannot be combined.' >&2
    exit 1
fi
if [[ -n $resume_job_id || -n $cancel_job_id ]]; then
    selected_job_id="${resume_job_id:-$cancel_job_id}"
    if [[ ! $selected_job_id =~ ^[1-9][0-9]*$ ]]; then
        printf 'Job ID must be a positive integer.\n' >&2
        exit 1
    fi
    if [[ -n $local_script || -n $batch_script || -n $run_config || $# -gt 0 ]]; then
        printf '%s\n' '--resume and --cancel cannot be combined with a script, --batch, --config, or Python arguments.' >&2
        exit 1
    fi
elif [[ -z $local_script || -z $batch_script ]]; then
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

remote_dir="${remote_dir:-${REMOTE_DIR:-via-video-quality}}"
remote_log_dir="${remote_log_dir:-${REMOTE_LOG_DIR:-logs}}"

target="$SSH_USER@$SSH_HOST"
connection_options=(-o ForwardX11=no -o LogLevel=ERROR -p "$SSH_PORT")
if [[ -n ${SSH_KEY:-} ]]; then
    key_path="$SSH_KEY"
    if [[ $key_path != /* ]]; then key_path="$config_dir/$key_path"; fi
    connection_options+=(-i "$key_path")
fi

if [[ -n $cancel_job_id ]]; then
    ssh "${connection_options[@]}" "$target" "scancel $cancel_job_id"
    printf 'Cancellation requested for job %s on %s.\n' "$cancel_job_id" "$SSH_HOST"
    exit 0
fi

if [[ -z $resume_job_id ]]; then
    source_dir="$(cd -- "$(dirname -- "$local_script")" && pwd)"
    upload_files=("$batch_script" "$script_dir/../requirements.txt")
    run_config_name=
    if [[ -n $run_config ]]; then
        upload_files+=("$run_config")
        run_config_name="$(basename -- "$run_config")"
    fi
    for file in "$local_script" "${upload_files[@]}"; do
        if [[ ! -f $file ]]; then
            printf 'File not found: %s\n' "$file" >&2
            exit 1
        fi
    done
    script_name="$(basename -- "$local_script")"
    batch_name="$(basename -- "$batch_script")"

    printf 'Uploading files...\n'
    printf 'Uploading Python source archive...\n'
    printf -v upload_command 'bash -c %q -- %q' \
        'set -euo pipefail; mkdir -p -- "$1"; tar -xf - -C "$1"' \
        "$remote_dir"

    if (
        cd -- "$source_dir" || exit
        find . \( -name .git -o -name .venv -o -name __pycache__ \) -prune \
            -o -type f -name '*.py' -print0 |
            COPYFILE_DISABLE=1 tar --no-xattrs --no-acls --null -T - -cf -
    ) | ssh "${connection_options[@]}" "$target" "$upload_command"; then
        :
    else
        upload_status=("${PIPESTATUS[@]}")
        printf 'Python source upload failed: archive exit %s, SSH exit %s.\n' \
            "${upload_status[0]}" "${upload_status[1]}" >&2
        if [[ ${upload_status[1]} -ne 0 ]]; then exit "${upload_status[1]}"; fi
        exit "${upload_status[0]}"
    fi

    for file in "${upload_files[@]}"; do
        printf 'Uploading file: %s...\n' "$(basename -- "$file")"
        printf -v upload_command 'bash -c %q -- %q %q' \
            'set -euo pipefail; mkdir -p -- "$1"; cat > "$1/$2"' \
            "$remote_dir" "$(basename -- "$file")"
        if ssh "${connection_options[@]}" "$target" "$upload_command" < "$file"; then
            :
        else
            upload_status=$?
            printf 'Upload failed for %s (exit %s).\n' \
                "$(basename -- "$file")" "$upload_status" >&2
            exit "$upload_status"
        fi
    done
fi

printf -v remote_command '%q -' "${python_bin:-python3}"
if [[ -n $resume_job_id ]]; then
    remote_arguments=(--resume "$remote_dir" "$remote_log_dir" "$resume_job_id")
else
    remote_arguments=(
        "$remote_dir" "$remote_log_dir" "$python_bin"
        "$script_name" "$batch_name" "$run_config_name" "$@"
    )
fi
for argument in "${remote_arguments[@]}"; do
    printf -v quoted_argument '%q' "$argument"
    remote_command+=" $quoted_argument"
done

submission_file="$(mktemp)"
diagnostics_file="$(mktemp)"
trap 'rm -f -- "$submission_file" "$diagnostics_file"' EXIT
job_status=0
if [[ -n $resume_job_id ]]; then
    printf 'Reconnecting to job %s...\n' "$resume_job_id"
    # Preserve the known ID even if monitoring returns no output.
    printf '%s\n' "$resume_job_id" > "$submission_file"
    mkdir -p -- "$results_dir/$resume_job_id"
    printf '%s\n' "$resume_job_id" > "$results_dir/$resume_job_id/job-id"
else
    printf 'Preparing environment and submitting job...\n'
fi
ssh "${connection_options[@]}" "$target" "$remote_command" \
    < "$script_dir/remote_submit.py" 2>"$diagnostics_file" |
    display_job_output "$submission_file" || job_status=$?
job_id="$(cat -- "$submission_file")"
job_id=${job_id%%;*}
if [[ $job_status -ne 0 || ! $job_id =~ ^[0-9]+$ ]]; then
    cat -- "$diagnostics_file" >&2
fi
if [[ ! $job_id =~ ^[0-9]+$ ]]; then
    printf 'Remote connection did not return a job ID.\n' >&2
    exit 1
fi

log_dir="$remote_log_dir"
if [[ $log_dir != /* ]]; then
    log_dir="${remote_dir%/}/$log_dir"
fi
destination="$results_dir/$job_id"
mkdir -p -- "$destination"
if [[ -n $resume_job_id ]]; then
    cat -- "$diagnostics_file" >> "$destination/resume.log"
else
    cp -- "$diagnostics_file" "$destination/submission.log"
fi

printf -v download_logs_command 'tar -C %q -cf - -- %q %q' \
    "$log_dir" "$job_id.out" "$job_id.err"
printf 'Job %s monitoring ended (exit %s). Downloading logs...\n' "$job_id" "$job_status"
logs_status=0
if download_archive "$download_logs_command"; then
    printf 'Logs saved to %s/\n' "$destination"
else
    logs_status=$?
    printf 'Log download failed. Remote logs are in %s on %s.\n' "$log_dir" "$target" >&2
fi

printf 'Downloading experiment results for job %s...\n' "$job_id"
printf -v download_results_command '%q - --download-results %q %q' \
    "${python_bin:-python3}" "$remote_dir" "$job_id"
results_status=0
if download_archive "$download_results_command" "$script_dir/remote_submit.py"; then
    printf 'Downloads saved to %s/\n' "$destination"
else
    results_status=$?
    printf 'Experiment result download failed; retry with --resume %s.\n' "$job_id" >&2
fi
if [[ $logs_status -ne 0 || $results_status -ne 0 ]]; then
    printf 'Job ID retained in %s/job-id. Retry with --resume %s and the same --env, --remote-dir, --log-dir and --results-dir options.\n' \
        "$destination" "$job_id" >&2
fi
if [[ $job_status -ne 0 ]]; then
    exit "$job_status"
fi
if [[ $logs_status -ne 0 ]]; then
    exit "$logs_status"
fi
exit "$results_status"
