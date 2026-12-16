#!/usr/bin/env bash
# Run a CUDA comparison with cooperative locking and activity checks on Linux.
set -u
here=$(cd "$(dirname "$0")" && pwd) || exit 1
cd "$here/../.." || exit 1
gpu_run() (
    case "${1:-}" in
        shared) mode=-s ;;
        exclusive) mode=-x ;;
        *) echo 'Usage: gpu_run shared|exclusive COMMAND [ARGS...]' >&2; exit 2 ;;
    esac
    shift
    if [ "$#" -eq 0 ]; then
        echo 'gpu_run: missing command' >&2
        exit 2
    fi

    exec 9>>"$HOME/.gpu-admission.lock" || exit 1
    exec 8>>"$HOME/.gpu-usage.lock" || exit 1

    # Serialize admission; hold the gate while existing GPU work drains.
    flock -x -w 60 -E 75 9 || exit "$?"
    flock "$mode" -w 60 -E 75 8 || exit "$?"
    flock -u 9 || exit "$?"
    exec 9>&-

    "$@"
)
inspect_device_and_run() {
    local apps activity users
    apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>&1)
    activity=$(nvidia-smi pmon -c 1 2>&1)
    users=$(find /proc/[0-9]*/fd -lname '/dev/nvidia*' -print -quit 2>/dev/null)
    printf '%s\n' "$apps" "$activity" "$users"
    if [ -z "$activity" ] || ! grep -Eq '^# gpu' <<< "$activity"; then
        echo "GPU monitoring unavailable, deferring"; return 75
    fi
    if grep -Eq '^[[:space:]]*[0-9]+,' <<< "$apps" || grep -Eq '^[[:space:]]*[0-9]+[[:space:]]+[0-9]+' <<< "$activity" || [ -n "$users" ]; then
        echo 'Visible GPU use, deferring'; return 75
    fi
    if [[ -r /sys/fs/cgroup/cpu.max && -r /sys/fs/cgroup/cpu.stat ]]; then
        cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/cpu.stat
    fi
    "$@"
    local result=$?
    if [[ -r /sys/fs/cgroup/cpu.stat ]]; then
        cat /sys/fs/cgroup/cpu.stat
    fi
    return "$result"
}

gpu_run exclusive inspect_device_and_run uv run --no-sync python -u "$here/compare.py" --device cuda:0 "$@"
