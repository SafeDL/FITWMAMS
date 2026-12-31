#!/usr/bin/env bash
set -euo pipefail

# Project-isolated Google Colab & Google Drive controller for FITWMAMS.

unset PYTHONPATH
export PATH="/home/hp/.local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/colab.env"

if [ ! -f "$ENV_FILE" ]; then
    echo "[ERROR] Missing project Colab configuration: ${ENV_FILE}" >&2
    exit 1
fi

# shellcheck source=tools/colab.env
source "$ENV_FILE"

COLAB_BIN="${COLAB_BIN:-/home/hp/.local/bin/colab}"
RCLONE_BIN="${RCLONE_BIN:-/home/hp/.local/bin/rclone}"
COLAB_CLI_CONFIG="${COLAB_CLI_CONFIG:-}"
FORBIDDEN_REMOTE_SEGMENTS=("av-causal-risk" "meta-learning-av-testing")

for _seg in "${FORBIDDEN_REMOTE_SEGMENTS[@]}"; do
    if [ "$COLAB_GDRIVE_ROOT" = "$_seg" ] || [[ "$COLAB_GDRIVE_ROOT" == "${_seg}/"* ]] || [[ "$COLAB_GDRIVE_ROOT" == *"/${_seg}"* ]]; then
        echo "[ERROR] Forbidden cross-project COLAB_GDRIVE_ROOT: '${COLAB_GDRIVE_ROOT}'" >&2
        exit 1
    fi
done
unset _seg

RCLONE_COPY_FLAGS=(
    --fast-list
    --transfers 4
    --checkers 8
    --exclude '.git/**'
    --exclude '__pycache__/**'
    --exclude '*.pyc'
    --exclude '.gitkeep'
    --stats-one-line
    -v
)

usage() {
    cat <<EOF
Usage: $(basename "$0") <command> [args...]

Project-isolated Google Colab & Google Drive controller (${COLAB_PROJECT_NAME}).
  Drive root:     ${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}
  VM Drive dir:   ${COLAB_DRIVE_MOUNT_ROOT}
  Session prefix: ${COLAB_SESSION_PREFIX}-<exp> (default: ${COLAB_SESSION_PREFIX}-${COLAB_DEFAULT_EXPERIMENT})
  Local staging:  ${COLAB_LOCAL_STAGING}

Drive commands:
  status                                           Show project config, Colab sessions/usage, and Drive folders
  init-remote [exp]                                Create datasets/checkpoints/metrics/logs (plus optional <exp> subdirs)
  push-data [local_path] [remote_subdir] [--dry-run]
                                                   Copy local inputs to Drive (default: ${COLAB_LOCAL_STAGING}/datasets -> datasets)
  push-files <files_from_txt> <remote_subdir> [source_root] [--dry-run]
                                                   Copy files listed in <files_from_txt> directly to Drive via rclone --files-from
  pull-results [remote_subdir|all] [local_path] [--dry-run]
                                                   Copy Drive outputs locally (default: checkpoints, metrics, logs -> ${COLAB_LOCAL_STAGING})
  ls [remote_subdir]                               List files under ${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}/[remote_subdir]

Session commands (never call 'colab stop --all'):
  session-name [exp]                               Print normalized session name (${COLAB_SESSION_PREFIX}-<exp>)
  new [exp] [colab new flags...]                   Create session ${COLAB_SESSION_PREFIX}-<exp>
  exec [exp] [colab exec flags...]                 Execute in ${COLAB_SESSION_PREFIX}-<exp> with injected project env vars
  run [exp] [colab run flags...] <script.py> [args...]
                                                   Run ephemeral script on ${COLAB_SESSION_PREFIX}-<exp>
  ssh [exp] [colab ssh flags...] -- <cmd> [args...]
                                                   Run one-shot command over SSH on ${COLAB_SESSION_PREFIX}-<exp>
  upload [exp] <local_path> <remote_path>          Upload a single file to ${COLAB_SESSION_PREFIX}-<exp>
  download [exp] <remote_path> <local_path>        Download a single file from ${COLAB_SESSION_PREFIX}-<exp>
  install [exp] [colab install args...]            Install Python packages on ${COLAB_SESSION_PREFIX}-<exp>
  url [exp]                                        Print browser URL for ${COLAB_SESSION_PREFIX}-<exp>
  log [exp] [colab log flags...]                   Inspect history logs for ${COLAB_SESSION_PREFIX}-<exp>
  drivemount [exp] [colab drivemount flags...]     Mount Google Drive on ${COLAB_SESSION_PREFIX}-<exp> (interactive)
  stop [exp]                                       Stop only ${COLAB_SESSION_PREFIX}-<exp> (refuses flags like --all)
  help | --help | -h                               Show this help message
EOF
}

run_colab() {
    if [ ! -x "$COLAB_BIN" ]; then
        echo "[ERROR] colab binary not found at ${COLAB_BIN}" >&2
        exit 1
    fi
    if [ -n "$COLAB_CLI_CONFIG" ]; then
        "$COLAB_BIN" --config "$COLAB_CLI_CONFIG" "$@"
    else
        "$COLAB_BIN" "$@"
    fi
}

extract_experiment_name() {
    local raw="${1:-$COLAB_DEFAULT_EXPERIMENT}"
    local exp="$raw"

    if [ "$raw" = "$COLAB_SESSION_PREFIX" ]; then
        echo "[ERROR] Invalid experiment/session name '${raw}': missing suffix after '${COLAB_SESSION_PREFIX}-'." >&2
        return 1
    fi

    if [[ "$raw" == "${COLAB_SESSION_PREFIX}-"* ]]; then
        exp="${raw#"${COLAB_SESSION_PREFIX}-"}"
    fi

    if [ -z "$exp" ] || [[ "$exp" == *..* ]] || ! [[ "$exp" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
        echo "[ERROR] Invalid experiment name '${raw}'. Expected suffix matching ^[A-Za-z0-9][A-Za-z0-9._-]*$ without '..'." >&2
        return 1
    fi

    printf '%s' "$exp"
}

normalize_session_name() {
    local exp
    exp="$(extract_experiment_name "${1:-}")"
    printf '%s-%s' "$COLAB_SESSION_PREFIX" "$exp"
}

validate_rel_subdir() {
    local subdir="$1"
    if [ -z "$subdir" ] || [[ "$subdir" == /* ]] || [[ "$subdir" == */ ]] || [[ "$subdir" == *//* ]]; then
        echo "[ERROR] Invalid relative remote subdir: '${subdir}'" >&2
        return 1
    fi
    local IFS='/'
    local -a segments=()
    read -r -a segments <<< "$subdir"
    local seg
    for seg in "${segments[@]}"; do
        if [ -z "$seg" ] || [ "$seg" = "." ] || [ "$seg" = ".." ]; then
            echo "[ERROR] Invalid path segment '${seg}' in remote subdir: '${subdir}'" >&2
            return 1
        fi
        local forbidden
        for forbidden in "${FORBIDDEN_REMOTE_SEGMENTS[@]}"; do
            if [ "$seg" = "$forbidden" ]; then
                echo "[ERROR] Forbidden cross-project Drive segment '${seg}' in remote subdir: '${subdir}'" >&2
                return 1
            fi
        done
    done
}

reject_session_override() {
    local arg
    for arg in "$@"; do
        case "$arg" in
            -s|--session|--session=*|-s?*)
                echo "[ERROR] Passing '${arg}' directly is disabled; pass [exp] as the first argument to enforce '${COLAB_SESSION_PREFIX}-<exp>'." >&2
                return 2
                ;;
        esac
    done
}

reject_run_session_override() {
    local expect_value=0
    local arg
    for arg in "$@"; do
        if [ "$expect_value" -eq 1 ]; then
            expect_value=0
            continue
        fi
        case "$arg" in
            --)
                break
                ;;
            -s|--session|--session=*|-s?*)
                echo "[ERROR] Passing '${arg}' directly is disabled; pass [exp] as the first argument to enforce '${COLAB_SESSION_PREFIX}-<exp>'." >&2
                return 2
                ;;
            --tpu|--gpu|--timeout|--env)
                expect_value=1
                ;;
            -*)
                ;;
            *)
                # Reached <script.py>; stop scanning so script_args may freely use -s.
                break
                ;;
        esac
    done
}

require_rclone_remote() {
    if [ ! -x "$RCLONE_BIN" ]; then
        echo "[ERROR] rclone not found at ${RCLONE_BIN}" >&2
        exit 1
    fi
    if ! "$RCLONE_BIN" listremotes 2>/dev/null | grep -qx "${COLAB_RCLONE_REMOTE}:"; then
        echo "[ERROR] rclone remote '${COLAB_RCLONE_REMOTE}:' is not configured yet." >&2
        exit 1
    fi
    if ! "$RCLONE_BIN" config dump 2>/dev/null | python3 -c '
import json, sys
remote = sys.argv[1]
try:
    cfg = json.load(sys.stdin)
except Exception:
    sys.exit(1)
sys.exit(0 if cfg.get(remote, {}).get("token") else 1)
' "$COLAB_RCLONE_REMOTE"; then
        echo "[ERROR] rclone remote '${COLAB_RCLONE_REMOTE}:' exists in config but has no OAuth token." >&2
        exit 1
    fi
}

cmd_session_name() {
    if [ $# -gt 1 ]; then
        echo "[ERROR] session-name accepts at most one [exp] argument." >&2
        exit 2
    fi
    normalize_session_name "${1:-}"
    printf '\n'
}

cmd_status() {
    echo "=== Project Colab Configuration ==="
    echo "Project:        ${COLAB_PROJECT_NAME}"
    echo "Drive Root:     ${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}"
    echo "VM Drive Dir:   ${COLAB_DRIVE_MOUNT_ROOT}"
    echo "Session Prefix: ${COLAB_SESSION_PREFIX}-<exp>"
    echo "Local Staging:  ${COLAB_LOCAL_STAGING}"
    echo ""
    echo "=== Colab Sessions ==="
    run_colab sessions
    echo ""
    echo "=== Colab Compute Usage ==="
    run_colab usage
    echo ""
    echo "=== Google Drive Bus (${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}) ==="
    require_rclone_remote
    "$RCLONE_BIN" lsd "${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}"
}

cmd_init_remote() {
    require_rclone_remote
    if [ $# -gt 1 ]; then
        echo "[ERROR] init-remote accepts at most one optional [exp] argument." >&2
        exit 2
    fi

    local subdir
    for subdir in datasets checkpoints metrics logs; do
        "$RCLONE_BIN" mkdir "${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}/${subdir}"
    done

    if [ $# -eq 1 ]; then
        local exp_clean
        exp_clean="$(extract_experiment_name "$1")"
        for subdir in checkpoints metrics logs; do
            "$RCLONE_BIN" mkdir "${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}/${subdir}/${exp_clean}"
        done
    fi

    "$RCLONE_BIN" lsd "${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}"
}

cmd_push_data() {
    require_rclone_remote
    local args=()
    local dry_run=""
    local arg
    for arg in "$@"; do
        if [ "$arg" = "--dry-run" ]; then
            dry_run="--dry-run"
        else
            args+=("$arg")
        fi
    done

    local local_path="${args[0]:-${COLAB_LOCAL_STAGING}/datasets}"
    local remote_subdir="${args[1]:-datasets}"
    validate_rel_subdir "$remote_subdir"

    if [ ! -e "$local_path" ]; then
        echo "[ERROR] Local path does not exist: ${local_path}" >&2
        exit 1
    fi

    local extra_flags=()
    [ -n "$dry_run" ] && extra_flags+=("--dry-run")

    echo "Uploading ${local_path} -> ${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}/${remote_subdir}"
    "$RCLONE_BIN" copy "$local_path" "${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}/${remote_subdir}" \
        "${RCLONE_COPY_FLAGS[@]}" "${extra_flags[@]}"
}

cmd_push_files() {
    require_rclone_remote
    local args=()
    local dry_run=""
    local arg
    for arg in "$@"; do
        if [ "$arg" = "--dry-run" ]; then
            dry_run="--dry-run"
        else
            args+=("$arg")
        fi
    done

    if [ "${#args[@]}" -lt 2 ] || [ "${#args[@]}" -gt 3 ]; then
        echo "[ERROR] Usage: push-files <files_from_txt> <remote_subdir> [source_root] [--dry-run]" >&2
        exit 2
    fi

    local files_from="${args[0]}"
    local remote_subdir="${args[1]}"
    local source_root="${args[2]:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
    validate_rel_subdir "$remote_subdir"

    if [ ! -f "$files_from" ]; then
        echo "[ERROR] Files-from manifest does not exist: ${files_from}" >&2
        exit 1
    fi
    if [ ! -d "$source_root" ]; then
        echo "[ERROR] Source root directory does not exist: ${source_root}" >&2
        exit 1
    fi

    local extra_flags=()
    [ -n "$dry_run" ] && extra_flags+=("--dry-run")

    echo "Uploading files listed in ${files_from} from ${source_root} -> ${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}/${remote_subdir}"
    "$RCLONE_BIN" copy "$source_root" "${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}/${remote_subdir}" \
        --files-from "$files_from" "${RCLONE_COPY_FLAGS[@]}" "${extra_flags[@]}"
}

cmd_pull_results() {
    require_rclone_remote
    local args=()
    local dry_run=""
    local arg
    for arg in "$@"; do
        if [ "$arg" = "--dry-run" ]; then
            dry_run="--dry-run"
        else
            args+=("$arg")
        fi
    done

    local extra_flags=()
    [ -n "$dry_run" ] && extra_flags+=("--dry-run")

    local remote_subdir="${args[0]:-all}"
    local local_path="${args[1]:-}"

    if [ "$remote_subdir" = "all" ]; then
        local sub
        for sub in checkpoints metrics logs; do
            if [ -z "$dry_run" ]; then
                mkdir -p "${COLAB_LOCAL_STAGING}/${sub}"
            fi
            echo "Downloading ${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}/${sub} -> ${COLAB_LOCAL_STAGING}/${sub}"
            "$RCLONE_BIN" copy "${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}/${sub}" "${COLAB_LOCAL_STAGING}/${sub}" \
                "${RCLONE_COPY_FLAGS[@]}" "${extra_flags[@]}"
        done
    else
        validate_rel_subdir "$remote_subdir"
        local dest="${local_path:-${COLAB_LOCAL_STAGING}/${remote_subdir}}"
        if [ -z "$dry_run" ]; then
            mkdir -p "$dest"
        fi
        echo "Downloading ${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}/${remote_subdir} -> ${dest}"
        "$RCLONE_BIN" copy "${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}/${remote_subdir}" "$dest" \
            "${RCLONE_COPY_FLAGS[@]}" "${extra_flags[@]}"
    fi
}

cmd_ls() {
    require_rclone_remote
    if [ $# -gt 1 ]; then
        echo "[ERROR] ls accepts at most one optional [remote_subdir] argument." >&2
        exit 2
    fi
    local target="${COLAB_RCLONE_REMOTE}:${COLAB_GDRIVE_ROOT}"
    if [ $# -eq 1 ] && [ -n "$1" ]; then
        validate_rel_subdir "$1"
        target="${target}/${1}"
    fi
    "$RCLONE_BIN" lsl "$target"
}

cmd_new() {
    local exp="$COLAB_DEFAULT_EXPERIMENT"
    if [ $# -ge 1 ] && [[ "$1" != -* ]]; then
        exp="$1"
        shift
    fi
    reject_session_override "$@"
    local session
    session="$(normalize_session_name "$exp")"
    run_colab new -s "$session" "$@"
}

cmd_exec() {
    local exp="$COLAB_DEFAULT_EXPERIMENT"
    if [ $# -ge 1 ] && [[ "$1" != -* ]]; then
        exp="$1"
        shift
    fi
    reject_session_override "$@"
    local exp_clean session
    exp_clean="$(extract_experiment_name "$exp")"
    session="$(normalize_session_name "$exp_clean")"
    run_colab exec -s "$session" \
        --env "COLAB_PROJECT_NAME=${COLAB_PROJECT_NAME}" \
        --env "COLAB_GDRIVE_ROOT=${COLAB_GDRIVE_ROOT}" \
        --env "COLAB_DRIVE_DIR=${COLAB_DRIVE_MOUNT_ROOT}" \
        --env "COLAB_EXPERIMENT=${exp_clean}" \
        "$@"
}

cmd_run() {
    local exp="$COLAB_DEFAULT_EXPERIMENT"
    if [ $# -ge 1 ] && [[ "$1" != -* ]] && [[ "$1" != *.py ]] && [ ! -f "$1" ]; then
        exp="$1"
        shift
    fi
    reject_run_session_override "$@"
    local session
    session="$(normalize_session_name "$exp")"
    run_colab run -s "$session" "$@"
}

cmd_ssh() {
    local exp="$COLAB_DEFAULT_EXPERIMENT"
    if [ $# -ge 1 ] && [[ "$1" != -* ]] && [ "$1" != "--" ]; then
        exp="$1"
        shift
    fi
    local has_sep=0
    local has_cmd=0
    local arg
    local -a pre_args=()
    for arg in "$@"; do
        if [ "$has_sep" -eq 0 ]; then
            if [ "$arg" = "--" ]; then
                has_sep=1
            else
                pre_args+=("$arg")
            fi
        else
            has_cmd=1
            break
        fi
    done
    if [ "$has_sep" -eq 0 ] || [ "$has_cmd" -eq 0 ]; then
        echo "[ERROR] ssh requires '-- <cmd> [args...]'; bare interactive ssh is disabled." >&2
        exit 2
    fi
    if [ "${#pre_args[@]}" -gt 0 ]; then
        reject_session_override "${pre_args[@]}"
    fi
    local session
    session="$(normalize_session_name "$exp")"
    run_colab ssh -s "$session" "$@"
}

cmd_upload() {
    local exp="$COLAB_DEFAULT_EXPERIMENT"
    if [ $# -eq 3 ]; then
        exp="$1"
        shift
    elif [ $# -ne 2 ]; then
        echo "[ERROR] Usage: upload [exp] <local_path> <remote_path>" >&2
        exit 2
    fi
    reject_session_override "$@"
    local session
    session="$(normalize_session_name "$exp")"
    run_colab upload -s "$session" "$@"
}

cmd_download() {
    local exp="$COLAB_DEFAULT_EXPERIMENT"
    if [ $# -eq 3 ]; then
        exp="$1"
        shift
    elif [ $# -ne 2 ]; then
        echo "[ERROR] Usage: download [exp] <remote_path> <local_path>" >&2
        exit 2
    fi
    reject_session_override "$@"
    local session
    session="$(normalize_session_name "$exp")"
    run_colab download -s "$session" "$@"
}

cmd_install() {
    local exp="$COLAB_DEFAULT_EXPERIMENT"
    if [ $# -ge 1 ] && [[ "$1" != -* ]]; then
        exp="$1"
        shift
    fi
    if [ $# -eq 0 ]; then
        echo "[ERROR] Usage: install [exp] <package|-r requirements.txt>..." >&2
        exit 2
    fi
    reject_session_override "$@"
    local session
    session="$(normalize_session_name "$exp")"
    run_colab install -s "$session" "$@"
}

cmd_url() {
    if [ $# -gt 1 ]; then
        echo "[ERROR] url accepts at most one [exp] argument." >&2
        exit 2
    fi
    local arg="${1:-}"
    if [ -n "$arg" ] && [[ "$arg" == -* ]]; then
        reject_session_override "$arg"
    fi
    local session
    session="$(normalize_session_name "$arg")"
    run_colab url -s "$session"
}

cmd_log() {
    local exp="$COLAB_DEFAULT_EXPERIMENT"
    if [ $# -ge 1 ] && [[ "$1" != -* ]]; then
        exp="$1"
        shift
    fi
    reject_session_override "$@"
    local session
    session="$(normalize_session_name "$exp")"
    run_colab log -s "$session" "$@"
}

cmd_drivemount() {
    local exp="$COLAB_DEFAULT_EXPERIMENT"
    if [ $# -ge 1 ] && [[ "$1" != -* ]]; then
        exp="$1"
        shift
    fi
    reject_session_override "$@"
    local session
    session="$(normalize_session_name "$exp")"
    run_colab drivemount -s "$session" "$@"
}

cmd_stop() {
    if [ $# -ge 1 ] && [[ "$1" == -* ]]; then
        echo "[ERROR] Refusing flag '${1}' in stop: this wrapper only stops '${COLAB_SESSION_PREFIX}-<exp>' sessions." >&2
        exit 2
    fi
    if [ $# -gt 1 ]; then
        echo "[ERROR] stop accepts at most one [exp] argument." >&2
        exit 2
    fi
    local session
    session="$(normalize_session_name "${1:-}")"
    run_colab stop -s "$session"
}

main() {
    if [ $# -eq 0 ]; then
        usage
        exit 0
    fi

    local cmd="$1"
    shift
    case "$cmd" in
        session-name) cmd_session_name "$@" ;;
        status)       cmd_status "$@" ;;
        init-remote)  cmd_init_remote "$@" ;;
        push-data)    cmd_push_data "$@" ;;
        push-files)   cmd_push_files "$@" ;;
        pull-results) cmd_pull_results "$@" ;;
        ls)           cmd_ls "$@" ;;
        new)          cmd_new "$@" ;;
        exec)         cmd_exec "$@" ;;
        run)          cmd_run "$@" ;;
        ssh)          cmd_ssh "$@" ;;
        upload)       cmd_upload "$@" ;;
        download)     cmd_download "$@" ;;
        install)      cmd_install "$@" ;;
        url)          cmd_url "$@" ;;
        log)          cmd_log "$@" ;;
        drivemount)   cmd_drivemount "$@" ;;
        stop)         cmd_stop "$@" ;;
        help|--help|-h) usage ;;
        *)
            echo "[ERROR] Unknown command: ${cmd}" >&2
            usage >&2
            exit 2
            ;;
    esac
}

main "$@"
