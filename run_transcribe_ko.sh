#!/usr/bin/env bash
set -euo pipefail

# Finder/GUI launches often provide a minimal PATH without Homebrew bins.
PATH="${PATH:-/usr/bin:/bin:/usr/sbin:/sbin}"
for p in /opt/homebrew/bin /opt/homebrew/sbin /usr/local/bin /usr/local/sbin; do
  case ":$PATH:" in
    *":$p:"*) ;;
    *) PATH="$p:$PATH" ;;
  esac
done
export PATH

SCRIPT_PATH="$0"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -d "${SCRIPT_DIR}/bin" ]; then
  case ":$PATH:" in
    *":${SCRIPT_DIR}/bin:"*) ;;
    *) PATH="${SCRIPT_DIR}/bin:$PATH" ;;
  esac
fi
if [ -f "${SCRIPT_DIR}/scripts/transcribe_scheduler.py" ]; then
  SCHEDULER="${SCRIPT_DIR}/scripts/transcribe_scheduler.py"
elif [ -f "${SCRIPT_DIR}/transcribe_scheduler.py" ]; then
  SCHEDULER="${SCRIPT_DIR}/transcribe_scheduler.py"
else
  SCHEDULER="${SCRIPT_DIR}/scripts/transcribe_scheduler.py"
fi

if [ -f "${SCRIPT_DIR}/run_transcribe_ko.sh" ]; then
  PROJECT_ROOT="$SCRIPT_DIR"
elif [ -f "${SCRIPT_DIR}/../run_transcribe_ko.sh" ]; then
  PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
  PROJECT_ROOT="$PWD"
fi

# Engine modes:
# - hybrid: Max utilization: Cohere workers + cpp(cpu) workers
# - mlx: Cohere Transcribe on Apple Silicon
# - cpp: whisper.cpp CPU only
# - cpp_ane: whisper.cpp CoreML/Metal only
# - auto: single-file fallback chain (cohere -> cpp)
ENGINE="${TRANSCRIBE_ENGINE:-mlx}"

USER_SET_MLX_WORKERS=0
USER_SET_CPU_WORKERS=0
USER_SET_ANE_WORKERS=0
USER_SET_MAX_WORKERS=0
[ -n "${MLX_WORKERS+x}" ] && USER_SET_MLX_WORKERS=1
[ -n "${CPU_WORKERS+x}" ] && USER_SET_CPU_WORKERS=1
[ -n "${ANE_WORKERS+x}" ] && USER_SET_ANE_WORKERS=1
[ -n "${TRANSCRIBE_MAX_WORKERS+x}" ] && USER_SET_MAX_WORKERS=1

MLX_WORKERS="${MLX_WORKERS:-4}"
CPU_WORKERS="${CPU_WORKERS:-0}"
ANE_WORKERS="${ANE_WORKERS:-0}"
TRANSCRIBE_MAX_WORKERS="${TRANSCRIBE_MAX_WORKERS:-4}"
TRANSCRIBE_IDLE_TIMEOUT_SEC="${TRANSCRIBE_IDLE_TIMEOUT_SEC:-300}"
TRANSCRIBE_MAX_RETRIES="${TRANSCRIBE_MAX_RETRIES:-2}"
TRANSCRIBE_KILL_GRACE_SEC="${TRANSCRIBE_KILL_GRACE_SEC:-8}"
TRANSCRIBE_OUTPUT_DIR="${TRANSCRIBE_OUTPUT_DIR:-}"

MLX_PYTHON="${MLX_PYTHON:-}"
MLX_MODEL_REPO="${MLX_MODEL_REPO:-mlx-community/whisper-large-v3-turbo}"
COHERE_PYTHON="${COHERE_PYTHON:-${MLX_PYTHON:-}}"
COHERE_MODEL_REPO="${COHERE_MODEL_REPO:-CohereLabs/cohere-transcribe-03-2026}"
COHERE_MAX_NEW_TOKENS="${COHERE_MAX_NEW_TOKENS:-96}"
COHERE_PUNCTUATION="${COHERE_PUNCTUATION:-1}"
COHERE_AUDIO_FILTER="${COHERE_AUDIO_FILTER:-highpass=f=120,lowpass=f=7000,loudnorm=I=-16:LRA=11:TP=-1.5}"
COHERE_PROFILE="${COHERE_PROFILE:-default}"
TRANSCRIBE_LANGUAGE="${TRANSCRIBE_LANGUAGE:-ko}"

CPP_MODEL="${CPP_MODEL:-}"
CPP_CORE="${CPP_CORE:-}"
WHISPER_CLI="${WHISPER_CLI:-}"
CPP_COREML_ENCODER="${CPP_COREML_ENCODER:-}"
CPP_THREADS="${CPP_THREADS:-$(sysctl -n hw.logicalcpu 2>/dev/null || printf '8')}"
MLX_HEALTH_CACHE=""
COHERE_HEALTH_CACHE=""

usage() {
  cat <<'EOF'
사용법:
  환경 진단:
    run_transcribe_ko.sh --doctor

  단일 파일:
    run_transcribe_ko.sh "/absolute/path/to/media"

  다중 파일:
    run_transcribe_ko.sh "/path/a.mp3" "/path/b.mp4" ...

환경 변수:
  TRANSCRIBE_ENGINE=mlx|hybrid|cpp|cpp_ane|auto   (기본: mlx)
  MLX_WORKERS=4   CPU_WORKERS=0   ANE_WORKERS=0
  TRANSCRIBE_MAX_WORKERS=4
  TRANSCRIBE_IDLE_TIMEOUT_SEC=300
  TRANSCRIBE_MAX_RETRIES=2
  TRANSCRIBE_KILL_GRACE_SEC=8
  TRANSCRIBE_OUTPUT_DIR=/absolute/path/to/output_dir
  COHERE_PYTHON=/path/to/python(with mlx-audio/mlx-lm)
  COHERE_MODEL_REPO=CohereLabs/cohere-transcribe-03-2026
  COHERE_MAX_NEW_TOKENS=96
  COHERE_PUNCTUATION=1
  COHERE_AUDIO_FILTER='highpass=f=120,lowpass=f=7000,loudnorm=I=-16:LRA=11:TP=-1.5'
  COHERE_PROFILE=default|accuracy_ko
  COHERE_CHUNK_SECONDS=18
  COHERE_CHUNK_OVERLAP_SECONDS=2
  CPP_MODEL=/absolute/path/to/ggml-large-v3-turbo-q4_0.bin
  CPP_CORE=/absolute/path/to/@whisper-cpp-node/core
  TRANSCRIBE_LANGUAGE=ko|auto|en|ja|...
EOF
}

apply_cohere_profile() {
  case "${COHERE_PROFILE:-default}" in
    default)
      ;;
    accuracy_ko)
      COHERE_MAX_NEW_TOKENS="256"
      COHERE_PUNCTUATION="0"
      COHERE_AUDIO_FILTER="highpass=f=120,lowpass=f=7000,loudnorm=I=-16:LRA=11:TP=-1.5"
      export COHERE_INFERENCE_MODE="${COHERE_INFERENCE_MODE:-generate}"
      export COHERE_SEGMENTATION_MODE="${COHERE_SEGMENTATION_MODE:-prepare}"
      export COHERE_CHUNK_SECONDS="${COHERE_CHUNK_SECONDS:-7}"
      export COHERE_CHUNK_OVERLAP_SECONDS="${COHERE_CHUNK_OVERLAP_SECONDS:-2.5}"
      export COHERE_RETRY_CHUNK_SECONDS="${COHERE_RETRY_CHUNK_SECONDS:-4.5}"
      export COHERE_RETRY_CHUNK_OVERLAP_SECONDS="${COHERE_RETRY_CHUNK_OVERLAP_SECONDS:-2.0}"
      export COHERE_RETRY_MAX_NEW_TOKENS="${COHERE_RETRY_MAX_NEW_TOKENS:-256}"
      export COHERE_ALWAYS_SECOND_PASS="${COHERE_ALWAYS_SECOND_PASS:-1}"
      export COHERE_OUTER_MAX_SECONDS="${COHERE_OUTER_MAX_SECONDS:-8.0}"
      export COHERE_OUTER_MIN_SECONDS="${COHERE_OUTER_MIN_SECONDS:-1.3}"
      export COHERE_OUTER_GAP_SECONDS="${COHERE_OUTER_GAP_SECONDS:-0.26}"
      export COHERE_OUTER_MIN_RUN_SECONDS="${COHERE_OUTER_MIN_RUN_SECONDS:-0.16}"
      export COHERE_OUTER_SPLIT_RADIUS_SECONDS="${COHERE_OUTER_SPLIT_RADIUS_SECONDS:-0.8}"
      export COHERE_OUTER_PAD_SECONDS="${COHERE_OUTER_PAD_SECONDS:-0.08}"
      ;;
    *)
      echo "알 수 없는 COHERE_PROFILE 입니다: ${COHERE_PROFILE}" >&2
      return 1
      ;;
  esac
}

resolve_cmd_or_path() {
  local candidate="${1:-}"
  if [ -z "$candidate" ]; then
    return 1
  fi
  if [[ "$candidate" == */* ]]; then
    [ -x "$candidate" ] || return 1
    printf '%s\n' "$candidate"
    return 0
  fi
  local resolved
  resolved="$(command -v "$candidate" 2>/dev/null || true)"
  if [ -z "$resolved" ]; then
    return 1
  fi
  printf '%s\n' "$resolved"
}

python_has_module() {
  local py="$1"
  local module="$2"
  "$py" - <<'PY' "$module" >/dev/null 2>&1
import importlib.util
import sys

name = sys.argv[1]
raise SystemExit(0 if importlib.util.find_spec(name) else 1)
PY
}

python_has_modules() {
  local py="$1"
  shift || true
  local module
  for module in "$@"; do
    python_has_module "$py" "$module" || return 1
  done
}

cohere_hf_auth_state() {
  local py="${COHERE_PYTHON:-}"
  if [ -z "$py" ] || ! python_has_module "$py" huggingface_hub; then
    printf 'UNKNOWN\n'
    return 0
  fi

  "$py" - <<'PY' 2>/dev/null || printf 'UNKNOWN\n'
from huggingface_hub import HfApi

try:
    who = HfApi().whoami()
    token = who.get("auth", {}).get("accessToken", {})
    role = token.get("role")
    fine = token.get("fineGrained", {})
    if role == "fineGrained" and fine.get("canReadGatedRepos") is False:
        print("INSUFFICIENT_PUBLIC_GATED_SCOPE")
    else:
        print("OK")
except Exception:
    print("UNKNOWN")
PY
}

resolve_python_with_module() {
  local module="$1"
  shift
  local item resolved
  for item in "$@"; do
    resolved="$(resolve_cmd_or_path "$item" || true)"
    [ -n "$resolved" ] || continue
    if python_has_module "$resolved" "$module"; then
      printf '%s\n' "$resolved"
      return 0
    fi
  done
  return 1
}

cpp_coreml_encoder_path_for_model() {
  local model_path="${1:-}"
  [ -n "$model_path" ] || return 1

  local base="${model_path%.*}"
  case "$base" in
    *-q[0-9]_[0-9])
      base="${base%-q[0-9]_[0-9]}"
      ;;
  esac

  printf '%s-encoder.mlmodelc\n' "$base"
}

resolve_cohere_cached_model_path() {
  local repo_id="${1:-CohereLabs/cohere-transcribe-03-2026}"
  local model_root=""
  case "$repo_id" in
    "CohereLabs/cohere-transcribe-03-2026")
      model_root="${HOME}/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-03-2026"
      ;;
    *)
      return 1
      ;;
  esac

  [ -d "${model_root}/snapshots" ] || return 1

  local ref_path snapshot_ref snapshot_path
  ref_path="${model_root}/refs/main"
  if [ -f "$ref_path" ]; then
    snapshot_ref="$(tr -d '\r\n' < "$ref_path")"
    snapshot_path="${model_root}/snapshots/${snapshot_ref}"
    if [ -n "$snapshot_ref" ] && [ -d "$snapshot_path" ]; then
      printf '%s\n' "$snapshot_path"
      return 0
    fi
  fi

  snapshot_path="$(find "${model_root}/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | LC_ALL=C sort | tail -n 1)"
  [ -n "$snapshot_path" ] || return 1
  printf '%s\n' "$snapshot_path"
}

cohere_model_ready() {
  local path="${1:-}"
  [ -d "$path" ] || return 1
  [ -f "${path}/config.json" ] || return 1
}

resolve_cohere_model_source() {
  if [ -n "${COHERE_MODEL_REPO:-}" ]; then
    if [[ "$COHERE_MODEL_REPO" == /* ]]; then
      cohere_model_ready "$COHERE_MODEL_REPO" && printf '%s\n' "$COHERE_MODEL_REPO" && return 0
    else
      case "$COHERE_MODEL_REPO" in
        "CohereLabs/cohere-transcribe-03-2026")
          ;;
        *)
          printf '%s\n' "$COHERE_MODEL_REPO"
          return 0
          ;;
      esac
    fi
  fi

  local -a local_candidates=(
    "${PROJECT_ROOT}/models/cohere-transcribe-03-2026"
    "${PROJECT_ROOT}/cohere-transcribe-03-2026"
    "${PROJECT_ROOT}/../models/cohere-transcribe-03-2026"
    "${SCRIPT_DIR}/models/cohere-transcribe-03-2026"
  )
  local candidate
  for candidate in "${local_candidates[@]}"; do
    if cohere_model_ready "$candidate"; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done

  resolve_cohere_cached_model_path "CohereLabs/cohere-transcribe-03-2026" || true
}

ensure_runtime_defaults() {
  local -a cohere_candidates=(
    "$COHERE_PYTHON"
    "${PROJECT_ROOT}/.venv_cohere/bin/python"
    "${PROJECT_ROOT}/.venv/bin/python"
    "${PROJECT_ROOT}/.venv_mlx/bin/python"
    "${PROJECT_ROOT}/../transcribe-gui-v5/.venv_cohere/bin/python"
    "${PROJECT_ROOT}/../.venv_cohere/bin/python"
    "${PROJECT_ROOT}/../.venv/bin/python"
    "${PROJECT_ROOT}/../.venv_mlx/bin/python"
    "${SCRIPT_DIR}/.venv_cohere/bin/python"
    "${SCRIPT_DIR}/.venv/bin/python"
    "${SCRIPT_DIR}/.venv_mlx/bin/python"
    "${HOME}/asr/.venv/bin/python"
    "python3"
    "python"
  )
  local -a mlx_candidates=(
    "$MLX_PYTHON"
    "${PROJECT_ROOT}/.venv_mlx/bin/python"
    "${PROJECT_ROOT}/.venv/bin/python"
    "${PROJECT_ROOT}/../.venv_mlx/bin/python"
    "${PROJECT_ROOT}/../.venv/bin/python"
    "${SCRIPT_DIR}/.venv_mlx/bin/python"
    "${HOME}/.venv_mlx/bin/python"
    "python3"
    "python"
  )
  local candidate resolved
  for candidate in "${cohere_candidates[@]}"; do
    resolved="$(resolve_cmd_or_path "$candidate" || true)"
    [ -n "$resolved" ] || continue
    if python_has_modules "$resolved" mlx mlx_audio mlx_lm sentencepiece soundfile sounddevice miniaudio pyloudnorm librosa huggingface_hub; then
      COHERE_PYTHON="$resolved"
      break
    fi
  done

  MLX_PYTHON="$(resolve_python_with_module mlx_whisper "${mlx_candidates[@]}" || true)"

  if [ -z "$COHERE_PYTHON" ] && [ -n "$MLX_PYTHON" ]; then
    COHERE_PYTHON="$MLX_PYTHON"
  fi

  local resolved_cohere_source
  resolved_cohere_source="$(resolve_cohere_model_source || true)"
  if [ -n "$resolved_cohere_source" ]; then
    COHERE_MODEL_REPO="$resolved_cohere_source"
  fi

  if [ -z "$CPP_MODEL" ]; then
    local -a cpp_model_candidates=(
      "${PROJECT_ROOT}/models/ggml-large-v3-turbo-q4_0.bin"
      "${PROJECT_ROOT}/models/ggml-large-v3-turbo-q5_0.bin"
      "${PROJECT_ROOT}/distribution/assets/models/ggml-large-v3-turbo-q5_0.bin"
      "${PROJECT_ROOT}/dist/macos/Transcribe Media.app/Contents/Resources/models/ggml-large-v3-turbo-q5_0.bin"
      "${PROJECT_ROOT}/dist/macos/Transcribe Media.app/Contents/Resources/models/ggml-large-v3-turbo-q4_0.bin"
      "${PROJECT_ROOT}/distribution/assets/models/ggml-large-v3-turbo.bin"
      "${HOME}/Library/Application Support/alt/models/whisper-cpp/ggml-large-v3-turbo-q4_0.bin"
      "${HOME}/Library/Application Support/alt/models/whisper-cpp/ggml-large-v3-turbo-q5_0.bin"
    )
    local c
    for c in "${cpp_model_candidates[@]}"; do
      if [ -f "$c" ]; then
        CPP_MODEL="$c"
        break
      fi
    done
  fi

  if [ -z "$WHISPER_CLI" ]; then
    local -a whisper_cli_candidates=(
      "${PROJECT_ROOT}/tmp/whisper.cpp-dist/build-macos-release/bin/whisper-cli"
      "${PROJECT_ROOT}/dist/macos/Transcribe Media.app/Contents/Resources/bin/whisper-cli"
      "whisper-cli"
    )
    local c
    for c in "${whisper_cli_candidates[@]}"; do
      WHISPER_CLI="$(resolve_cmd_or_path "$c" || true)"
      if [ -n "$WHISPER_CLI" ]; then
        break
      fi
    done
  fi

  if [ -z "$CPP_CORE" ]; then
    local -a cpp_core_candidates=(
      "/Applications/Alt.app/Contents/Resources/app.asar.unpacked/node_modules/@whisper-cpp-node/core"
      "${HOME}/Applications/Alt.app/Contents/Resources/app.asar.unpacked/node_modules/@whisper-cpp-node/core"
    )
    local c
    for c in "${cpp_core_candidates[@]}"; do
      if [ -f "$c/dist/index.js" ]; then
        CPP_CORE="$c"
        break
      fi
    done
  fi

  if [ -z "$CPP_COREML_ENCODER" ] && [ -n "$CPP_MODEL" ]; then
    local coreml_candidate
    coreml_candidate="$(cpp_coreml_encoder_path_for_model "$CPP_MODEL" || true)"
    if [ -n "$coreml_candidate" ] && [ -d "$coreml_candidate" ]; then
      CPP_COREML_ENCODER="$coreml_candidate"
    fi
  fi
}

print_doctor() {
ensure_runtime_defaults
apply_cohere_profile
  echo "doctor: script=${SCRIPT_PATH}"
  echo "doctor: script_dir=${SCRIPT_DIR}"
  echo "doctor: project_root=${PROJECT_ROOT}"
  echo "doctor: PATH=${PATH}"

  local cmd
  for cmd in ffmpeg ffprobe node python3; do
    if command -v "$cmd" >/dev/null 2>&1; then
      echo "doctor: ${cmd}=$(command -v "$cmd")"
    else
      echo "doctor: ${cmd}=NOT_FOUND"
    fi
  done

  if [ -n "$COHERE_PYTHON" ]; then
    echo "doctor: COHERE_PYTHON=${COHERE_PYTHON}"
    if python_has_modules "$COHERE_PYTHON" mlx mlx_audio mlx_lm sentencepiece soundfile sounddevice miniaudio pyloudnorm librosa huggingface_hub; then
      echo "doctor: cohere_runtime=OK"
    else
      echo "doctor: cohere_runtime=MISSING"
    fi
  else
    echo "doctor: COHERE_PYTHON=NOT_FOUND"
  fi

  echo "doctor: COHERE_MODEL_REPO=${COHERE_MODEL_REPO}"
  if [[ "$COHERE_MODEL_REPO" == /* ]]; then
    if cohere_model_ready "$COHERE_MODEL_REPO"; then
      echo "doctor: cohere_model_path=OK"
    else
      echo "doctor: cohere_model_path=MISSING"
    fi
  else
    echo "doctor: cohere_model_source=HF_REPO"
    if [ -f "${HOME}/.cache/huggingface/token" ] || [ -f "${HOME}/.huggingface/token" ] || [ -n "${HF_TOKEN:-}" ]; then
      local auth_state="UNKNOWN"
      auth_state="$(cohere_hf_auth_state)"
      case "$auth_state" in
        OK)
          echo "doctor: huggingface_auth=OK"
          ;;
        INSUFFICIENT_PUBLIC_GATED_SCOPE)
          echo "doctor: huggingface_auth=INSUFFICIENT_PUBLIC_GATED_SCOPE"
          ;;
        *)
          echo "doctor: huggingface_auth=TOKEN_PRESENT"
          ;;
      esac
    else
      echo "doctor: huggingface_auth=MISSING"
    fi
  fi

  echo "doctor: CPP_MODEL=${CPP_MODEL:-NOT_FOUND}"
  echo "doctor: WHISPER_CLI=${WHISPER_CLI:-NOT_FOUND}"
  echo "doctor: CPP_CORE=${CPP_CORE:-NOT_FOUND}"
  echo "doctor: CPP_COREML_ENCODER=${CPP_COREML_ENCODER:-NOT_FOUND}"
}

expand_input_args() {
  local raw
  local -a expanded=()

  for raw in "$@"; do
    if [[ "$raw" == *,* ]]; then
      local -a parts=()
      IFS=',' read -r -a parts <<< "$raw"
      local p
      for p in "${parts[@]}"; do
        # trim leading/trailing whitespace
        p="${p#"${p%%[![:space:]]*}"}"
        p="${p%"${p##*[![:space:]]}"}"
        [ -n "$p" ] && expanded+=("$p")
      done
    else
      expanded+=("$raw")
    fi
  done

  printf '%s\0' "${expanded[@]}"
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "필수 명령이 없습니다: $1 (PATH=$PATH)" >&2
    exit 1
  fi
}

emit_progress() {
  local p="${1:-0}"
  if ! [[ "$p" =~ ^[0-9]+$ ]]; then
    return
  fi
  if [ "$p" -lt 0 ]; then
    p=0
  fi
  if [ "$p" -gt 100 ]; then
    p=100
  fi
  echo "__PROGRESS__:${p}"
}

emit_detail() {
  local msg="${1:-}"
  [ -n "$msg" ] || return 0
  echo "__DETAIL__:${msg}"
}

check_mlx_available() {
  if [ "${COHERE_HEALTH_CACHE:-}" = "1" ]; then
    return 0
  fi
  if [ "${COHERE_HEALTH_CACHE:-}" = "0" ]; then
    return 1
  fi

  if [ ! -x "$COHERE_PYTHON" ]; then
    COHERE_HEALTH_CACHE="0"
    return 1
  fi

  if "$COHERE_PYTHON" - <<'PY' >/dev/null 2>&1
import importlib.util
import mlx.core as mx

required = ["mlx_audio", "mlx_lm", "sentencepiece", "soundfile", "sounddevice", "miniaudio", "pyloudnorm", "librosa", "huggingface_hub"]
if not all(importlib.util.find_spec(name) for name in required):
    raise SystemExit(1)
_ = mx.default_device()
raise SystemExit(0)
PY
  then
    COHERE_HEALTH_CACHE="1"
    return 0
  fi

  COHERE_HEALTH_CACHE="0"
  return 1
}

has_audio_stream() {
  local input="$1"
  local probe
  probe="$(ffprobe -v error -select_streams a -show_entries stream=index -of csv=p=0 "$input" 2>/dev/null || true)"
  [ -n "$probe" ]
}

choose_output_paths() {
  local out_dir="$1"
  local stem="$2"
  local lang_tag="$3"
  local idx=0
  local candidate_stem
  local md

  while true; do
    if [ "$idx" -eq 0 ]; then
      candidate_stem="$stem"
    else
      candidate_stem="${stem}_${idx}"
    fi
    md="${out_dir}/${candidate_stem}_transcript_${lang_tag}.md"
    if [ ! -e "$md" ]; then
      CHOSEN_OUT_MD="$md"
      return 0
    fi
    idx=$((idx + 1))
  done
}

whisper_cli_available() {
  [ -n "$WHISPER_CLI" ] && [ -x "$WHISPER_CLI" ]
}

cpp_coreml_available() {
  [ -n "$CPP_COREML_ENCODER" ] && [ -d "$CPP_COREML_ENCODER" ]
}

cpp_gpu_runtime_label() {
  if cpp_coreml_available; then
    printf 'whisper.cpp,coreml+metal\n'
  else
    printf 'whisper.cpp,metal\n'
  fi
}

run_mlx_single() {
  local input="$1"
  local out_md="$2"
  local helper="${SCRIPT_DIR}/scripts/cohere_transcribe.py"
  local -a ffmpeg_args=()

  if [ ! -f "$helper" ]; then
    echo "Cohere helper 스크립트를 찾을 수 없습니다: $helper" >&2
    return 1
  fi

  if [ ! -x "$COHERE_PYTHON" ]; then
    echo "Cohere python 실행 파일이 없습니다: $COHERE_PYTHON" >&2
    return 1
  fi

  if [[ "$COHERE_MODEL_REPO" == /* ]] && ! cohere_model_ready "$COHERE_MODEL_REPO"; then
    echo "로컬 Cohere 모델 폴더를 찾을 수 없습니다: $COHERE_MODEL_REPO" >&2
    return 1
  fi

  if ! check_mlx_available; then
    echo "Cohere Apple Silicon 경로를 초기화하지 못했습니다. (mlx-audio/runtime 설치 또는 모델 접근 상태 확인 필요)" >&2
    return 1
  fi

  local stem tmp_wav
  stem="$(basename "$input")"
  stem="${stem%.*}"
  tmp_wav="$(mktemp "/tmp/${stem}_cohere_XXXXXX").wav"

  cleanup_tmp() {
    if [ -n "${tmp_wav:-}" ]; then
      rm -f "$tmp_wav" >/dev/null 2>&1 || true
    fi
  }
  trap cleanup_tmp EXIT INT TERM

  emit_progress 5
  emit_detail "오디오 추출 중"
  echo "[1/3] 오디오 추출 중..."
  if [ -n "${COHERE_AUDIO_FILTER:-}" ]; then
    ffmpeg_args=(-af "$COHERE_AUDIO_FILTER")
  fi
  ffmpeg -y -i "$input" -vn "${ffmpeg_args[@]}" -ar 16000 -ac 1 -c:a pcm_s16le "$tmp_wav" >/dev/null 2>&1

  emit_progress 12
  emit_detail "Cohere 준비 중"
  echo "[2/3] 음성 전사 중... (engine=cohere, model=$COHERE_MODEL_REPO, lang=$TRANSCRIBE_LANGUAGE)"
  HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 "$COHERE_PYTHON" "$helper" \
    "$tmp_wav" \
    "$out_md" \
    "$COHERE_MODEL_REPO" \
    "$TRANSCRIBE_LANGUAGE" \
    "$COHERE_MAX_NEW_TOKENS" \
    "$COHERE_PUNCTUATION"
}

run_cpp_single_cli() {
  local input="$1"
  local out_md="$2"
  local use_gpu="$3"
  local label="$4"

  if [ ! -x "$WHISPER_CLI" ]; then
    echo "whisper-cli 실행 파일이 없습니다: $WHISPER_CLI" >&2
    return 1
  fi
  if [ ! -f "$CPP_MODEL" ]; then
    echo "모델 파일을 찾을 수 없습니다: $CPP_MODEL" >&2
    return 1
  fi

  local stem tmp_dir tmp_wav tmp_txt tmp_log
  stem="$(basename "$input")"
  stem="${stem%.*}"
  tmp_dir="$(mktemp -d "/tmp/${stem}_cpp_XXXXXX")"
  tmp_wav="${tmp_dir}/audio.wav"
  tmp_txt="${tmp_dir}/segments.txt"
  tmp_log="${tmp_dir}/whisper.log"

  cleanup_tmp() {
    if [ -n "${tmp_dir:-}" ]; then
      rm -rf "$tmp_dir" >/dev/null 2>&1 || true
    fi
  }
  trap cleanup_tmp EXIT INT TERM

  emit_progress 5
  echo "[1/3] 오디오 추출 중..."
  ffmpeg -y -i "$input" -vn -ar 16000 -ac 1 -c:a pcm_s16le "$tmp_wav" >/dev/null 2>&1

  local duration_ms
  duration_ms="$(ffprobe -v error -show_entries format=duration -of default=nk=1:nw=1 "$tmp_wav" 2>/dev/null | awk '{ printf "%d", $1 * 1000 }')"
  if [ -z "$duration_ms" ] || [ "$duration_ms" -le 0 ]; then
    duration_ms=1
  fi

  emit_progress 15
  emit_detail "전사 시작"
  echo "[2/3] 음성 전사 중... (engine=$label, model=$(basename "$CPP_MODEL"), lang=$TRANSCRIBE_LANGUAGE)"

  local last_progress=15
  local heartbeat_pid=""
  heartbeat() {
    while true; do
      sleep 20
      echo "__PROGRESS__:${last_progress}"
      echo "__DETAIL__:전사 진행 중"
    done
  }
  heartbeat &
  heartbeat_pid="$!"

  local -a cmd=("$WHISPER_CLI" "-m" "$CPP_MODEL" "-f" "$tmp_wav" "-t" "$CPP_THREADS")
  if [ "$use_gpu" != "true" ]; then
    cmd+=("-ng")
  fi
  if [ "$TRANSCRIBE_LANGUAGE" = "auto" ] || [ "$TRANSCRIBE_LANGUAGE" = "detect" ]; then
    cmd+=("-l" "auto")
  else
    cmd+=("-l" "$TRANSCRIBE_LANGUAGE")
  fi

  set +e
  "${cmd[@]}" 2>&1 | tee "$tmp_log" | while IFS= read -r line; do
    if [[ "$line" =~ ^\[([0-9]{2}:[0-9]{2}:[0-9]{2}[.,][0-9]{3})[[:space:]]+\-\-\>[[:space:]]+([0-9]{2}:[0-9]{2}:[0-9]{2}[.,][0-9]{3})\][[:space:]]*(.*)$ ]]; then
      local end_ts text end_ms pct raw_ts hh mm ss msec
      end_ts="${BASH_REMATCH[2]}"
      text="${BASH_REMATCH[3]}"
      raw_ts="${end_ts/,/.}"
      IFS=':.' read -r hh mm ss msec <<< "$raw_ts"
      end_ms=$((10#$hh * 3600000 + 10#$mm * 60000 + 10#$ss * 1000 + 10#$msec))
      pct=$((20 + (end_ms * 78 / duration_ms)))
      if [ "$pct" -gt 98 ]; then
        pct=98
      fi
      if [ "$pct" -gt "$last_progress" ]; then
        last_progress="$pct"
        echo "__PROGRESS__:${last_progress}"
      fi
      echo "__DETAIL__:전사 진행 중"
      text="${text#"${text%%[![:space:]]*}"}"
      text="${text%"${text##*[![:space:]]}"}"
      if [ -n "$text" ]; then
        printf '%s\n' "$text" >> "$tmp_txt"
      fi
    elif [[ "$line" == *"whisper_full_parallel"* ]] || [[ "$line" == *"system_info"* ]] || [[ "$line" == *"Core ML model loaded"* ]] || [[ "$line" == *"loading Core ML model"* ]]; then
      :
    elif [ -n "$line" ]; then
      echo "$line"
    fi
  done
  local rc="${PIPESTATUS[0]}"
  set -e

  if [ -n "$heartbeat_pid" ]; then
    kill "$heartbeat_pid" >/dev/null 2>&1 || true
    wait "$heartbeat_pid" 2>/dev/null || true
  fi

  if [ "$rc" -ne 0 ]; then
    echo "whisper.cpp 전사 실패 (exit=${rc})" >&2
    [ -f "$tmp_log" ] && tail -n 40 "$tmp_log" >&2 || true
    return "$rc"
  fi

  emit_progress 99
  emit_detail "결과 저장 중"
  {
    printf '# Transcript\n\n'
    if [ -f "$tmp_txt" ]; then
      while IFS= read -r line; do
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [ -n "$line" ] || continue
        printf -- '- %s\n' "$line"
      done < "$tmp_txt"
    fi
  } > "$out_md"
  emit_progress 100
}

run_cpp_single() {
  local input="$1"
  local out_md="$2"
  local use_gpu="$3"
  local use_coreml="$4"
  local label="$5"

  if whisper_cli_available; then
    run_cpp_single_cli "$input" "$out_md" "$use_gpu" "$label"
    return $?
  fi

  require_cmd node

  if [ ! -f "$CPP_MODEL" ]; then
    echo "모델 파일을 찾을 수 없습니다: $CPP_MODEL" >&2
    return 1
  fi

  if [ ! -f "$CPP_CORE/dist/index.js" ]; then
    echo "whisper-cpp node core 모듈을 찾을 수 없습니다: $CPP_CORE" >&2
    return 1
  fi

  local stem tmp_wav
  stem="$(basename "$input")"
  stem="${stem%.*}"
  tmp_wav="$(mktemp "/tmp/${stem}_cpp_XXXXXX").wav"

  cleanup_tmp() {
    if [ -n "${tmp_wav:-}" ]; then
      rm -f "$tmp_wav" >/dev/null 2>&1 || true
    fi
  }
  trap cleanup_tmp EXIT INT TERM

  emit_progress 5
  echo "[1/3] 오디오 추출 중..."
  ffmpeg -y -i "$input" -vn -ar 16000 -ac 1 -c:a pcm_s16le "$tmp_wav" >/dev/null 2>&1

  emit_progress 15
  echo "[2/3] 음성 전사 중... (engine=$label, lang=$TRANSCRIBE_LANGUAGE)"
  node - <<'JS' "$tmp_wav" "$CPP_MODEL" "$CPP_CORE" "$out_md" "$use_gpu" "$use_coreml" "$CPP_THREADS" "$TRANSCRIBE_LANGUAGE"
const fs = require("fs");
const { execSync } = require("child_process");
const [wav, model, corePath, outMd, useGpuArg, useCoremlArg, cppThreadsArg, languageArg] = process.argv.slice(2);
const { createWhisperContext, transcribeAsync } = require(corePath);

(async () => {
  const durationMs = Math.floor(Number(execSync(`ffprobe -v error -show_entries format=duration -of default=nk=1:nw=1 "${wav}"`).toString().trim()) * 1000);
  const chunkMs = 300000;
  const nThreads = Number(cppThreadsArg || "8") || 8;
  const lang = String(languageArg || "ko").trim().toLowerCase();
  const denom = Math.max(durationMs, 1);
  let lastPct = 15;

  console.log(`__PROGRESS__:${lastPct}`);
  const hb = setInterval(() => {
    console.log(`__PROGRESS__:${lastPct}`);
  }, 20000);

  const ctx = createWhisperContext({
    model,
    use_gpu: useGpuArg === "true",
    use_coreml: useCoremlArg === "true",
    no_prints: true,
  });

  const lines = [];

  try {
    for (let offset = 0; offset < durationMs; offset += chunkMs) {
      const d = Math.min(chunkMs, durationMs - offset);
      const req = {
        fname_inp: wav,
        no_context: true,
        split_on_word: true,
        beam_size: 1,
        temperature: 0,
        n_threads: nThreads,
        n_processors: 1,
        offset_ms: offset,
        duration_ms: d,
      };

      if (lang && lang !== "auto" && lang !== "detect") {
        req.language = lang;
      }

      const res = await transcribeAsync(ctx, req);

      for (const [, , txt] of res.segments) {
        const t = (txt || "").trim();
        if (!t) continue;
        lines.push(t);
      }

      const doneMs = Math.min(offset + d, durationMs);
      const pct = Math.min(98, 15 + Math.floor((doneMs / denom) * 83));
      if (pct > lastPct) {
        lastPct = pct;
        console.log(`__PROGRESS__:${pct}`);
      }
    }
  } finally {
    clearInterval(hb);
    ctx.free();
  }

  const mdBody = "# Transcript\n\n" + lines.map(x => `- ${x}`).join("\n");
  fs.writeFileSync(outMd, mdBody, "utf8");
  console.log("__PROGRESS__:99");
})();
JS
}

run_auto_single() {
  local input="$1"
  local out_md="$2"

  if run_mlx_single "$input" "$out_md"; then
    return 0
  fi

  echo "Cohere 전사 실패, whisper.cpp(CPU) 경로로 재시도합니다."
  run_cpp_single "$input" "$out_md" "false" "false" "whisper.cpp,cpu"
}

run_single() {
  local selected_engine="$1"
  local input="$2"

  ensure_runtime_defaults
  require_cmd ffprobe

  if [ ! -f "$input" ]; then
    echo "입력 파일을 찾을 수 없습니다: $input" >&2
    return 1
  fi

  if ! has_audio_stream "$input"; then
    echo "오디오 스트림이 없는 파일입니다: $input" >&2
    return 1
  fi

  local base stem out_dir out_md
  local lang_tag
  base="$(basename "$input")"
  stem="${base%.*}"
  out_dir="$(dirname "$input")"
  if [ -n "$TRANSCRIBE_OUTPUT_DIR" ]; then
    out_dir="$TRANSCRIBE_OUTPUT_DIR"
    if ! mkdir -p "$out_dir"; then
      echo "출력 폴더를 만들 수 없습니다: $out_dir" >&2
      return 1
    fi
  fi
  lang_tag="$(printf '%s' "$TRANSCRIBE_LANGUAGE" | tr -cs '[:alnum:]_-' '_' | sed -e 's/^_//' -e 's/_$//')"
  if [ -z "$lang_tag" ]; then
    lang_tag="ko"
  fi
  if [ -n "$TRANSCRIBE_OUTPUT_DIR" ]; then
    CHOSEN_OUT_MD=""
    choose_output_paths "$out_dir" "$stem" "$lang_tag"
    out_md="$CHOSEN_OUT_MD"
  else
    out_md="${out_dir}/${stem}_transcript_${lang_tag}.md"
  fi

  emit_progress 1
  echo "[0/3] 작업 시작중..."

  case "$selected_engine" in
    hybrid)
      # Single file에서 hybrid는 auto와 동일하게 처리
      selected_engine="auto"
      ;;
  esac

  # If the Cohere path is unavailable, proactively avoid repeated crashy retries.
  case "$selected_engine" in
    mlx|auto)
      if ! check_mlx_available; then
        if [ "$selected_engine" = "mlx" ]; then
          echo "Cohere Apple Silicon 경로를 사용할 수 없습니다. mlx 모드에서는 CPU 폴백 없이 중단합니다." >&2
          return 1
        fi
        echo "Cohere 경로를 사용할 수 없어 engine=auto 를 engine=cpp 로 전환합니다."
        selected_engine="cpp"
      fi
      ;;
  esac

  case "$selected_engine" in
    mlx)
      run_mlx_single "$input" "$out_md"
      ;;
    cpp)
      run_cpp_single "$input" "$out_md" "false" "false" "whisper.cpp,cpu"
      ;;
    cpp_ane)
      run_cpp_single "$input" "$out_md" "true" "true" "$(cpp_gpu_runtime_label)"
      ;;
    auto)
      run_auto_single "$input" "$out_md"
      ;;
    *)
      echo "지원하지 않는 TRANSCRIBE_ENGINE 입니다: $selected_engine (hybrid|auto|mlx|cpp_ane|cpp)" >&2
      return 1
      ;;
  esac

  emit_progress 100
  echo "[3/3] 완료"
  echo "$out_md"
}

normalize_batch_engine_for_host() {
  case "$ENGINE" in
    hybrid)
      if ! check_mlx_available; then
        echo "Cohere 경로를 사용할 수 없어 hybrid에서 Cohere 워커를 비활성화합니다."
        MLX_WORKERS=0
        if [ "$CPU_WORKERS" -eq 0 ] && [ "$ANE_WORKERS" -eq 0 ]; then
          if cpp_coreml_available; then
            ANE_WORKERS=1
          else
            CPU_WORKERS=1
          fi
        fi
      fi
      ;;
    mlx)
      if ! check_mlx_available; then
        echo "Cohere Apple Silicon 경로를 사용할 수 없습니다. mlx 모드에서는 CPU 폴백 없이 중단합니다." >&2
        return 1
      fi
      ;;
    auto)
      if ! check_mlx_available; then
        echo "Cohere 경로를 사용할 수 없어 engine=auto 를 engine=cpp 로 전환합니다."
        ENGINE="cpp"
        if [ "$CPU_WORKERS" -eq 0 ]; then
          CPU_WORKERS=1
        fi
      fi
      ;;
  esac

  return 0
}

apply_medium_queue_profile() {
  local input_count="$1"
  if [ "$ENGINE" != "hybrid" ]; then
    return 0
  fi

  if [ "$input_count" -ge 4 ] && [ "$input_count" -le 9 ]; then
    if [ "$USER_SET_MLX_WORKERS" -eq 0 ]; then
      MLX_WORKERS=2
    fi
    if whisper_cli_available; then
      if [ "$USER_SET_CPU_WORKERS" -eq 0 ]; then
        CPU_WORKERS=1
      fi
      if [ "$USER_SET_ANE_WORKERS" -eq 0 ]; then
        if cpp_coreml_available; then
          ANE_WORKERS=1
        else
          ANE_WORKERS=0
        fi
      fi
    fi
    if [ "$USER_SET_MAX_WORKERS" -eq 0 ]; then
      local suggested=$((MLX_WORKERS + CPU_WORKERS + ANE_WORKERS))
      if [ "$suggested" -lt 2 ]; then
        suggested=2
      fi
      if [ "$suggested" -gt 4 ]; then
        suggested=4
      fi
      TRANSCRIBE_MAX_WORKERS="$suggested"
    fi
    echo "중간 배치 하이브리드 프로필 적용: mlx=${MLX_WORKERS}, cpu=${CPU_WORKERS}, ane=${ANE_WORKERS}, max=${TRANSCRIBE_MAX_WORKERS}"
  fi

  return 0
}

apply_whispercpp_queue_profile() {
  local input_count="$1"

  case "$ENGINE" in
    cpp_ane)
      if [ "$USER_SET_ANE_WORKERS" -eq 0 ]; then
        if [ "$input_count" -ge 2 ]; then
          ANE_WORKERS=2
        else
          ANE_WORKERS=1
        fi
      fi
      if [ "$USER_SET_MAX_WORKERS" -eq 0 ]; then
        if [ "$input_count" -ge 2 ]; then
          TRANSCRIBE_MAX_WORKERS=2
        else
          TRANSCRIBE_MAX_WORKERS=1
        fi
      fi
      echo "whisper.cpp Metal/CoreML 프로필 적용: ane=${ANE_WORKERS}, max=${TRANSCRIBE_MAX_WORKERS}"
      ;;
    cpp)
      if [ "$USER_SET_CPU_WORKERS" -eq 0 ]; then
        if [ "$input_count" -ge 2 ]; then
          CPU_WORKERS=2
        else
          CPU_WORKERS=1
        fi
      fi
      if [ "$USER_SET_MAX_WORKERS" -eq 0 ]; then
        if [ "$input_count" -ge 2 ]; then
          TRANSCRIBE_MAX_WORKERS=2
        else
          TRANSCRIBE_MAX_WORKERS=1
        fi
      fi
      echo "whisper.cpp CPU 프로필 적용: cpu=${CPU_WORKERS}, max=${TRANSCRIBE_MAX_WORKERS}"
      ;;
  esac

  return 0
}

apply_large_queue_profile() {
  local input_count="$1"
  if [ "$ENGINE" != "hybrid" ]; then
    return 0
  fi

  if [ "$input_count" -ge 20 ]; then
    if [ "$USER_SET_MLX_WORKERS" -eq 0 ]; then
      MLX_WORKERS=2
    fi
    if [ "$USER_SET_CPU_WORKERS" -eq 0 ]; then
      CPU_WORKERS=1
    fi
    if [ "$USER_SET_ANE_WORKERS" -eq 0 ]; then
      if cpp_coreml_available; then
        ANE_WORKERS=1
      else
        ANE_WORKERS=0
      fi
    fi
    if [ "$USER_SET_MAX_WORKERS" -eq 0 ]; then
      TRANSCRIBE_MAX_WORKERS=4
    fi
    echo "대용량 대기열 안정화 프로필 적용: mlx=${MLX_WORKERS}, cpu=${CPU_WORKERS}, ane=${ANE_WORKERS}, max=${TRANSCRIBE_MAX_WORKERS}"
  elif [ "$input_count" -ge 10 ]; then
    if [ "$USER_SET_MAX_WORKERS" -eq 0 ]; then
      TRANSCRIBE_MAX_WORKERS=5
    fi
  fi

  return 0
}

apply_small_queue_profile() {
  local input_count="$1"
  if [ "$ENGINE" != "hybrid" ]; then
    return 0
  fi

  # For very small batches, pure MLX is usually faster than mixing CPU/ANE workers.
  if [ "$input_count" -le 3 ]; then
    if [ "$USER_SET_CPU_WORKERS" -eq 0 ]; then
      CPU_WORKERS=0
    fi
    if [ "$USER_SET_ANE_WORKERS" -eq 0 ]; then
      ANE_WORKERS=0
    fi
    if [ "$USER_SET_MLX_WORKERS" -eq 0 ]; then
      if [ "$input_count" -le 1 ]; then
        MLX_WORKERS=1
      elif [ "$input_count" -eq 2 ]; then
        MLX_WORKERS=2
      else
        MLX_WORKERS=3
      fi
    fi
    if [ "$USER_SET_MAX_WORKERS" -eq 0 ]; then
      TRANSCRIBE_MAX_WORKERS="$MLX_WORKERS"
    fi
    echo "소량 배치 가속 프로필 적용: mlx=${MLX_WORKERS}, cpu=${CPU_WORKERS}, ane=${ANE_WORKERS}, max=${TRANSCRIBE_MAX_WORKERS}"
  fi

  return 0
}

main_batch() {
  if [ "$#" -lt 1 ]; then
    usage
    exit 1
  fi

  ensure_runtime_defaults
  require_cmd python3

  if [ ! -f "$SCHEDULER" ]; then
    echo "스케줄러 파일을 찾을 수 없습니다: $SCHEDULER" >&2
    exit 1
  fi

  local -a inputs=()
  while IFS= read -r -d '' item; do
    inputs+=("$item")
  done < <(expand_input_args "$@")

  if [ "${#inputs[@]}" -lt 1 ]; then
    usage
    exit 1
  fi

  apply_whispercpp_queue_profile "${#inputs[@]}"
  apply_medium_queue_profile "${#inputs[@]}"
  apply_small_queue_profile "${#inputs[@]}"
  apply_large_queue_profile "${#inputs[@]}"

  if ! normalize_batch_engine_for_host; then
    exit 1
  fi

  python3 "$SCHEDULER" \
    --script "$SCRIPT_PATH" \
    --engine "$ENGINE" \
    --mlx-workers "$MLX_WORKERS" \
    --cpu-workers "$CPU_WORKERS" \
    --ane-workers "$ANE_WORKERS" \
    --max-workers "$TRANSCRIBE_MAX_WORKERS" \
    --idle-timeout-sec "$TRANSCRIBE_IDLE_TIMEOUT_SEC" \
    --max-retries "$TRANSCRIBE_MAX_RETRIES" \
    --kill-grace-sec "$TRANSCRIBE_KILL_GRACE_SEC" \
    -- "${inputs[@]}"
}

if [ "${1:-}" = "--single" ]; then
  shift
  if [ "$#" -lt 2 ]; then
    usage
    exit 1
  fi
  engine_arg="$1"
  shift
  file_arg="$1"
  run_single "$engine_arg" "$file_arg"
  exit $?
fi

if [ "${1:-}" = "--doctor" ]; then
  print_doctor
  exit 0
fi

main_batch "$@"
