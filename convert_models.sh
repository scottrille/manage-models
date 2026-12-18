#!/usr/bin/env bash
# convert_models.sh: build GGUF and MLX quants of the models in models.json
#
# This tool must be run from a Mac because MLX conversion requires Apple
# silicon. The model library folder (the one manage_models.py downloads into)
# must be reachable from that Mac: if it lives on a network share or an
# external drive, mount it first.
#
# Usage:
#   ./convert_models.sh [--dest DIR] COMMAND
#
#   --dest DIR   The model library folder that holds the source models. It is
#                required by every command that converts a model and has no
#                default; setting $MODELS_DEST works too. Source folders are
#                looked up in its models.json through manage_models.py, which
#                must sit next to this script.
#
# Commands:
#   setup        one time: build llama.cpp, create Python envs
#   setup-glm    one time: llama.cpp build that can RUN GLM-5.3-Flash
#   wired [GB]   raise the GPU memory limit (resets at reboot). The default is
#                90% of the installed memory.
#   qwen27b      GGUF Q8_0/Q6_K/Q4_K_M + mmproj, MLX 8/4-bit
#   flashnext    GGUF Q8_0 + mmproj, MLX 6-bit
#   glmflash     MLX 4-bit (the GGUF comes prebuilt from Unsloth)
#   all          qwen27b + flashnext + glmflash
#
#   mlx NAME BITS... [-g GROUP_SIZE] [--tool mlx_lm|mlx_vlm]
#       MLX build of any safetensors model in models.json. BITS: 2 3 4 5 6 8,
#       or bf16 for an unquantized MLX copy. GROUP_SIZE: 32, 64 (default) or 128.
#       The tool defaults to mlx_vlm for models with a vision config, else mlx_lm.
#       Output: <out>/NAME-MLX-<BITS>bit@<source version>, e.g.
#         ./convert_models.sh --dest /path/to/models mlx gemma-4-31B 8 4
#         -> converted/gemma-4-31B-MLX-8bit@2026-07-15-5bbc2fb
#            converted/gemma-4-31B-MLX-4bit@2026-07-15-5bbc2fb
#
# Environment:
#   MODELS_DEST  the model library folder, if --dest is not given
#   OUT          where the quants are written (default: <dest>/converted)
#   TOOLS        llama.cpp checkouts and Python envs (default: ~/llm-tools)
#
# Needs: Homebrew, then: brew install cmake git uv
#
# Approximate weight sizes. Whatever is left under the GPU memory limit is the
# room for context, so compare these with your machine's memory before loading:
#   Qwen3.8-27B         GGUF Q8_0 ~29 GB
#   Qwen3.8-Flash-Next  GGUF Q8_0 163 GB                    MLX 6-bit ~157 GB
#   GLM-5.3-Flash       GGUF UD-Q4_K_XL (Unsloth) 199.7 GB  MLX 4-bit ~180 GB
# Load one large model at a time unless two of them fit under the limit together.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DEST="${MODELS_DEST:-}"           # model library folder; required, no default
OUT="${OUT:-}"                    # where quants go; defaults to $DEST/converted
TOOLS="${TOOLS:-$HOME/llm-tools}" # llama.cpp checkouts + Python envs

LLAMA="$TOOLS/llama.cpp"
LLAMA_GLM="$TOOLS/llama.cpp-glm5next"
GGUF_PY="$LLAMA/.venv/bin/python"
MLX_PY="$TOOLS/mlx-env/bin/python"

MLX_USAGE="Usage: ./convert_models.sh mlx NAME BITS... [-g GROUP_SIZE] [--tool mlx_lm|mlx_vlm]"

# -------------------------------------------------------------------- helpers

die() { # <message>: a failure
  echo "ERROR: $*" >&2
  exit 1
}

bad_usage() { # <message>: a mistake on the command line
  echo "ERROR: $*" >&2
  exit 2
}

usage() { # print the comment block at the top of this file
  awk 'NR > 1 && /^#/ { print; next } NR > 1 { exit }' "$0"
}

# Every command that converts a model calls this first.
require_dest() {
  [[ -n "$DEST" ]] ||
    bad_usage "no model library folder given. Pass --dest DIR or set MODELS_DEST."
  [[ -d "$DEST" ]] || die "$DEST doesn't exist. Is the drive mounted?"
  OUT="${OUT:-$DEST/converted}"
}

# need <source dir>: it must be a downloaded safetensors model
need() {
  if [[ ! -f "$1/config.json" ]]; then
    echo "ERROR: no config.json in $1. Conversion needs a safetensors model;" >&2
    echo "       a GGUF-only repo can't be converted. (Not downloaded? ./manage_models.py sync)" >&2
    exit 1
  fi
  compgen -G "$1/*.safetensors" > /dev/null ||
    die "no .safetensors files in $1 (not downloaded? ./manage_models.py sync)"
}

# model_dir <name in models.json>: print the folder of the pinned version, e.g.
# <dest>/Qwen3.8-27B@2026-11-07-3756181. Fails if it isn't downloaded.
model_dir() {
  python3 "$SCRIPT_DIR/manage_models.py" path "$1" --dest "$DEST"
}

# ---------------------------------------------------------------------- setup

# build_llama <dir> <git url> [branch]
build_llama() {
  local dir="$1" url="$2" branch="${3:-}"

  if [[ -d "$dir" ]]; then
    git -C "$dir" pull --ff-only
  else
    git clone ${branch:+--branch "$branch"} "$url" "$dir"
  fi

  # Metal is on by default on Apple silicon.
  cmake -S "$dir" -B "$dir/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$dir/build" -j --target llama-quantize llama-server llama-cli
}

setup() {
  mkdir -p "$TOOLS"

  build_llama "$LLAMA" https://github.com/ggml-org/llama.cpp
  (
    cd "$LLAMA"
    uv venv --allow-existing .venv
    uv pip install --python .venv -r requirements.txt
  )

  # mlx-vlm from git: Flash-Next (qwen4_exp) support landed there before PyPI.
  uv venv --allow-existing "$TOOLS/mlx-env"
  uv pip install --python "$TOOLS/mlx-env" -U mlx mlx-lm "git+https://github.com/Blaizzy/mlx-vlm"

  echo "Setup done."
}

setup_glm() {
  # As of Unsloth's GLM-5.3-Flash guide, running its GGUFs needs Unsloth's
  # llama.cpp branch (upstream PR ggml-org #27754 was still open). Once mainline
  # supports glm5next, the regular build from 'setup' works and this is unneeded.
  mkdir -p "$TOOLS"
  build_llama "$LLAMA_GLM" https://github.com/unslothai/llama.cpp glm5next/upstream
  echo "GLM build ready: $LLAMA_GLM/build/bin/llama-server"
}

# wired [limit in GB]: let the GPU use more of the unified memory. macOS keeps
# the limit until the next reboot. With no argument the limit is 90% of the
# installed memory, which leaves the rest for the system.
wired() {
  local total_mb limit_mb
  total_mb=$(($(sysctl -n hw.memsize) / 1048576))

  if [[ -n "${1:-}" ]]; then
    [[ "$1" =~ ^[0-9]+$ ]] || bad_usage "wired takes a whole number of GB, not '$1'"
    limit_mb=$(($1 * 1024))
  else
    limit_mb=$((total_mb * 90 / 100))
  fi
  ((limit_mb < total_mb)) ||
    bad_usage "the limit must be below the installed memory ($((total_mb / 1024)) GB)"

  sudo sysctl iogpu.wired_limit_mb="$limit_mb"
  echo "GPU memory limit raised to $((limit_mb / 1024)) GB of $((total_mb / 1024)) GB until the next reboot."
}

# ----------------------------------------------------------------------- GGUF

# gguf <source dir> <name> <vision: 0|1> <quant types...>
gguf() {
  local src="$1" name="$2" vision="$3"
  shift 3

  local dir="$OUT/$name-GGUF"
  local base="$dir/$name-BF16.gguf"
  local mmproj="$dir/mmproj-$name-F16.gguf"
  mkdir -p "$dir"

  if [[ ! -f "$base" ]]; then
    echo "==> [$name] safetensors -> BF16 GGUF"
    "$GGUF_PY" "$LLAMA/convert_hf_to_gguf.py" "$src" --outtype bf16 --outfile "$base"
  fi

  if [[ "$vision" == "1" && ! -f "$mmproj" ]]; then
    echo "==> [$name] vision projector (mmproj)"
    "$GGUF_PY" "$LLAMA/convert_hf_to_gguf.py" "$src" --mmproj --outtype f16 --outfile "$mmproj"
  fi

  local q f
  for q in "$@"; do
    f="$dir/$name-$q.gguf"
    if [[ -f "$f" ]]; then
      echo "    skip $q (exists)"
      continue
    fi
    echo "==> [$name] quantize $q"
    "$LLAMA/build/bin/llama-quantize" "$base" "$f" "$q"
  done

  # The BF16 GGUF is a large intermediate. Uncomment to remove it once quants are good:
  # rm -f "$base"
}

# ------------------------------------------------------------------------ MLX

# mlx_tool <source dir>: print mlx_vlm for models with a vision config, else
# mlx_lm. Fails if the source is already an MLX quant.
mlx_tool() {
  python3 - "$1/config.json" << 'EOF'
import json
import sys

cfg = json.load(open(sys.argv[1]))
if isinstance(cfg.get("quantization"), dict):
    sys.exit(f"ERROR: {sys.argv[1]} is already an MLX quant; convert from the original model")

vision_keys = ("vision_config", "vision_tower", "visual", "image_token_index", "image_token_id")
print("mlx_vlm" if any(cfg.get(k) for k in vision_keys) else "mlx_lm")
EOF
}

# mlx_versions: print the installed MLX package versions on one line
mlx_versions() {
  "$MLX_PY" - << 'EOF'
import importlib.metadata as metadata

found = []
for package in ("mlx", "mlx-lm", "mlx-vlm"):
    try:
        found.append(f"{package} {metadata.version(package)}")
    except metadata.PackageNotFoundError:
        pass
print(", ".join(found))
EOF
}

# mlx <source dir> <bits|bf16> [group size] [tool]
# Writes $OUT/<name>-MLX-<bits>bit@<version>, taking <name>@<version> from the
# source folder's name. Builds into a .partial folder and renames it when done,
# so an interrupted conversion is redone rather than skipped next time.
mlx() {
  local src="$1" bits="$2" gs="${3:-64}" tool="${4:-}"

  local base name version=""
  base="$(basename "$src")"
  name="${base%@*}"
  [[ "$base" == *@* ]] && version="${base##*@}"

  local label args group_note=""
  if [[ "$bits" == bf16 ]]; then
    label="MLX-bf16"
    args=(--dtype bfloat16)
  else
    label="MLX-${bits}bit"
    args=(-q --q-bits "$bits" --q-group-size "$gs")
    group_note=", group size $gs"
  fi

  local dir="$OUT/$name-$label${version:+@$version}"
  if [[ -d "$dir" ]]; then
    echo "    skip $(basename "$dir") (exists)"
    return 0
  fi

  [[ -x "$MLX_PY" ]] || die "$MLX_PY not found. Run: ./convert_models.sh setup"
  [[ -n "$tool" ]] || tool="$(mlx_tool "$src")"

  mkdir -p "$OUT"
  rm -rf "$dir.partial"
  echo "==> [$name] $label${version:+ @$version}$group_note via $tool"
  echo "    -> $dir"
  "$MLX_PY" -m "$tool.convert" --hf-path "$src" --mlx-path "$dir.partial" "${args[@]}"

  {
    echo "source:     $base"
    echo "tool:       $tool"
    echo "quant:      $label$group_note"
    echo "converted:  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "versions:   $(mlx_versions)"
  } > "$dir.partial/CONVERTED.txt"
  mv "$dir.partial" "$dir"
}

# cmd_mlx NAME BITS... [-g GROUP_SIZE] [--tool mlx_lm|mlx_vlm]
cmd_mlx() {
  local name="${1:-}"
  [[ -n "$name" && "$name" != -* ]] || {
    echo "$MLX_USAGE" >&2
    exit 2
  }
  shift

  local gs=64 tool="" bits=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -g | --group-size)
        [[ $# -ge 2 ]] || bad_usage "$1 needs a value"
        gs="$2"
        shift 2
        ;;
      --tool)
        [[ $# -ge 2 ]] || bad_usage "$1 needs a value"
        tool="$2"
        shift 2
        ;;
      2 | 3 | 4 | 5 | 6 | 8 | bf16)
        bits+=("$1")
        shift
        ;;
      *)
        bad_usage "'$1' is not a bit width (2 3 4 5 6 8 bf16) or option"
        ;;
    esac
  done

  [[ ${#bits[@]} -gt 0 ]] || bad_usage "give at least one bit width: 2 3 4 5 6 8 or bf16"
  case "$gs" in
    32 | 64 | 128) ;;
    *) bad_usage "group size must be 32, 64 or 128" ;;
  esac
  case "$tool" in
    "" | mlx_lm | mlx_vlm) ;;
    *) bad_usage "--tool must be mlx_lm or mlx_vlm" ;;
  esac

  local s b
  s="$(model_dir "$name")"
  need "$s"
  for b in "${bits[@]}"; do
    mlx "$s" "$b" "$gs" "$tool"
  done
}

# --------------------------------------------------------------------- models

qwen27b() {
  # 27B dense, vision. Speed scales with file size, so Q8_0 (~29 GB) is a good
  # everyday choice; the BF16 GGUF kept from the first step (~55 GB) also runs.
  local s
  s="$(model_dir Qwen3.8-27B)"
  need "$s"

  gguf "$s" Qwen3.8-27B 1 Q8_0 Q6_K Q4_K_M
  mlx "$s" 8 64 mlx_vlm
  mlx "$s" 4 64 mlx_vlm
}

flashnext() {
  # 125B MoE (6B active) + 51B n-gram table + 4B MTP head, ~180B weights total.
  # GGUF Q8_0: 163 GB.  MLX 6-bit at group size 32: ~7 bits/weight, ~157 GB.
  # MLX needs group size 32 for the n-gram embedding dims.
  # If the GGUF converter writes extra files (n-gram table, MTP head), keep them
  # in the same folder as the main GGUF.
  local s
  s="$(model_dir Qwen3.8-Flash-Next)"
  need "$s"

  gguf "$s" Qwen3.8-Flash-Next 1 Q8_0
  mlx "$s" 6 32 mlx_vlm
}

glmflash() {
  # 320B MoE (18B active), multimodal. The GGUF is Unsloth's prebuilt UD-Q4_K_XL
  # (downloaded by manage_models.py into GLM-5.3-Flash-GGUF-unsloth@...), so
  # only the MLX build happens here: 4-bit at group size 64, ~4.5 bits/weight, ~180 GB.
  # The source repo is FP8. If mlx-vlm rejects it, add zai-org/GLM-5.3-Flash-BF16
  # (~600 GB) with manage_models.py add, and use its name below instead.
  local s
  s="$(model_dir GLM-5.3-Flash)"
  need "$s"

  mlx "$s" 4 64 mlx_vlm
}

# ----------------------------------------------------------------------- main

# Take --dest out of the arguments, wherever it appears.
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest)
      [[ $# -ge 2 ]] || bad_usage "--dest needs a folder"
      DEST="$2"
      shift 2
      ;;
    --dest=*)
      DEST="${1#--dest=}"
      shift
      ;;
    *)
      args+=("$1")
      shift
      ;;
  esac
done
set -- ${args[@]+"${args[@]}"}

case "${1:-}" in
  setup) setup ;;
  setup-glm) setup_glm ;;
  wired) wired "${2:-}" ;;
  qwen27b)
    require_dest
    qwen27b
    ;;
  flashnext)
    require_dest
    flashnext
    ;;
  glmflash)
    require_dest
    glmflash
    ;;
  all)
    require_dest
    qwen27b
    flashnext
    glmflash
    ;;
  mlx)
    require_dest
    shift
    cmd_mlx "$@"
    ;;
  *)
    usage
    exit 1
    ;;
esac
