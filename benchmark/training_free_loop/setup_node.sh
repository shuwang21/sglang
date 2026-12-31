#!/usr/bin/env bash
# Fresh GPU node -> ready for run_session.sh. No sudo, no credentials.
#
#   git clone -b shuwang21/layer-boundary-model https://github.com/shuwang21/sglang.git ~/layer-boundary-model
#   bash ~/layer-boundary-model/benchmark/training_free_loop/setup_node.sh
#
# Safe to rerun: finished steps are skipped or cheap. It does:
#   1. uv and a minimal Rust toolchain (sglang's editable install builds Rust)
#   2. checks that the checkout matches origin/$BRANCH (it is not reset)
#   3. a uv venv (managed Python 3.12) and sglang editable. uv takes torch's
#      cu134 build from [tool.uv.sources]; nvcc comes from the cuda-toolkit
#      wheel that python/pyproject.toml depends on
#   4. CUDA_HOME from that wheel, with the symlinks JIT links need
#   5. ~/env.sh (PATH, HF_HOME, CUDA_HOME, venv); source it in every shell
#   6. checks, then the model and eval dataset downloads (anonymous)
#
# Env: REPO_URL, BRANCH (shuwang21/layer-boundary-model),
#      DIR (~/layer-boundary-model), HF_HOME (~/hf_cache),
#      MODEL (deepseek-ai/DeepSeek-V4.1-Flash-1017), SKIP_DOWNLOAD=1.

set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/shuwang21/sglang.git}"
BRANCH="${BRANCH:-shuwang21/layer-boundary-model}"
DIR="${DIR:-$HOME/layer-boundary-model}"
HF_HOME="${HF_HOME:-$HOME/hf_cache}"
MODEL="${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"
T0=$(date +%s)

step() { printf '\n== [+%ds] %s\n' $(( $(date +%s) - T0 )) "$*"; }
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

step "1. uv and Rust"
# Check our own install paths, not just "uv on PATH": some nodes ship a snap
# uv that refuses to run with a home outside /home.
[[ -x "$HOME/.local/bin/uv" ]] || curl -LsSf https://astral.sh/uv/install.sh | sh
[[ -x "$HOME/.cargo/bin/cargo" ]] \
  || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
hash -r
for tool in uv cargo; do
  case "$(command -v "$tool")" in
    /snap/*) echo "ERROR: $tool resolves to $(command -v "$tool") (snap)"; exit 1 ;;
  esac
done
uv --version
cargo --version
command -v setsid >/dev/null || { echo "ERROR: missing setsid (util-linux)"; exit 1; }

step "2. checkout $BRANCH in $DIR"
if [[ ! -d "$DIR/.git" ]]; then
  git clone -b "$BRANCH" "$REPO_URL" "$DIR"
fi
cd "$DIR"
# A stale checkout would install and run old code without any error.
git fetch -q origin "$BRANCH"
head="$(git rev-parse HEAD)"
remote="$(git rev-parse FETCH_HEAD)"
if [[ "$head" != "$remote" ]]; then
  echo "ERROR: $DIR is at ${head:0:10}, origin/$BRANCH is at ${remote:0:10}."
  echo "Update it (this discards local changes), then rerun:"
  echo "  git -C $DIR fetch origin $BRANCH && git -C $DIR checkout -f -B $BRANCH FETCH_HEAD"
  exit 1
fi
git log --oneline -1

step "3. venv, sglang (editable) and its dependencies"
[[ -x .venv/bin/python ]] || uv venv --seed --python 3.12 --python-preference only-managed .venv
# shellcheck disable=SC1091
. .venv/bin/activate
# Some Rust crates (turbojpeg-sys) build C code with cmake, which the node may
# not have; the pip wheel puts it in the venv's bin.
uv pip install cmake
CMAKE="$(command -v cmake)"
export CMAKE
"$CMAKE" --version | head -n 1
uv pip install -e python
# math-verify grades free-form answers (hmmt_feb25, via benchmark/uno/math_grader.py).
uv pip install datasets "huggingface-hub[cli]" "math-verify[antlr4_13_2]"

step "4. CUDA_HOME from the cuda-toolkit wheel"
CUDA_HOME="$(python - <<'EOF'
import os, nvidia
for root in nvidia.__path__:
    for name in ("cu13", "cuda_nvcc"):
        home = os.path.join(root, name)
        if os.path.exists(os.path.join(home, "bin", "nvcc")):
            print(home)
            raise SystemExit
raise SystemExit("no nvcc in the nvidia wheels")
EOF
)"
[[ -e "$CUDA_HOME/lib64" ]] || ln -s lib "$CUDA_HOME/lib64"
# The wheels ship only versioned sonames; JIT links ask for -lcudart / -lnvrtc.
for lib in cudart nvrtc; do
  if [[ ! -e "$CUDA_HOME/lib/lib$lib.so" ]]; then
    versioned="$(cd "$CUDA_HOME/lib" && ls "lib$lib.so.13"* 2>/dev/null | head -n 1)"
    [[ -n "$versioned" ]] || { echo "ERROR: no lib$lib.so.13* in $CUDA_HOME/lib"; exit 1; }
    ln -s "$versioned" "$CUDA_HOME/lib/lib$lib.so"
  fi
done
echo "CUDA_HOME=$CUDA_HOME"

step "4b. FlashInfer prebuilt kernels"
# Without them, the first V4.1 start on Hopper JIT-compiles FlashInfer's
# CUTLASS MoE (fused_moe_90), which is slow and can fail with the wheel nvcc.
# Same packages and indexes as docker/Dockerfile; versions must match
# flashinfer-python. The jit-cache index follows torch's CUDA (cu134).
FLASHINFER_VERSION="$(python -c 'from importlib.metadata import version; print(version("flashinfer-python"))')"
CUINDEX="$(python -c 'import torch; print(torch.version.cuda.replace(".", ""))')"
uv pip install "flashinfer-cubin==$FLASHINFER_VERSION" --index-url https://flashinfer.ai/whl
uv pip install "flashinfer-jit-cache==$FLASHINFER_VERSION" --index-url "https://flashinfer.ai/whl/cu$CUINDEX"
rm -rf "$HOME/.cache/sglang/.cache/flashinfer" "$HOME/.cache/flashinfer"

step "5. ~/env.sh"
cat > "$HOME/env.sh" <<EOF
# written by setup_node.sh; source in every new shell: . ~/env.sh
export PATH=\$HOME/.local/bin:\$HOME/.cargo/bin:\$PATH
export HF_HOME=$HF_HOME
cd $DIR && . .venv/bin/activate
export PYTHONPATH=$DIR/python
export CUDA_HOME=$CUDA_HOME
export PATH=\$CUDA_HOME/bin:\$PATH
export LD_LIBRARY_PATH=\$CUDA_HOME/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
EOF
set +u
# shellcheck disable=SC1091
. "$HOME/env.sh"
set -u

step "6. checks"
nvcc --version | tail -n 2
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
python - <<'EOF'
import torch, sglang
from sglang.srt.layers.utils.deepseek_v41_loop import MhcLoop  # noqa: F401
n = torch.cuda.device_count()
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), cuda available {torch.cuda.is_available()}, {n} GPU(s)")
print(f"sglang from {sglang.__file__}")
assert torch.cuda.is_available() and n > 0, "no GPU visible (driver too old for this torch build?)"
EOF
# Each V4.1 server keeps its Engram tables (~189 GiB) in host memory.
free -g | head -n 2
df -h "$HOME" | tail -n 1

if [[ "${SKIP_DOWNLOAD:-0}" != 1 ]]; then
  step "7. downloads (no login needed)"
  mkdir -p "$HF_HOME"
  hf download "$MODEL" > /dev/null
  python - <<'EOF'
from datasets import load_dataset
for name, config, split in (
    ("HuggingFaceH4/aime_2024", None, "train"),
    ("MathArena/aime_2025", None, "train"),
    ("math-ai/aime26", None, "test"),
    ("ByteDance-Seed/BeyondAIME", None, "test"),
    ("MathArena/hmmt_feb_2025", None, "train"),
    ("K-and-K/knights-and-knaves", "test", "6ppl"),
):
    print(name, split, len(load_dataset(name, config, split=split)))
print("olympiad_physics", len(load_dataset("parquet", data_files="hf://datasets/Hothan/OlympiadBench/OlympiadBench/OE_TO_physics_en_COMP/OE_TO_physics_en_COMP.parquet", split="train")))
from huggingface_hub import hf_hub_download
print("bbeh", hf_hub_download("BBEH/bbeh", "bbeh_data.json", repo_type="dataset"))
import math_verify  # noqa: F401
EOF
fi

step "done in $(( ($(date +%s) - T0) / 60 )) min"
cat <<EOF
Next, inside tmux:
  tmux new -s dsv41
  . ~/env.sh && PROFILE=deepseek-v41 DRY_RUN=1 bash benchmark/training_free_loop/run_session.sh
  . ~/env.sh && PROFILE=deepseek-v41 TIME_BUDGET_MIN=<minutes left minus 25> bash benchmark/training_free_loop/run_session.sh
and on the laptop, pull results every 10 minutes:
  bash benchmark/training_free_loop/fetch_results.sh --watch $(whoami)@<node>
EOF
