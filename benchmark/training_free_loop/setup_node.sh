#!/usr/bin/env bash
# Fresh GPU node -> ready for run_session.sh. No sudo, no credentials.
#
#   git clone -b shuwang/training-free-loop-runner https://github.com/shuwang21/sglang.git ~/sglang-loop-runner
#   bash ~/sglang-loop-runner/benchmark/training_free_loop/setup_node.sh
#
# Safe to rerun: finished steps are skipped or cheap. It does:
#   1. uv and a minimal Rust toolchain (sglang's editable install builds Rust)
#   2. the checkout at origin/$BRANCH (or at $COMMIT), if it is not there
#      yet; an existing checkout must already match it (checked, not reset)
#   3. a uv venv (managed Python 3.12), sglang editable with the dependencies
#      pinned in python/pyproject.toml
#   4. CUDA from pip wheels (the node has no system CUDA):
#      - nvcc/crt/nvvm pinned to 13.0.x to match the 13.0 runtime and
#        headers (a newer nvcc failed flashinfer's CCCL check)
#      - lib64 -> lib, libcudart.so and libnvrtc.so symlinks for JIT links
#      - JIT caches cleared so nothing built with the wrong nvcc is reused
#      - flashinfer-jit-cache matching flashinfer-python (prebuilt kernels, so
#        the first start on Hopper does not compile the CUTLASS MoE)
#   5. $ENV_FILE (PATH, HF_HOME, CUDA_HOME, venv); source it in every shell
#   6. checks, then the model and MMLU-Pro downloads (anonymous)
#
# Env: REPO_URL, BRANCH (shuwang/training-free-loop-runner),
#      COMMIT (a commit to check out detached instead of the branch tip),
#      DIR (~/sglang-loop-runner), ENV_FILE (~/env.sh), HF_HOME (~/hf_cache),
#      MODEL (openai/gpt-oss-20b), SKIP_DOWNLOAD=1.
#
# A second checkout of other code (e.g. to compare two implementations) gets
# its own DIR and ENV_FILE, so the two venvs and env files do not collide:
#   COMMIT=<sha> DIR=~/loop-a ENV_FILE=~/env-a.sh bash .../setup_node.sh

set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/shuwang21/sglang.git}"
BRANCH="${BRANCH:-shuwang/training-free-loop-runner}"
COMMIT="${COMMIT:-}"
DIR="${DIR:-$HOME/sglang-loop-runner}"
ENV_FILE="${ENV_FILE:-$HOME/env.sh}"
HF_HOME="${HF_HOME:-$HOME/hf_cache}"
MODEL="${MODEL:-openai/gpt-oss-20b}"
T0=$(date +%s)

step() { printf '\n== [+%ds] %s\n' $(( $(date +%s) - T0 )) "$*"; }
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

step "1. uv and Rust"
# Check our own install paths, not just "uv on PATH": some nodes ship a snap
# uv (/snap/bin/uv) that refuses to run with a home outside /home
# ("home directories outside of /home needs configuration").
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

if [[ -n "$COMMIT" ]]; then
  step "2. checkout $COMMIT in $DIR"
  if [[ ! -d "$DIR/.git" ]]; then
    git clone "$REPO_URL" "$DIR"
    git -C "$DIR" checkout -q --detach "$COMMIT"
  fi
  cd "$DIR"
  head="$(git rev-parse HEAD)"
  want="$(git rev-parse "$COMMIT^{commit}")"
  if [[ "$head" != "$want" ]]; then
    echo "ERROR: $DIR is at ${head:0:10}, not $COMMIT."
    echo "Update it (this discards local changes), then rerun:"
    echo "  git -C $DIR fetch origin && git -C $DIR checkout -f --detach $COMMIT"
    exit 1
  fi
else
  step "2. checkout $BRANCH in $DIR"
  if [[ ! -d "$DIR/.git" ]]; then
    git clone -b "$BRANCH" "$REPO_URL" "$DIR"
  fi
  cd "$DIR"
  # An existing checkout is not updated here (it may hold local changes), but
  # it must match the remote branch: the branch history is rewritten, and a
  # stale checkout would install and run old code without any error.
  git fetch -q origin "$BRANCH"
  head="$(git rev-parse HEAD)"
  remote="$(git rev-parse FETCH_HEAD)"
  if [[ "$head" != "$remote" ]]; then
    echo "ERROR: $DIR is at ${head:0:10}, origin/$BRANCH is at ${remote:0:10}."
    echo "Update it (this discards local changes), then rerun:"
    echo "  git -C $DIR fetch origin $BRANCH && git -C $DIR checkout -f -B $BRANCH FETCH_HEAD"
    exit 1
  fi
fi
git log --oneline -1

step "3. venv, sglang (editable) and its dependencies"
[[ -x .venv/bin/python ]] || uv venv --seed --python 3.12 --python-preference only-managed .venv
# shellcheck disable=SC1091
. .venv/bin/activate
# The editable install builds sglang's Rust extensions, so cargo must be on PATH.
# Some of their crates (turbojpeg-sys) build C code with cmake, which the node
# does not have; the pip wheel puts it in the venv's bin, already on PATH.
uv pip install cmake
# The cmake crate reads $CMAKE first; an absolute path also survives a build
# environment whose PATH lacks the venv's bin.
export CMAKE="$(command -v cmake)"
"$CMAKE" --version | head -n 1
uv pip install -e python
uv pip install datasets "huggingface-hub[cli]"

step "4. CUDA from pip wheels"
uv pip install "nvidia-cuda-nvcc~=13.0.0" "nvidia-cuda-crt~=13.0.0" "nvidia-nvvm~=13.0.0"
CUDA_HOME="$(python -c 'import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], "cu13"))')"
[[ -e "$CUDA_HOME/lib64" ]] || ln -s lib "$CUDA_HOME/lib64"
# The wheels ship only versioned sonames (libcudart.so.13, libnvrtc.so.13);
# JIT links ask for -lcudart / -lnvrtc (FlashInfer's CUTLASS MoE links nvrtc).
for lib in cudart nvrtc; do
  if [[ ! -e "$CUDA_HOME/lib/lib$lib.so" ]]; then
    versioned="$(cd "$CUDA_HOME/lib" && ls "lib$lib.so.13"* 2>/dev/null | head -n 1)"
    [[ -n "$versioned" ]] || { echo "ERROR: no lib$lib.so.13* in $CUDA_HOME/lib"; exit 1; }
    ln -s "$versioned" "$CUDA_HOME/lib/lib$lib.so"
  fi
done
rm -rf "$HOME/.cache/sglang/jit" "$HOME/.cache/flashinfer"
echo "CUDA_HOME=$CUDA_HOME"

step "4b. FlashInfer prebuilt JIT kernels"
# Without it, the first server start on Hopper JIT-compiles FlashInfer's
# CUTLASS MoE (fused_moe_90, gpt-oss mxfp4 on SM90) for 10-30 min; the
# official Docker image installs the same package. It must match the
# flashinfer_python version pinned in python/pyproject.toml, and the CUDA
# 13.0 runtime. A public index: no login. Optional: a failure only warns.
FLASHINFER_VERSION="$(python -c 'from importlib.metadata import version; print(version("flashinfer-python"))')"
uv pip install "flashinfer-jit-cache==$FLASHINFER_VERSION" \
    --index-url https://flashinfer.ai/whl/cu130 \
  || echo "WARNING: flashinfer-jit-cache==$FLASHINFER_VERSION not installed; the first server start will JIT-compile FlashInfer kernels"

step "5. $ENV_FILE"
cat > "$ENV_FILE" <<EOF
# written by setup_node.sh; source in every new shell: . $ENV_FILE
export PATH=\$HOME/.local/bin:\$HOME/.cargo/bin:\$PATH
export HF_HOME=$HF_HOME
export SGLANG_ENABLE_JIT_DEEPGEMM=0
cd $DIR && . .venv/bin/activate
export PYTHONPATH=$DIR/python
export CUDA_HOME=$CUDA_HOME
export PATH=\$CUDA_HOME/bin:\$PATH
export LD_LIBRARY_PATH=\$CUDA_HOME/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
EOF
set +u
# shellcheck disable=SC1091
. "$ENV_FILE"
set -u

step "6. checks"
nvcc --version | tail -n 2
python - <<'EOF'
import torch, sglang
n = torch.cuda.device_count()
print(f"torch {torch.__version__}, cuda available {torch.cuda.is_available()}, {n} GPU(s)")
print(f"sglang from {sglang.__file__}")
assert n > 0, "no GPU visible"
EOF
nvcc --version | grep -q "release 13.0" \
  || { echo "ERROR: nvcc is not 13.0; flashinfer JIT will fail"; exit 1; }

if [[ "${SKIP_DOWNLOAD:-0}" != 1 ]]; then
  step "7. downloads (no login needed)"
  mkdir -p "$HF_HOME"
  hf download "$MODEL" > /dev/null
  python -c "from datasets import load_dataset as l; print(l('TIGER-Lab/MMLU-Pro', split='test'))"
fi

step "done in $(( ($(date +%s) - T0) / 60 )) min"
cat <<EOF
Next, inside tmux:
  tmux new -s gptoss
  . $ENV_FILE && TIME_BUDGET_MIN=<minutes left minus 25> bash benchmark/training_free_loop/run_session.sh
and on the laptop, pull results every 10 minutes:
  bash benchmark/training_free_loop/fetch_results.sh --watch $(whoami)@<node>
EOF
