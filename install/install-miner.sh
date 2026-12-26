#!/usr/bin/env bash
# SWARMQminer installer. Three steps:
#   1. curl -sL https://raw.githubusercontent.com/goof313/SWARMQminer/main/install/install-miner.sh -o install-miner.sh
#   2. chmod +x install-miner.sh
#   3. ./install-miner.sh
set -euo pipefail

PREFIX="${PREFIX:-$HOME/swarmqminer}"
REPO="${REPO:-https://github.com/goof313/SWARMQminer}"
BRANCH="${BRANCH:-main}"
# Set SWQ_CUDA=0 to build without GPU support.
SWQ_CUDA="${SWQ_CUDA:-auto}"

echo "SWARMQminer installer"
echo "  install to  $PREFIX"
echo

if ! command -v cargo >/dev/null 2>&1; then
  echo "[1/4] installing the Rust toolchain"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
else
  echo "[1/4] Rust toolchain already present: $(cargo --version)"
fi

FEATURES=""
if [ "$SWQ_CUDA" = "1" ] || { [ "$SWQ_CUDA" = "auto" ] && command -v nvcc >/dev/null 2>&1; }; then
  echo "      CUDA toolkit found: building with GPU support"
  FEATURES="--features cuda"
else
  echo "      no CUDA toolkit: building CPU only (set SWQ_CUDA=1 to force)"
fi

echo "[2/4] fetching source"
mkdir -p "$PREFIX"
if command -v git >/dev/null 2>&1; then
  if [ -d "$PREFIX/src/.git" ]; then
    git -C "$PREFIX/src" fetch --depth 1 origin "$BRANCH"
    git -C "$PREFIX/src" reset --hard "origin/$BRANCH"
  else
    rm -rf "$PREFIX/src"
    git clone --depth 1 -b "$BRANCH" "$REPO" "$PREFIX/src"
  fi
else
  # Mining images often ship without git. A source tarball needs nothing but
  # the downloader that fetched this script.
  echo "      no git: fetching the source tarball instead"
  rm -rf "$PREFIX/src" "$PREFIX/.src-tmp"
  mkdir -p "$PREFIX/.src-tmp"
  if command -v curl >/dev/null 2>&1; then
    curl -sL "$REPO/archive/refs/heads/$BRANCH.tar.gz" -o "$PREFIX/.src-tmp/src.tar.gz"
  else
    wget -qO "$PREFIX/.src-tmp/src.tar.gz" "$REPO/archive/refs/heads/$BRANCH.tar.gz"
  fi
  tar -xzf "$PREFIX/.src-tmp/src.tar.gz" -C "$PREFIX/.src-tmp"
  mv "$PREFIX/.src-tmp"/*-"$BRANCH" "$PREFIX/src"
  rm -rf "$PREFIX/.src-tmp"
fi

echo "[3/4] building"
cd "$PREFIX/src"
# shellcheck disable=SC2086
cargo build --release $FEATURES

echo "[4/4] installing and self-testing"
mkdir -p "$PREFIX/bin"
install -m 0755 target/release/swarmqminer "$PREFIX/bin/swarmqminer"
"$PREFIX/bin/swarmqminer" --selftest

cat <<DONE

Installed to $PREFIX/bin/swarmqminer

Mine to a pool:

  $PREFIX/bin/swarmqminer --pool POOL_HOST:19790 --address sqt1yourAddress

Mine solo against your own node:

  $PREFIX/bin/swarmqminer --node 127.0.0.1:19777 --address sqt1yourAddress

Add --gpu to use the GPU (CUDA build only).
DONE
