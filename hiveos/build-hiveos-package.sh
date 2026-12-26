#!/usr/bin/env bash
# Builds the HiveOS custom-miner tarball.
# Run from the repository root after: cargo build --release --features cuda
set -euo pipefail

VER="${VER:-0.1.3}"
OUT="swarmqminer-${VER}-hiveos.tar.gz"
STAGE="$(mktemp -d)/swarmqminer"

mkdir -p "$STAGE"
cp target/release/swarmqminer "$STAGE/"
cp hiveos/h-manifest.conf hiveos/h-config.sh hiveos/h-run.sh hiveos/h-stats.sh "$STAGE/"
chmod +x "$STAGE"/h-*.sh "$STAGE/swarmqminer"

tar -czf "$OUT" -C "$(dirname "$STAGE")" swarmqminer
echo "built $OUT"
echo
echo "In HiveOS, add a custom miner with this URL and install from the"
echo "Releases page of the SWARMQminer repository."
