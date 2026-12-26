#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
# shellcheck disable=SC1091
[[ -f h-manifest.conf ]] && . h-manifest.conf

ARGS="$(cat "$CUSTOM_CONFIG_FILENAME" 2>/dev/null)"
if [[ -z "$ARGS" ]]; then
  echo "swarmqminer: no config; check the flight sheet"
  exit 1
fi

# shellcheck disable=SC2086
./swarmqminer $ARGS
