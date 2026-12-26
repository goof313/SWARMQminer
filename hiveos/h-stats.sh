#!/usr/bin/env bash
# Reports hashrate back to HiveOS by reading the miner's own log.
# SWARMQuantum measures work in attempts per second: one attempt is one full
# swarm training run, not a hash.

. /hive/miners/custom/$CUSTOM_NAME/h-manifest.conf 2>/dev/null

log="${CUSTOM_LOG_BASENAME}.log"
khs=0
stats="null"

if [[ -f "$log" ]]; then
  rate=$(grep -oP '\[stat\]\s+\K[0-9.]+' "$log" | tail -1)
  [[ -z "$rate" ]] && rate=0
  # HiveOS expects kH/s; report attempts/s scaled so the dashboard reads sanely.
  khs=$(echo "$rate" | awk '{printf "%.6f", $1/1000}')
  acc=$(grep -oP 'shares \K[0-9]+(?= accepted)' "$log" | tail -1)
  rej=$(grep -oP 'accepted, \K[0-9]+(?= rejected)' "$log" | tail -1)
  [[ -z "$acc" ]] && acc=0
  [[ -z "$rej" ]] && rej=0
  stats=$(jq -nc \
    --argjson hs "[$rate]" \
    --arg ac "$acc" --arg rj "$rej" \
    '{hs: $hs, hs_units: "hs", ar: [($ac|tonumber), ($rj|tonumber)], algo: "swarm-pot"}')
fi

echo "$khs" > /dev/null
