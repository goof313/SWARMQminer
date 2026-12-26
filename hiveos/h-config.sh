#!/usr/bin/env bash
# Builds swarmqminer.conf from the HiveOS flight sheet.
#
# Flight sheet fields:
#   Pool URL   host:19790           (or the node's host:19777 for solo)
#   Wallet     your sqt1... address
#   Extra args --threads N, --gpu, --device N, --node (to mine solo)

[[ -z $CUSTOM_TEMPLATE ]] && CUSTOM_TEMPLATE="$CUSTOM_USER_CONFIG"

conf=""
if [[ "$CUSTOM_USER_CONFIG" == *"--node"* ]]; then
  conf="--node $CUSTOM_URL"
else
  conf="--pool $CUSTOM_URL"
fi
conf="$conf --address $CUSTOM_TEMPLATE"
[[ -n "$CUSTOM_USER_CONFIG" ]] && conf="$conf $CUSTOM_USER_CONFIG"

echo "$conf" > "$CUSTOM_CONFIG_FILENAME"
