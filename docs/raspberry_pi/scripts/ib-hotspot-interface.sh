#!/bin/bash
set -euo pipefail

AP="ap0"
UPSTREAM="wlan0"
ADDRESS="10.42.0.1/24"

iw dev "$UPSTREAM" info > /dev/null
if ! iw dev "$AP" info > /dev/null 2>&1; then
    iw dev "$UPSTREAM" interface add "$AP" type __ap
    echo "Created interface $AP"
else
    echo "Interface $AP already exists"
fi
ip addr replace "$ADDRESS" dev "$AP"
ip link set "$AP" up
echo "$AP configured with $ADDRESS"
