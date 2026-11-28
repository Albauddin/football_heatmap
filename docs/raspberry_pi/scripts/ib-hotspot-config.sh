#!/bin/bash
set -euo pipefail

DEFAULT_CHANNEL=1
TEMPLATE="/etc/hostapd/hostapd-test.conf"
CONFIG="/run/hostapd-ib.conf"

LINK=$(iw dev wlan0 link)
FREQ=$(echo "$LINK" | awk '/freq:/ {print $2; exit}')

if [[ "$LINK" == "Not connected." ]]; then
    CHANNEL=$DEFAULT_CHANNEL
    echo "No upstream Wi-Fi. Using channel $CHANNEL"
elif [[ "$FREQ" =~ ^[0-9]+$ ]] &&
     (( FREQ >= 2412 && FREQ <= 2472 &&
        (FREQ - 2407) % 5 == 0 )); then
    CHANNEL=$(( (FREQ - 2407) / 5 ))
    echo "Upstream Wi-Fi detected on channel $CHANNEL"
else
    echo "Unsupported or unknown Wi-Fi frequency"
    exit 1
fi

TEMP=$(mktemp /run/hostapd-ib.XXXXXX)
trap 'rm -f "$TEMP"' EXIT
sed "s/^channel=.*/channel=$CHANNEL/" "$TEMPLATE" > "$TEMP"
mv "$TEMP" "$CONFIG"
echo "Hotspot configuration generated: $CONFIG"
