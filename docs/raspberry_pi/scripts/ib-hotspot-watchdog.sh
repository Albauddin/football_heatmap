#!/bin/bash
set -euo pipefail

AP="ap0"
UPSTREAM="wlan0"
ADDRESS="10.42.0.1/24"

if ! iw dev "$UPSTREAM" info > /dev/null 2>&1; then
    echo "wlan0 unavailable. Waiting for recovery."
    exit 1
fi

if ! ip link show dev "$AP" > /dev/null 2>&1; then
    echo "ap0 missing. Recreating interface."
    systemctl stop ib-hostapd.service ib-dnsmasq.service
    systemctl restart ib-hotspot-interface.service
fi

if ! ip -4 -o addr show dev "$AP" |
    awk -v addr="$ADDRESS" '$4 == addr {found=1} END {exit !found}'; then
    echo "Static IP missing. Restoring address."
    ip addr replace "$ADDRESS" dev "$AP"
fi

if ! systemctl is-active --quiet ib-hostapd.service; then
    echo "Hostapd inactive. Starting service."
    systemctl start ib-hostapd.service
fi

if ! systemctl is-active --quiet ib-dnsmasq.service; then
    echo "Dnsmasq inactive. Starting service."
    systemctl start ib-dnsmasq.service
fi

/usr/local/sbin/ib-hotspot-firewall.sh > /dev/null
echo "IB_wifi watchdog check completed."
