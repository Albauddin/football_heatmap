#!/bin/bash
set -euo pipefail

SUBNET="10.42.0.0/24"
AP="ap0"
UPSTREAM="wlan0"

if iptables -w -C FORWARD -j DOCKER-USER 2>/dev/null; then
    CHAIN="DOCKER-USER"
else
    CHAIN="FORWARD"
fi

# NAT
iptables -w -t nat -C POSTROUTING \
    -s "$SUBNET" -o "$UPSTREAM" -j MASQUERADE ||
iptables -w -t nat -A POSTROUTING \
    -s "$SUBNET" -o "$UPSTREAM" -j MASQUERADE

# Outgoing traffic
iptables -w -C "$CHAIN" \
    -i "$AP" -o "$UPSTREAM" -s "$SUBNET" -j ACCEPT ||
iptables -w -I "$CHAIN" \
    -i "$AP" -o "$UPSTREAM" -s "$SUBNET" -j ACCEPT

# Established return traffic
iptables -w -C "$CHAIN" \
    -i "$UPSTREAM" -o "$AP" -d "$SUBNET" \
    -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT ||
iptables -w -I "$CHAIN" \
    -i "$UPSTREAM" -o "$AP" -d "$SUBNET" \
    -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT

# Remove redundant direct forwarding rules
if [[ "$CHAIN" == "DOCKER-USER" ]]; then
    while iptables -w -C FORWARD \
        -i "$AP" -o "$UPSTREAM" -s "$SUBNET" -j ACCEPT 2>/dev/null; do
        iptables -w -D FORWARD \
            -i "$AP" -o "$UPSTREAM" -s "$SUBNET" -j ACCEPT
    done
    while iptables -w -C FORWARD \
        -i "$UPSTREAM" -o "$AP" -d "$SUBNET" \
        -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT 2>/dev/null; do
        iptables -w -D FORWARD \
            -i "$UPSTREAM" -o "$AP" -d "$SUBNET" \
            -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT
    done
fi

echo "IB_wifi firewall configured using $CHAIN"
