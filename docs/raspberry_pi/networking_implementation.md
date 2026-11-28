# Networking Implementation

**Platform:** Raspberry Pi 5 (4 GB), Raspberry Pi OS (Debian 12 Bookworm, ARM64), NetworkManager, Docker.

## Overview

The Pi provides a local WPA2 hotspot (`IB_wifi`) for SSH and the future heatmap dashboard, even without internet. NetworkManager connects `wlan0` to external Wi-Fi. hostapd controls `ap0`, dnsmasq assigns addresses, and IPv4 forwarding plus iptables provides internet sharing. Both interfaces share one radio and one 2.4 GHz channel. Local access takes priority over internet access.

```mermaid
flowchart TD
  U[Home Wi-Fi / phone hotspot] <-->|wlan0| P[Raspberry Pi: forwarding + NAT]
  P --- D[Docker networks]
  P <-->|ap0: 10.42.0.1/24| A[IB_wifi: tablet]
  T[systemd timer: 30 s] --> W[Watchdog: interface, IP, services, firewall]
  W -. recovery .-> P
```

| Parameter | Value |
| --- | --- |
| SSID and security | `IB_wifi`, WPA2-Personal |
| Subnet and gateway | `10.42.0.0/24`, `10.42.0.1` |
| DHCP range | `10.42.0.10`–`10.42.0.100` |
| Client DNS | `1.1.1.1`, `9.9.9.9` |
| Band and offline channel | 2.4 GHz, channel 1 |
| Upstream profile priorities | Home Wi-Fi 100, phone hotspot 50 |
| Watchdog timing | 60 seconds after boot, then 30 seconds after each check |

The system prioritizes hotspot availability and local access for SSH and the future dashboard. It restores upstream internet when available and restarts hotspot services when recovery requires it.

## Installation

Use a local console. Requires NetworkManager, working `wlan0`, saved Wi-Fi profiles and concurrent AP/STA support (`iw list`). The configuration targets the tested Pi OS and Docker iptables backend. Back up existing files before overwriting them. Stop any old hotspot profile or manually running hostapd/dnsmasq first.

On the Raspberry Pi, run these commands from the repository root.

```bash
sudo apt update
sudo apt install iw hostapd dnsmasq iptables openssh-server iperf3
sudo systemctl enable --now ssh
sudo systemctl disable --now dnsmasq.service
sudo systemctl mask --now hostapd.service

cd docs/raspberry_pi
sudo install -D -m 644 config/99-ap0-unmanaged.conf /etc/NetworkManager/conf.d/99-ap0-unmanaged.conf
sudo install -D -m 644 config/99-ib-hotspot.conf /etc/sysctl.d/99-ib-hotspot.conf
sudo install -D -m 600 config/hostapd-test.conf.example /etc/hostapd/hostapd-test.conf
sudo install -m 644 config/dnsmasq-ap0.conf /etc/dnsmasq-ap0.conf
sudo install -m 755 scripts/*.sh /usr/local/sbin/
sudo install -m 644 config/systemd/ib-*.service config/systemd/ib-*.timer /etc/systemd/system/

sudo nano /etc/hostapd/hostapd-test.conf
# Replace the placeholder with a strong WPA2 passphrase and set the country code.
sudo nmcli general reload conf
sudo sysctl -p /etc/sysctl.d/99-ib-hotspot.conf
```

Set the saved upstream profiles (replace names with actual profile names. If necessary, first connect once using `sudo nmcli --ask device wifi connect "SSID" ifname wlan0`):

```bash
nmcli con show
sudo nmcli con mod 'HOME_PROFILE' connection.autoconnect yes connection.autoconnect-priority 100 wifi.band bg wifi.powersave 2
sudo nmcli con mod 'PHONE_PROFILE' connection.autoconnect yes connection.autoconnect-priority 50 wifi.band bg wifi.powersave 2
```

Use a 2.4 GHz phone hotspot. Disable autoconnect on duplicate or unwanted profiles. Other eligible profiles must also be restricted to 2.4 GHz or disabled. Autoconnect priority does not preempt a working connection.

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now ib-hotspot-interface.service ib-hostapd.service ib-dnsmasq.service ib-hotspot-firewall.service
sudo systemctl enable --now ib-hotspot-watchdog.timer
sudo reboot
```

## Automation

The scripts install to `/usr/local/sbin/`.

| Script | Purpose |
|---|---|
| [ib-hotspot-interface.sh](scripts/ib-hotspot-interface.sh) | Creates `ap0`, assigns static IP |
| [ib-hotspot-config.sh](scripts/ib-hotspot-config.sh) | Generates hostapd configuration using upstream channel or channel 1 |
| [ib-hotspot-firewall.sh](scripts/ib-hotspot-firewall.sh) | Restores NAT/forwarding rules, preserves Docker rules |
| [ib-hotspot-watchdog.sh](scripts/ib-hotspot-watchdog.sh) | Repairs missing interface, IP, services and firewall rules |

The [interface](config/systemd/ib-hotspot-interface.service), [hostapd](config/systemd/ib-hostapd.service), [dnsmasq](config/systemd/ib-dnsmasq.service), and [firewall](config/systemd/ib-hotspot-firewall.service) services manage startup. The [watchdog timer](config/systemd/ib-hotspot-watchdog.timer) invokes the [watchdog service](config/systemd/ib-hotspot-watchdog.service) for recovery.

| Configuration | Installed path |
| --- | --- |
| [NetworkManager unmanaged interface](config/99-ap0-unmanaged.conf) | `/etc/NetworkManager/conf.d/99-ap0-unmanaged.conf` |
| [hostapd template](config/hostapd-test.conf.example) | `/etc/hostapd/hostapd-test.conf` |
| [dnsmasq DHCP settings](config/dnsmasq-ap0.conf) | `/etc/dnsmasq-ap0.conf` |
| [IPv4 forwarding](config/99-ib-hotspot.conf) | `/etc/sysctl.d/99-ib-hotspot.conf` |

At hostapd startup, the configuration script generates `/run/hostapd-ib.conf` using the upstream Wi-Fi channel or the offline default.

## Verification

```bash
iw dev
ip -4 addr show ap0
systemctl is-active ib-hotspot-interface ib-hostapd ib-dnsmasq ib-hotspot-firewall
systemctl list-timers --all | grep ib-hotspot
sudo journalctl -u ib-hotspot-watchdog.service -n 20 --no-pager
```

Join `IB_wifi` from the tablet and run `ssh USER@10.42.0.1` (replace `USER`). Check internet sharing with `ping -c 5 1.1.1.1` or a browser when an upstream connection is available. For manual maintenance, stop the watchdog timer and wait for any active check to finish. Restart the timer afterward.

## Benchmark and validation

```bash
# Pi
iperf3 -s -B 10.42.0.1
# Tablet, in a local Termux shell (install with pkg install iperf3)
iperf3 -c 10.42.0.1 -t 30
iperf3 -c 10.42.0.1 -t 30 -R
ping -c 100 10.42.0.1
```

| Metric | Recorded result |
|---|---:|
| Tablet → Pi (sender) | 43.0 Mbit/s |
| Pi → tablet (receiver) | 51.4 Mbit/s |
| Minimum RTT | 8.750 ms |
| Average RTT | 29.203 ms |
| Maximum RTT | 130.608 ms |
| Observed packet loss | 0% (60 sent, 60 received) |

![Preliminary throughput measurements](assets/throughput.png)

Throughput runs were interrupted after 12.04 s and 11.54 s. The ping run ended after 60 packets. The plot summarizes the recorded throughput values. These preliminary tests measure local network performance.

![Original Pi-side iperf3 terminal photograph](assets/iperf3_terminal.png)

The terminal photo shows a supplementary run at 56.2 Mbit/s over 11 seconds, with 73.8 MBytes transferred and zero retransmissions. The endpoints are outside the crop.

Validation covered automatic startup after reboot, standalone hotspot operation and SSH without internet, upstream Wi-Fi reconnection, transitions between channels 1 and 6, and internet sharing. Recovery tests covered hostapd, dnsmasq, the static IP, the virtual interface, and firewall and NAT rules. Docker restart compatibility and periodic watchdog execution were also verified.

**Limitations:** Single-radio channel transitions may interrupt local access. The watchdog checks component state and relies on the kernel to recover `wlan0`. Some kernel settings and malformed interface states fall outside its checks. Long-term stability, full firmware-crash recovery and application streaming performance remain unverified.
