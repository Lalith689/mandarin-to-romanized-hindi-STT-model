#!/usr/bin/env bash
# Jetson Orin Nano Super 8 GB (JetPack 6.x / CUDA 12.6) Air-Gap & Security Setup
set -euo pipefail

echo "[1/4] Enabling MAXN Super power mode & max clocks (if supported)..."
sudo nvpmodel -m 0 || true
sudo jetson_clocks || true

echo "[2/4] Setting strict offline environment variables..."
cat << 'EOF' | sudo tee /etc/profile.d/snyptr_offline.sh >/dev/null
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
EOF

echo "[3/4] Locking Jetson firewall (deny outbound internet, allow only local USB/hotspot subnet)..."
if command -v ufw >/dev/null 2>&1; then
  sudo ufw --force reset
  sudo ufw default deny incoming
  sudo ufw default deny outgoing
  # Allow local loopback + private hotspot/wristband UDP only
  sudo ufw allow in on lo
  sudo ufw allow out on lo
  sudo ufw allow out proto udp to 192.168.4.0/24 port 5005:5006
  sudo ufw allow in proto udp from 192.168.4.0/24 port 5005:5006
  sudo ufw --force enable
fi

echo "[4/4] Done. Jetson is hardened for offline field operation."
