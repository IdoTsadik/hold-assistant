#!/bin/zsh
# Runs every check that needs the Mac, and writes everything to logs/mac_check.log
# so it can be reviewed without copying output by hand.
#
#   cd ~/Projects/hold-assistant
#   zsh scripts/mac_check.sh
#
# Takes a few minutes the first time (the Hebrew model is ~1.6 GB).
# Step 4 plays a recording for ~12 s with the speakers muted by the tap: that is expected.

cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
LOG=logs/mac_check.log
exec > >(tee "$LOG") 2>&1

step() { echo; echo "===== $1 ====="; }

echo "mac_check started $(date)"
sw_vers | tr '\n' ' '; echo; uname -m

step "1. Python environment"
uv sync 2>&1 | tail -15

step "2. Build capture tool"
( cd capture && swiftc -O -swift-version 5 HoldTap.swift -o holdtap ) && echo "build OK"
capture/holdtap --help

step "3. Tracker on recordings"
for f in recordings/hold_2.wav recordings/hold_1_fixed.wav; do
  echo "--- $f"
  uv run python brain/replay.py "$f"
done

step "4. Live stream smoke test (no call needed)"
# Global tap, muted, for 12 s, while a recording plays. Checks --stream end to end.
( sleep 1; afplay -t 10 recordings/hold_2.wav ) &
capture/holdtap --mute --stream --seconds 12 | uv run python brain/monitor.py
wait

step "5. Hebrew transcription (downloads the model on first run)"
for f in recordings/hold_2.wav recordings/hold_1_fixed.wav recordings/call_20261214_232948.wav; do
  echo "--- $f"
  uv run python brain/transcribe.py "$f"
done

step "done"
echo "mac_check finished $(date)"
