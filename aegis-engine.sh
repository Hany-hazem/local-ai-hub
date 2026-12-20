#!/usr/bin/env bash
# One-click AEGIS mode: asks the Strata meter for AEGIS mode (judge 1 and judge 2 on the 3060, Strata 16K x 8 on the
# 4070 Ti; running ones are left alone, Strata restarts if it was in Agentic mode), then opens the meter window.
set -u
METER=http://127.0.0.1:8181
systemctl --user is-active -q strata-meter || systemctl --user start strata-meter
for _ in $(seq 30); do curl -sf "$METER/meter/api/state" >/dev/null && break; sleep 1; done
curl -sf -X POST -H "Content-Type: application/json" -d '{"mode":"aegis"}' "$METER/meter/api/mode" >/dev/null \
  || notify-send "AEGIS engine" "Could not switch to AEGIS mode (is the meter running?)"
W="$HOME/ai-models/strata-meter/meter-window/target/release/meter-window"  # the small window; the browser until it is built
if [ -x "$W" ]; then setsid "$W" >/dev/null 2>&1 & else xdg-open "$METER/meter" >/dev/null 2>&1; fi
