#!/usr/bin/env bash
# One-click Strata in Agentic mode: no judges, Strata alone on the 4070 Ti with the context and slots last picked in the
# meter's Engine panel (first time: 1M x 1). Opens the meter window, then shows Strata's monitor in this terminal.
# q in the monitor detaches; the model keeps running. AEGIS mode: the AEGIS engine icon or the Engine panel.
set -u
STRATA_DIR="$HOME/ai-models/Strata-new/terminal"
METER=http://127.0.0.1:8181
PORT=8180
fail() { echo "$1"; read -rp "Press Enter to close."; exit 1; }
systemctl --user is-active -q strata-meter || systemctl --user start strata-meter
for _ in $(seq 30); do curl -sf "$METER/meter/api/state" >/dev/null && break; sleep 1; done
mode=$(curl -sf -X POST -H "Content-Type: application/json" -d '{"mode":"agentic"}' "$METER/meter/api/mode") \
  || fail "The meter did not answer on $METER; see: systemctl --user status strata-meter"
echo "Agentic mode: $mode"
for ((s = 0; s < 600; s++)); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  printf '\rLoading model... %ds' "$s"; sleep 1
done
echo
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || fail "Strata not ready after 10 minutes, see ~/.local/state/strata-meter/start-$PORT.log"
W="$HOME/ai-models/strata-meter/meter-window/target/release/meter-window"  # the small window; the browser until it is built
if [ -x "$W" ]; then setsid "$W" >/dev/null 2>&1 & else xdg-open "$METER/meter" >/dev/null 2>&1 & fi
cd "$STRATA_DIR" && .venv/bin/python strata.py monitor --url "http://127.0.0.1:$PORT"
