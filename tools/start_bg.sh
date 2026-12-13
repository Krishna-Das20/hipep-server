#!/usr/bin/env bash
# Start the HIP EP server in the background and record the PID that actually owns the port (not a wrapper's).
#   start_bg.sh <logfile> <pidfile> [server args...]      e.g. start_bg.sh server_mtp.log /tmp/s.pid --engine mtp --port 8080
set -u
LOG=$1; PIDF=$2; shift 2
PORT=8091; prev=""
for a in "$@"; do [ "$prev" = "--port" ] && PORT=$a; prev=$a; done
if ss -ltn | grep -q ":$PORT "; then echo "port $PORT already in use:"; ss -ltnp | grep ":$PORT "; exit 1; fi
nohup "$(dirname "$0")/../scripts/run.sh" "$@" > "$LOG" 2>&1 &
W=$!
for i in $(seq 120); do
  O=$(ss -ltnpH "sport = :$PORT" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [ -n "$O" ] && { echo "$O" > "$PIDF"; echo "server pid $O owns port $PORT (wrapper $W)"; exit 0; }
  kill -0 $W 2>/dev/null || { echo "server exited before listening:"; tail -n 5 "$LOG"; exit 1; }
  sleep 1
done
echo "port $PORT not listening after 120 s"; exit 1
