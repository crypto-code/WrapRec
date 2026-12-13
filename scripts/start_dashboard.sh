#!/usr/bin/env bash
# Sourced by run_baseline.sh / run_improved.sh:  start_dashboard PYTHON ROOT "ds/model ds/model ..." PORT
# Starts scripts/dashboard.py (detached, reused if already serving) and exports the live-run environment that
# main.py reads (CRAFT_LIVE_DIR, CRAFT_SESSION, CRAFT_QUEUE). Skipped when the port is not usable.
start_dashboard() {
    local py="$1" root="$2" cells="$3" port="${4:-8765}"
    export CRAFT_LIVE_DIR="$root/reports/live"
    export CRAFT_SESSION="$(date +%Y%m%d-%H%M%S)"
    export CRAFT_QUEUE="${cells// /,}"
    mkdir -p "$CRAFT_LIVE_DIR"
    local pidfile="$CRAFT_LIVE_DIR/dashboard.pid"
    if [ -f "$pidfile" ] && kill -0 "$(cut -d' ' -f1 "$pidfile")" 2>/dev/null; then
        port="$(cut -d' ' -f2 "$pidfile")"           # reuse the running server
    else
        nohup "$py" "$root/scripts/dashboard.py" --port "$port" --live_dir "$CRAFT_LIVE_DIR" \
            > "$CRAFT_LIVE_DIR/dashboard.log" 2>&1 < /dev/null &
        echo "$! $port" > "$pidfile"
        sleep 1
        if ! kill -0 "$(cut -d' ' -f1 "$pidfile")" 2>/dev/null; then
            echo "  Dashboard: could not start (see $CRAFT_LIVE_DIR/dashboard.log); continuing without it" >&2
            rm -f "$pidfile"; unset CRAFT_LIVE_DIR CRAFT_SESSION CRAFT_QUEUE
            return 0
        fi
    fi
    echo "  Dashboard: http://127.0.0.1:$port   (stop: kill \$(cut -d' ' -f1 $pidfile))"
}
