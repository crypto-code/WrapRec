#!/usr/bin/env bash
# Sourced by run_baseline.sh / run_improved.sh. The run script owns the dashboard for the length of the run:
#   start_dashboard PYTHON ROOT "ds/model ds/model ..." PORT   start scripts/dashboard.py, export the live-run
#                                                              environment main.py reads (CRAFT_LIVE_DIR, ...)
#   dashboard_wait                                             after the last cell: keep it up until q / Ctrl-C
# When the script ends (normally, q, Ctrl-C or SIGTERM) the server is stopped and reports/live is deleted: the live
# folder is only a scratch area; it is rebuilt on the next launch (finished cells come from reports/*.json).
# A server that is already running (started by another run) is reused and left alone.
: "${DASH_KEEP:=0}"
DASH_PID=""; DASH_URL=""; DASH_LIVE=""; DASH_OWNED=""

dashboard_stop() {
    trap - EXIT INT TERM
    if [ -n "$DASH_OWNED" ]; then
        [ -n "$DASH_PID" ] && kill "$DASH_PID" 2>/dev/null
        [ -n "$DASH_PID" ] && wait "$DASH_PID" 2>/dev/null
        [ -n "$DASH_LIVE" ] && rm -rf "$DASH_LIVE"
    fi
    return 0
}

start_dashboard() {
    local py="$1" root="$2" cells="$3" port="${4:-8765}"
    DASH_LIVE="$root/reports/live"
    local pidfile="$DASH_LIVE/dashboard.pid"
    export CRAFT_LIVE_DIR="$DASH_LIVE"
    export CRAFT_SESSION="$(date +%Y%m%d-%H%M%S)"
    export CRAFT_QUEUE="${cells// /,}"
    export CRAFT_RUN_PID="$$"
    if [ -f "$pidfile" ] && kill -0 "$(cut -d' ' -f1 "$pidfile")" 2>/dev/null; then
        DASH_URL="http://127.0.0.1:$(cut -d' ' -f2 "$pidfile")"          # reuse the running server
        echo "  Dashboard: $DASH_URL   (already running, started by another run)"
        return 0
    fi
    rm -rf "$DASH_LIVE"; mkdir -p "$DASH_LIVE"                            # stale leftovers of a crashed run
    "$py" "$root/scripts/dashboard.py" --port "$port" --live_dir "$DASH_LIVE" --parent_pid "$$" --clean_on_exit \
        > "$DASH_LIVE/dashboard.log" 2>&1 < /dev/null &
    DASH_PID=$!
    local i
    for i in $(seq 1 50); do                                              # the server writes its pid file once bound
        [ -s "$pidfile" ] && break
        kill -0 "$DASH_PID" 2>/dev/null || break
        sleep 0.2
    done
    if [ ! -s "$pidfile" ] || ! kill -0 "$DASH_PID" 2>/dev/null; then
        echo "  Dashboard: could not start; continuing without it. Log:" >&2
        sed 's/^/    /' "$DASH_LIVE/dashboard.log" >&2
        [ -n "$DASH_PID" ] && kill "$DASH_PID" 2>/dev/null
        rm -rf "$DASH_LIVE"; DASH_PID=""; DASH_LIVE=""
        unset CRAFT_LIVE_DIR CRAFT_SESSION CRAFT_QUEUE CRAFT_RUN_PID
        return 0
    fi
    DASH_OWNED=1
    DASH_URL="http://127.0.0.1:$(cut -d' ' -f2 "$pidfile")"
    trap dashboard_stop EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    echo "  Dashboard: $DASH_URL   (stops, and reports/live is deleted, when this script ends)"
}

dashboard_wait() {
    [ -n "$DASH_URL" ] || return 0
    if [ -z "$DASH_OWNED" ]; then
        echo "  Dashboard: $DASH_URL (owned by another run)"; return 0
    fi
    local key=""
    if [ -t 0 ]; then
        echo "  Dashboard stays live at $DASH_URL with the results. Press q or Ctrl-C to stop it."
        while kill -0 "$DASH_PID" 2>/dev/null; do
            if read -rsn1 -t 1 key; then
                if [ "$key" = "q" ] || [ "$key" = "Q" ]; then break; fi
            fi
        done
    elif [ "$DASH_KEEP" = "1" ]; then
        echo "  Dashboard stays live at $DASH_URL (no terminal: stop with Ctrl-C or kill $$)."
        while kill -0 "$DASH_PID" 2>/dev/null; do sleep 1; done
    else
        echo "  No terminal attached, so the dashboard stops now (use --keep-dashboard to keep it up)."
    fi
}
