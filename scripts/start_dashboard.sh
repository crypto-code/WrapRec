#!/usr/bin/env bash
# Sourced by run_baseline.sh / run_improved.sh. The run script owns its own dashboard for the length of the run:
#   start_dashboard PYTHON ROOT "ds/model ds/model ..." PORT   start scripts/dashboard.py on the first free port >= PORT
#                                                              and export the live-run environment main.py reads
#   dashboard_wait                                             after the last cell: keep it up until q / Ctrl-C
# Every run gets its own server, port (PORT, PORT+1, ... until one is free) and state folder
# reports/live/run-<session>-<pid>/, so several runs (e.g. different wrappers) can be live side by side. Only
# reports/live/curves/ is shared and kept: the per-epoch curves of finished cells stay inspectable on later launches.
# When the script ends (normally, q, Ctrl-C or SIGTERM) the server stops and the run's state folder is deleted.
: "${DASH_KEEP:=0}"
DASH_PID=""; DASH_URL=""; DASH_LIVE=""; DASH_OWNED=""

dashboard_stop() {
    trap - EXIT INT TERM
    if [ -n "$DASH_OWNED" ]; then
        [ -n "$DASH_PID" ] && kill "$DASH_PID" 2>/dev/null
        [ -n "$DASH_PID" ] && wait "$DASH_PID" 2>/dev/null
        [ -n "$DASH_LIVE" ] && rm -rf "$DASH_LIVE"                        # this run's scratch state; curves/ stays
    fi
    return 0
}

start_dashboard() {
    local py="$1" root="$2" cells="$3" port="${4:-8765}"
    local live_root="$root/reports/live" d
    export CRAFT_SESSION="$(date +%Y%m%d-%H%M%S)-$$"
    DASH_LIVE="$live_root/run-$CRAFT_SESSION"
    mkdir -p "$live_root/curves" "$DASH_LIVE"
    echo "$$" > "$DASH_LIVE/run.pid"
    for d in "$live_root"/run-*/; do                                      # state folders of runs that died without cleanup
        [ -f "$d/run.pid" ] && ! kill -0 "$(cat "$d/run.pid")" 2>/dev/null && rm -rf "$d"
    done
    export CRAFT_LIVE_DIR="$DASH_LIVE"
    export CRAFT_CURVES_DIR="$live_root/curves"
    export CRAFT_QUEUE="${cells// /,}"
    export CRAFT_RUN_PID="$$"
    local pidfile="$DASH_LIVE/dashboard.pid"
    "$py" "$root/scripts/dashboard.py" --port "$port" --live_dir "$DASH_LIVE" --curves_dir "$CRAFT_CURVES_DIR" \
        --parent_pid "$$" > "$DASH_LIVE/dashboard.log" 2>&1 < /dev/null &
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
        unset CRAFT_LIVE_DIR CRAFT_CURVES_DIR CRAFT_SESSION CRAFT_QUEUE CRAFT_RUN_PID
        return 0
    fi
    DASH_OWNED=1
    local got; got="$(cut -d' ' -f2 "$pidfile")"
    DASH_URL="http://127.0.0.1:$got"
    trap dashboard_stop EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    local note=""; [ "$got" != "$port" ] && note="port $port was busy, "
    echo "  Dashboard: $DASH_URL   (${note}stops when this script ends; curves in reports/live/curves are kept)"
}

dashboard_wait() {
    [ -n "$DASH_URL" ] || return 0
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
