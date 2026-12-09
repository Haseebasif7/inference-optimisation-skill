#!/bin/bash
set -u

if [ $# -eq 0 ]; then
  echo "usage: queue.sh NAME [NAME...]   (runs configs/NAME.json in order, from the experiment directory)" >&2
  echo "env: QUEUE_LOCK, BENCH, BENCH_FLAGS, PYTHON. exit 75 = lock held, 1 = a run failed." >&2
  exit 2
fi

if [ -z "${QUEUE_CAFFEINATED:-}" ] && command -v caffeinate >/dev/null 2>&1; then
  QUEUE_CAFFEINATED=1 exec caffeinate -dimsu /bin/bash "$0" "$@"
fi

LOCK=${QUEUE_LOCK:-${TMPDIR:-/tmp}/inference-hillclimb.lock}
LOCK=${LOCK%/}
BENCH_PY=${BENCH:-$(cd "$(dirname "$0")" && pwd)/bench.py}

take_lock() {
  if mkdir "$LOCK" 2>/dev/null; then
    echo $$ > "$LOCK/pid"
    return 0
  fi
  return 1
}

if ! take_lock; then
  holder=$(cat "$LOCK/pid" 2>/dev/null || true)
  if [ -n "$holder" ] && kill -0 "$holder" 2>/dev/null; then
    echo "queue.sh: LOCK HELD: $LOCK is held by running PID $holder ($(ps -o command= -p "$holder" 2>/dev/null | cut -c1-80))." >&2
    echo "queue.sh: not running: $*  (wait for it, or kill PID $holder if it is really stuck)" >&2
    exit 75
  fi
  if [ -z "$holder" ]; then
    sleep 2
    holder=$(cat "$LOCK/pid" 2>/dev/null || true)
    if [ -n "$holder" ] && kill -0 "$holder" 2>/dev/null; then
      echo "queue.sh: LOCK HELD: $LOCK is held by running PID $holder." >&2
      exit 75
    fi
  fi
  echo "queue.sh: recovering stale lock $LOCK (PID ${holder:-unknown} is gone)" >&2
  rm -rf "$LOCK"
  if ! take_lock; then
    echo "queue.sh: LOCK HELD: another queue took $LOCK while recovering it." >&2
    exit 75
  fi
fi
trap 'rm -rf "$LOCK"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

PY="${PYTHON:-/usr/bin/python3}"
[ -x "$PY" ] || PY="$(command -v python3)"

failed=0
for n in "$@"; do
  cfg="configs/$n.json"
  if [ ! -f "$cfg" ]; then
    echo "done $n: MISSING $cfg"
    failed=1
    continue
  fi
  echo "start $n (progress: tail -f runs-$n.log)"
  "$PY" "$BENCH_PY" run "$cfg" ${BENCH_FLAGS:-} > "runs-$n.log" 2>&1
  rc=$?
  [ $rc -ne 0 ] && failed=1
  echo "done $n (exit $rc): $(tail -c 300 "runs-$n.log" | tr '\n' ' ' | cut -c1-200)"
done
echo QUEUE_DONE "$@"
exit $failed
