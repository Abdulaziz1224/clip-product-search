#!/bin/sh
set -e
case "$1" in
  serve|"")
    exec uvicorn server:app --host 0.0.0.0 --port "${PORT:-8000}"
    ;;
  embed)
    shift
    exec python embed_index.py "$@"
    ;;
  search)
    shift
    exec python search.py "$@"
    ;;
  sh|bash|python)
    exec "$@"
    ;;
  *)
    # treat anything else as a command to run
    exec "$@"
    ;;
esac
