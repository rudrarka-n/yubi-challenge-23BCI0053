#!/bin/sh
set -e
if [ "$1" = "test" ]; then
  exec uv run --frozen pytest -q
fi
exec uv run --frozen callguard "$@"
