#!/usr/bin/env bash
set -euo pipefail
WEBSITE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$WEBSITE_ROOT"
# Keep Quarto's own cache/data in this checkout instead of writing user directories.
export XDG_CACHE_HOME="$WEBSITE_ROOT/.tools/cache"
export XDG_DATA_HOME="$WEBSITE_ROOT/.tools/data"
mkdir -p "$XDG_CACHE_HOME" "$XDG_DATA_HOME"

if [[ -n "${QUARTO_BIN:-}" ]]; then
  WEBSITE_QUARTO="$QUARTO_BIN"
elif [[ -x "$WEBSITE_ROOT/.tools/quarto-1.10.20/bin/quarto" ]]; then
  WEBSITE_QUARTO="$WEBSITE_ROOT/.tools/quarto-1.10.20/bin/quarto"
elif command -v quarto >/dev/null 2>&1; then
  WEBSITE_QUARTO="$(command -v quarto)"
else
  echo 'Quarto is missing. See website/BUILDING.md for the pinned local installation.' >&2
  exit 1
fi

WEBSITE_ACTION="${1:-render}"
if [[ $# -gt 0 ]]; then shift; fi
case "$WEBSITE_ACTION" in
  render)
    "$WEBSITE_QUARTO" render "$@"
    python3 tools/check_site.py _site
    ;;
  preview)
    exec "$WEBSITE_QUARTO" preview --host 127.0.0.1 --port 8765 --no-browser "$@"
    ;;
  version)
    exec "$WEBSITE_QUARTO" --version
    ;;
  check)
    exec python3 tools/check_site.py _site "$@"
    ;;
  *)
    echo 'Usage: ./build.sh [render|preview|version|check] [options]' >&2
    exit 2
    ;;
esac
