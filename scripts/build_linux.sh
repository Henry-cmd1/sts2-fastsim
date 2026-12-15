#!/usr/bin/env bash
# Build the fast runner on Linux. Paths come from environment variables (no machine-specific paths):
#   MAIN_REPO  checkout of slay-the-spire-2-ai   (default /work/slay-the-spire-2-ai)
#   STS2_GAME  folder with the game's own files (sts2.dll and data); mounted, never bundled
set -euo pipefail
MAIN_REPO="${MAIN_REPO:-/work/slay-the-spire-2-ai}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1
cd "$HERE"
python3 runner/setup_fast.py --main "$MAIN_REPO" --allow-unverified "$@"
echo "built; runner folder recorded in .build/fastsim.json (set FASTSIM_RUNNER to override)"
