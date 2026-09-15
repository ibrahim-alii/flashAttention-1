#!/usr/bin/env bash

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

LABEL="${1:-unlabeled}"
CSV="${CSV:-results/bench.csv}"
PRESET="${PRESET:-default}"
BUILD_DIR="build"
CONFIG="Release"

LOCKED=0

unlock_clocks() {
    if [[ "$LOCKED" -eq 1 ]]; then
        echo ""
        echo "[bench] restoring default clocks"
        nvidia-smi --reset-gpu-clocks    >/dev/null 2>&1
        nvidia-smi --reset-memory-clocks >/dev/null 2>&1
    fi
}
# Restore on normal exit, Ctrl-C, or crash -- never leave the GPU pinned.
trap unlock_clocks EXIT INT TERM

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[bench] WARNING: nvidia-smi not on PATH; cannot lock clocks."
    echo "[bench]          Results will be noisy. Treat deltas under ~20% as unproven."
else
    MAX_SM=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    MAX_MEM=$(nvidia-smi --query-gpu=clocks.max.memory --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')

    if [[ -n "${LOCK_SM:-}" ]]; then
        TARGET_SM="$LOCK_SM"
        WHY="LOCK_SM"
    elif [[ -n "${MAX_SM:-}" && "$MAX_SM" =~ ^[0-9]+$ ]]; then
        TARGET_SM=$(( MAX_SM * 80 / 100 ))
        WHY="80% of max ${MAX_SM}"
    fi

    if [[ -n "${TARGET_SM:-}" && "$TARGET_SM" =~ ^[0-9]+$ ]]; then
        echo "[bench] locking SM clock to ${TARGET_SM} MHz (${WHY})"
        if nvidia-smi --lock-gpu-clocks="${TARGET_SM},${TARGET_SM}" >/dev/null 2>&1; then
            LOCKED=1
        else
            echo "[bench] WARNING: could not lock SM clock (needs Administrator/root)."
            echo "[bench]          Re-run from an elevated shell for comparable numbers."
        fi
    fi

    # Memory clock locking is unsupported on many consumer cards; not fatal.
    if [[ -n "${MAX_MEM:-}" && "$MAX_MEM" =~ ^[0-9]+$ ]]; then
        if nvidia-smi --lock-memory-clocks="${MAX_MEM},${MAX_MEM}" >/dev/null 2>&1; then
            echo "[bench] locked memory clock to ${MAX_MEM} MHz"
            LOCKED=1
        fi
    fi

    if [[ "$LOCKED" -eq 1 ]]; then
        echo "[bench] settling for 5s at the pinned clock"
        sleep 5
    fi
fi

if [[ "${SKIP_BUILD:-0}" == "1" ]]; then
    echo "[bench] SKIP_BUILD=1: using the existing binary in $BUILD_DIR"
else
    if [[ ! -f "$BUILD_DIR/CMakeCache.txt" ]]; then
        echo "[bench] configuring preset '$PRESET'"
        cmake --preset "$PRESET" || exit 1
    fi
    echo "[bench] building preset '$PRESET'"
    if ! cmake --build --preset "$PRESET"; then
        echo "[bench] build failed; not benchmarking."
        echo "[bench] Re-run with SKIP_BUILD=1 to benchmark an existing binary:"
        echo "[bench]   SKIP_BUILD=1 scripts/bench.sh $LABEL"
        exit 1
    fi
fi

mkdir -p "$(dirname "$CSV")"

BIN=""
for candidate in \
    "$BUILD_DIR/$CONFIG/flashattn.exe" \
    "$BUILD_DIR/$CONFIG/flashattn" \
    "$BUILD_DIR/flashattn.exe" \
    "$BUILD_DIR/flashattn"
do
    if [[ -x "$candidate" ]]; then
        BIN="$candidate"
        break
    fi
done
[[ -n "$BIN" ]] || { echo "[bench] cannot find flashattn binary in $BUILD_DIR (config $CONFIG)"; exit 1; }

echo "[bench] running locked suite as label '$LABEL' -> $CSV"
echo ""
"$BIN" --suite --csv "$CSV" --label "$LABEL"
STATUS=$?

if [[ $STATUS -ne 0 ]]; then
    echo ""
    echo "[bench] run failed (exit $STATUS) -- most likely a correctness failure."
    exit $STATUS
fi

echo ""
echo "[bench] done. compare against a previous label with:"
echo "          python scripts/compare.py <old-label> $LABEL"
