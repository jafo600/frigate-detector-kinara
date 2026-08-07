#!/usr/bin/env bash
set -euo pipefail

SRC_ROOT="${1:-}"
MODEL_SRC="${2:-}"
DST_ROOT="${3:-/opt/kinara}"

if [[ -z "$SRC_ROOT" || -z "$MODEL_SRC" ]]; then
    echo "Użycie: $0 <źródło-sdk> <model.dvm> [katalog-docelowy]"
    exit 1
fi

DVAPI_SRC="$SRC_ROOT/art/linux/x86/include/dvapi.py"
LIB_SRC="$SRC_ROOT/art/linux/x86/lib/libaraclient_x86_64.so"

for f in "$DVAPI_SRC" "$LIB_SRC" "$MODEL_SRC"; do
    if [[ ! -f "$f" ]]; then
        echo "Brak pliku: $f"
        exit 1
    fi
done

mkdir -p \
    "$DST_ROOT/art/linux/x86/include" \
    "$DST_ROOT/art/linux/x86/lib" \
    "$DST_ROOT/models"

install -m 0644 "$DVAPI_SRC" \
    "$DST_ROOT/art/linux/x86/include/dvapi.py"

install -m 0644 "$LIB_SRC" \
    "$DST_ROOT/art/linux/x86/lib/libaraclient_x86_64.so"

install -m 0644 "$MODEL_SRC" \
    "$DST_ROOT/models/model.dvm"

echo "Kinara runtime przygotowany w: $DST_ROOT"
echo "  dvapi.py: OK"
echo "  libaraclient_x86_64.so: OK"
echo "  model.dvm: OK"
