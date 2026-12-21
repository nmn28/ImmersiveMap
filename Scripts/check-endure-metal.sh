#!/usr/bin/env bash
# Regenerate-and-diff drift check for Naga-generated Endure Metal shaders.
# Exits non-zero if any of the 8 generated `.metal` files in
# Sources/ImmersiveMap/Endure/Shaders differs from emit_endure_msl output
# for the pinned ImmersiveMapCore commit, or if any removed hand-written
# shader file reappears.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SHADERS_DIR="$REPO_ROOT/Sources/ImmersiveMap/Endure/Shaders"
PINNED_COMMIT="${ENDURE_MSL_SOURCE_COMMIT:-06c50475fbedcabae11b1d704802d5799f2db1fa}"

# Resolve ImmersiveMapCore checkout.
CORE_DIR="${IMMERSIVE_MAP_CORE_DIR:-}"
if [ -z "$CORE_DIR" ]; then
    for candidate in \
        "$REPO_ROOT/../ImmersiveMapCore" \
        "/tmp/audit_wt/ImmersiveMapCore" \
        "$REPO_ROOT/ImmersiveMapCore"; do
        if [ -f "$candidate/Cargo.toml" ]; then
            CORE_DIR="$candidate"
            break
        fi
    done
fi

if [ -z "$CORE_DIR" ] || [ ! -f "$CORE_DIR/Cargo.toml" ]; then
    echo "ERROR: Could not locate ImmersiveMapCore checkout. Set IMMERSIVE_MAP_CORE_DIR." >&2
    exit 1
fi

# Guard against reintroducing deleted hand-written Endure shaders or EndureUniforms.h.
FORBIDDEN=(
    "EndureBuildings.metal"
    "EndureInstanced.metal"
    "EndureKitTiles.metal"
    "EndureOverlays.metal"
    "EndureRasterOverlay.metal"
    "EndureWater.metal"
    "EndureWeather.metal"
    "EndureUniforms.h"
)
for legacy in "${FORBIDDEN[@]}"; do
    if [ -e "$SHADERS_DIR/$legacy" ]; then
        echo "ERROR: Legacy hand-written file must not exist: $SHADERS_DIR/$legacy" >&2
        exit 1
    fi
done

echo "Checking generated Endure Metal shaders against ImmersiveMapCore ($PINNED_COMMIT)..."
cargo run --manifest-path "$CORE_DIR/Cargo.toml" \
    -p map-shaders \
    --features msl-gen \
    --bin emit_endure_msl -- \
    --check \
    --out-dir "$SHADERS_DIR" \
    --source-commit "$PINNED_COMMIT"
