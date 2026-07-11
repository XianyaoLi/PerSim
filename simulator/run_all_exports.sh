#!/bin/bash

SCENES=(
    "Rs_int"
    "Ihlen_1_int"
    "Merom_1_int"
    "Wainscott_0_int"
    "house_single_floor"
)

for scene in "${SCENES[@]}"
do
    echo "================================================="
    echo "Exporting: $scene"
    echo "================================================="
    python export_scene_layouts.py "$scene"
    echo ""
done

echo "================================================="
echo "All scenes exported. Verifying..."
echo "================================================="
ls -la output/scene_info/
