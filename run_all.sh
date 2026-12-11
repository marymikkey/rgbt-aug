#!/usr/bin/env bash
# Whole experiment: references -> augmented data -> three datasets -> training -> metrics.
# Usage: LLVIP=/data/LLVIP FORK=~/YOLOv11-RGBT MODALITY=rgbt WORKERS=8 ./run_all.sh
set -euo pipefail

LLVIP=${LLVIP:?set LLVIP to the folder with visible/ infrared/ Annotations/}
MODALITY=${MODALITY:-rgb}
WORKERS=${WORKERS:-8}
SEED=${SEED:-0}
FORK_ARG=()
if [[ -n "${FORK:-}" ]]; then FORK_ARG=(--fork "$FORK"); fi

python -m scripts.reference_stats --llvip "$LLVIP" --out out/reference_stats.json

python -m scripts.generate --llvip "$LLVIP" --config configs/geometry.yaml --out out/aug_geometry --workers "$WORKERS"
python -m scripts.generate --llvip "$LLVIP" --config configs/full.yaml --out out/aug_full --workers "$WORKERS"

python -m scripts.build_dataset --llvip "$LLVIP" --out out/yolo_none
python -m scripts.build_dataset --llvip "$LLVIP" --aug out/aug_geometry --out out/yolo_geometry
python -m scripts.build_dataset --llvip "$LLVIP" --aug out/aug_full --out out/yolo_full

for MODE in none geometry full; do
  python -m scripts.train --data "out/yolo_$MODE" --mode "$MODE" --modality "$MODALITY" --seed "$SEED" "${FORK_ARG[@]}"
  python -m scripts.evaluate --weights "runs/${MODE}_${MODALITY}_seed${SEED}/weights/best.pt" \
    --data "out/yolo_$MODE" --modality "$MODALITY" --llvip "$LLVIP" "${FORK_ARG[@]}" \
    --out "results/${MODE}_${MODALITY}.json"
done

python -m scripts.check_export --llvip "$LLVIP" --aug out/aug_full \
  --preds "runs/eval/full_${MODALITY}/labels"
python -m scripts.summary
