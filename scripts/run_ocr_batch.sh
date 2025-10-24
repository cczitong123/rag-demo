#!/bin/bash
INPUT_DIR="docs"
OUTPUT_DIR="data/ocr_rl"

for file in $INPUT_DIR/*.pdf; do
  echo "[🔍] Processing $file ..."
  python ragflow/deepdoc/vision/t_ocr.py --inputs="$file" --output_dir="$OUTPUT_DIR"
done
