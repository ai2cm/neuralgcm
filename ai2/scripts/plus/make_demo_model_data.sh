#!/usr/bin/env bash
# Submits a beaker job writing the model data of neuralgcm/plus/configs/demo.yaml: the surface fields of the ERA5
# surface store and the demo's scale tables, as netCDF files in MODEL_DATA_DIR. Run once before training; rerunning
# overwrites the files with the same values.
#
#   ai2/scripts/plus/make_demo_model_data.sh [--dry-run]
set -euo pipefail

DRY_RUN=""
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=--dry-run ;;
    *) echo "ERROR: unknown argument $arg" >&2; exit 1 ;;
  esac
done
source "$(dirname "${BASH_SOURCE[0]}")/gantry_common.sh"

# Must match the data.datasets['era5:surface'] and model_data paths of configs/demo.yaml.
SURFACE=gs://ngcm-intermediate/datasets/era5_surface/1979-to-20260303_128x64_gauss_surface_stride6h.zarr
MODEL_DATA_DIR=gs://ngcm-intermediate/plus/model_data/demo_tl63

gantry run "${GANTRY_ARGS[@]}" \
  --name "ngcm-plus-demo-model-data-$COMMIT-$(date -u +%Y%m%d-%H%M)" \
  --description "Model data of neuralgcm/plus/configs/demo.yaml, written to $MODEL_DATA_DIR (commit $COMMIT)" \
  --gpus 0 \
  $DRY_RUN \
  -- python -m neuralgcm.plus.scripts.make_demo_model_data "$SURFACE" "$MODEL_DATA_DIR"
