#!/bin/bash
# MSI-SEER on the CPTAC-COAD examples, command line only (same steps as the notebooks).
# Needs: conda env from environment.yml; ./MSIDETECT_models (Zenodo 5151502); ./MSI-SEER_weights (on request).
set -euo pipefail
python examples/download_cptac_examples.py --out_dir examples/data
python msiseer_preprocess.py --slide_list examples/data/slides.tsv --msidetect_dir ./MSIDETECT_models --output_dir outputs/features
python msiseer_predict.py --features_dir outputs/features --cancer_type crc --weights_dir ./MSI-SEER_weights \
    --msidetect_dir ./MSIDETECT_models --output_dir outputs/predictions
python msiseer_heatmap.py --features_dir outputs/features --pred_dir outputs/predictions --labels examples/cptac_coad_examples.tsv
