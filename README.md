# MSI-SEER

MSI-SEER predicts microsatellite instability (MSI) status from H&E-stained whole slide images (WSIs). It is a Bayesian, weakly supervised method: a deep Gaussian process (DGP) [1] models the MSI-H probability of each image tile, and the geometric mean of the odds pooling operator [2] combines the tile-level probabilities into a slide-level prediction with an uncertainty estimate. Tile features come from the MSIDETECT convolutional neural networks (CNNs) [4], used in a transfer learning framework; the paper also tested CTransPath [3] as a feature extractor. MSI-SEER was validated on gastric and colorectal cancer cohorts from diverse populations.

The paper: Park S, *et al.* Deep Gaussian process with uncertainty estimation for microsatellite instability and immunotherapy response prediction from histology. *npj Digital Medicine* **8**, 294 (2025). https://doi.org/10.1038/s41746-025-01580-8

![Workflow of summary of the study](./MSI-SEER_overivew.png)

*Study overview (Figure 1 of the paper).*

## Installation and requirements

```bash
conda env create -f environment.yml
conda activate msiseer
```

- `environment.yml` pins the versions with which the inference pipeline was tested (Python 3.10, PyTorch 2.1.2 with CUDA 12.1).
- A GPU is used if available; the models are small (ResNet-18), so a modest GPU is enough. Preprocessing took about 0.3 s per tile in our test (one NVIDIA H100 GPU). All tiles of a slide are held in memory during preprocessing (about 0.6 MB per tile, e.g. about 3 GB for 5,000 tiles).
- Prediction also runs without a GPU (tested on CPU: about 10 min for the ten example slides); preprocessing on CPU was not tested.
- Please keep the pinned OpenSlide version (`openslide-bin` 4.0.0.13): with `openslide-bin` 4.0.1.2 we found that the example DICOM slides, which are stored in a YCbCr colour format, are read with wrong colours.
- **A tumor mask is required for every slide** (see Step 1). We do not distribute a tumor detection model.
- Model files: see [Model weights and licenses](#model-weights-and-licenses).

## Quick start (example slides)

Either run the notebooks in order — `01_preprocess.ipynb`, `02_predict.ipynb`, `03_heatmap.ipynb` (they were executed before release, so the saved outputs show what to expect) — or run the same steps from the command line:

```bash
bash run_example.sh
```

This downloads ten CPTAC-COAD slides (about 1.3 GB), computes features, predicts MSI status and draws heatmaps into `outputs/`. To keep it small, `03_heatmap.ipynb` displays four of the ten heatmaps; all ten are written to `outputs/predictions/heatmaps/`.

## The pipeline

### Step 1 — preprocessing: `msiseer_preprocess.py`

```bash
python msiseer_preprocess.py --slide_list slides.tsv --msidetect_dir ./MSIDETECT_models --output_dir outputs/features
```
`slides.tsv` has three tab-separated columns: `slide_id`, `slide_path` (any format OpenSlide reads: .svs, .ndpi, DICOM, …), `tumor_mask_path`.

Per slide: tissue detection on the thumbnail → 256 µm × 256 µm tiles at full resolution (a tile is discarded if ≥ `--max_background`, default 0.5, of it is background, as in the paper) → tumor tiles only (a tile is kept if ≥ `--min_tumor`, default 0.5, of it lies inside the tumor mask; any non-zero mask pixel = tumor, mask at any downsample; masks can come from any tumor detector or manual annotation, e.g. QuPath) → Macenko stain normalization (target in `msiseer/assets/macenko_target.json`) → resize to 224 × 224 → 9 × 512 MSIDETECT features per tile. No tile images are written. Output: `MODEL_0` … `MODEL_8/<slide_id>.npz`, `slides.tsv`, slide thumbnails.

### Step 2 — prediction: `msiseer_predict.py`

```bash
python msiseer_predict.py --features_dir outputs/features --cancer_type crc \
    --weights_dir ./MSI-SEER_weights --msidetect_dir ./MSIDETECT_models --output_dir outputs/predictions
```
`--cancer_type crc` (colorectal) or `gastric`. Output `predictions.tsv`, one row per slide:
- `P_MSI_H` — predicted probability of MSI-H;
- `call` — MSI-H if `P_MSI_H` > 0.5. This cutoff is a default, not a tuned threshold; on CPTAC-COAD it over-calls MSI-H (see *Choosing a cutoff*);
- `BCS` — Bayesian confidence score, 1 − 2·√(aleatoric + epistemic uncertainty); higher = more confident;
- `aleatoric`, `epistemic` — the two uncertainty components.

Tile-level outputs are written to `outputs/predictions/tiles/` for the heatmaps. Prediction is Monte Carlo based; with the default `--seed 11111` results are reproducible on the same hardware and software.

**Feature normalization (`--norm`).** The features are z-scored before prediction.
- `--norm reference` (**default**): fixed per-feature mean and standard deviation of the training cohort's features (`norm_stats.npz`, shipped with the weights; colorectal: Yonsei-1, 174 slides; gastric: TCGA-STAD + Yonsei-Classic, 865 slides). A slide's prediction does not depend on which other slides are run with it, so this works for any number of slides, including one.
- `--norm cohort`: mean and standard deviation over all slides given in one run. **This is what the paper did.** Predictions then depend on which slides are run together, and with only a few slides they can differ strongly from the paper. Use it only for a whole cohort run in one call, e.g. to reproduce the paper.

How much the two settings change the predictions is shown in [How close the predictions are to the paper](#how-close-the-predictions-are-to-the-paper).

**Choosing a cutoff.** The model ranks MSI-H slides above MSS slides well, but the default 0.5 cutoff calls many MSS slides MSI-H on CPTAC-COAD. On the 221 CPTAC-COAD slides (53 MSI-H, 168 MSS; the paper's features, default `--norm reference`), the number of slides classified correctly at each cutoff is:

| Cutoff on `P_MSI_H` | MSI-H classified MSI-H | MSS classified MSS |
|---|---|---|
| 0.5 (default) | 51/53 | 91/168 |
| 0.7 | 44/53 | 127/168 |
| 0.8 | 37/53 | 139/168 |
| 0.9 | 29/53 | 155/168 |

These numbers describe one external cohort; they are not a recommended cutoff, and a cutoff chosen on them would be fitted to this cohort. For your own data, look at `P_MSI_H` together with `BCS` (low BCS = uncertain prediction), and choose any cutoff on data other than the data you evaluate.

### Step 3 — heatmaps: `msiseer_heatmap.py`

```bash
python msiseer_heatmap.py --features_dir outputs/features --pred_dir outputs/predictions
```
Tile-level MSI-H probabilities drawn over the slide thumbnail (`<slide_id>_heatmap.png`) and listed in `<slide_id>_tile_probs.tsv`, following the drawing code of the paper's Figure 4. Optional `--labels <file>` (tab-separated, columns `slide_id`, `msi_status`) adds the known MSI status to each title; it is for display only and is not used by the model.

## Example data

The examples are ten slides (5 MSI-H, 5 MSS) from the CPTAC-COAD collection (colorectal adenocarcinoma), which the paper used only as an external test set. They are listed with their MSI status in `examples/cptac_coad_examples.tsv`.

**These slides were deliberately selected for demonstration as clearly correctly classified cases and are not representative of performance.** On all 221 CPTAC-COAD slides (the paper's features, default `--norm reference`): AUROC 0.884; at the default 0.5 cutoff, 51/53 MSI-H and 91/168 MSS slides are classified correctly (see *Choosing a cutoff*). Selection rule: among the 221 slides, slides whose predicted probability was > 0.95 (true MSI-H) or < 0.10 (true MSS) with both `--norm reference` and `--norm cohort`; one slide per patient; the five patients per class with the highest BCS whose files OpenSlide reads.

`examples/download_cptac_examples.py` downloads them from the NCI Imaging Data Commons (data release v22, DICOM, no login) and checks their md5 sums. Later IDC releases re-encoded these slides in a different JPEG 2000 colour format that OpenSlide 4.0 cannot read. Tumor masks for the ten slides are in `examples/masks/`; they were made with the tumor detector used in the paper.

Data: National Cancer Institute Clinical Proteomic Tumor Analysis Consortium (CPTAC), CPTAC-COAD collection, The Cancer Imaging Archive, https://doi.org/10.7937/TCIA.YZWQ-ZZ63 (CC BY 4.0).

**Why there is no gastric example:** the public gastric cancer slides (TCGA-STAD) were used to train the gastric model, so they are not a fair example, and we cannot share our other gastric cancer slides.

## Changes from the previous version (December 2026)

- **Preprocessing added:** slide → tissue detection → 256 µm tiles → Macenko stain normalization → MSIDETECT features (`msiseer/`, `msiseer_preprocess.py`). The previous version started from precomputed features.
- **Command-line pipeline and notebooks:** `msiseer_preprocess.py`, `msiseer_predict.py`, `msiseer_heatmap.py`; executed notebooks `01_preprocess.ipynb`, `02_predict.ipynb`, `03_heatmap.ipynb`; `run_example.sh`.
- **Feature normalization:** new default `--norm reference`; the paper's per-cohort normalization is `--norm cohort`.
- **Model files:** the MSIDETECT models can be downloaded from their authors' Zenodo record [5151502](https://zenodo.org/records/5151502). The earlier download links for model weights and sample features were removed; trained MSI-SEER weights are available from the authors on request.
- **Example data:** ten public CPTAC-COAD slides with tumor masks, downloaded and md5-checked by a script, replace the previous sample features.
- **Outputs:** slide-level `P_MSI_H`, Bayesian confidence score (BCS) and uncertainty components; guidance on the 0.5 cutoff; tile-level heatmaps with optional known labels (`--labels`).
- **Environment:** `environment.yml` with pinned versions (it was referred to before but missing).
- **Original code:** small edits only — `models/wsl_binary_classifier_fea_vi_agg_ensemble.py`: file paths and device handling only; the model itself is unchanged. The matching setting (`model_ref_path` → `msidetect_dir`) was renamed in `script_msi_seer_train_inference.py` and `main_inference_heatmaps.ipynb`. In `script_msi_seer_train_inference.py` and `baselines/train_patch_level.py`, the internal dataset names were replaced by generic colorectal / gastric names (`CRC_train`, `Gastric_train`, …) and a local data path was removed.
- **Training code:** `script_msi_seer_train_inference.py` (training and testing) and `baselines/` (the paper's baseline CNNs) are provided for reference; only the inference pipeline above was tested for this release. `main_inference_heatmaps.ipynb` is the earlier inference notebook, which used sample features that are no longer distributed.

### How close the predictions are to the paper

**This release updates the pipeline used in the paper, so it does not reproduce the paper's predictions exactly. They are close, by the amounts below.** The preprocessing was re-implemented, the default feature normalization changed, and the code, software environment and GPU differ from the paper's run.

**Compared with the paper's predictions.** On the 221 CPTAC-COAD slides that the paper used as an external test set (colorectal model; 53 MSI-H, 168 MSS), we compared slide-level `P_MSI_H` with the paper's own per-slide predictions. *Difference* = |this release − paper| per slide; *different call* = the call at 0.5 differs from the paper's call at 0.5; *AUROC* is computed over the 221 slides against MSI status. Our runs use the default `--seed 11111`; the paper's seed is not known.

| Run | Slides | Mean difference | Median | Largest | Different call | AUROC |
|---|---|---|---|---|---|---|
| Paper | 221 | — | — | — | — | 0.898 |
| Released prediction code on the paper's features, `--norm cohort` (the paper's normalization) | 221 | 0.003 | 0.001 | 0.022 | 2 | 0.896 |
| Released prediction code on the paper's features, `--norm reference` (default) | 221 | 0.045 | 0.039 | 0.175 | 13 | 0.884 |

- With `--norm cohort`, the released code gives essentially the paper's predictions; the remaining differences are of the size of seed-to-seed Monte Carlo variation (each of four seeds differed from the paper by at most 0.019–0.030).
- The default `--norm reference` changes predictions more, because features are standardized with the training cohort's statistics rather than the test cohort's. On average it raises `P_MSI_H` on MSS slides (mean signed difference, this release − paper, +0.044) and changes it little on MSI-H slides (−0.007). We chose it as the default so that a slide's prediction does not depend on the other slides in the run. To compare with the paper, run a whole cohort with `--norm cohort`.

**Preprocessing.** We have not re-run the released preprocessing on all 221 slides. On the ten example slides, the full released pipeline (re-computed tiles and features) differed from the released prediction code on the paper's features for the same slides (both `--norm reference`) by at most 0.008 (median 0.0004). These slides were selected as clear cases with probabilities close to 0 or 1, where differences are necessarily small, so this does not show how close the preprocessing is on typical slides.

Known differences in the preprocessing:
- **Tile grid:** tiles start at the slide origin; in the paper, the grid origin differed per slide.
- **Tumor tiles:** the paper used an in-house tumor detector, which is not released; you provide a tumor mask. The example masks were made with that detector (stain-normalized input) on the released tile grid; on the ten example slides they select slightly fewer tumor tiles than the paper used (median absolute difference 11 %; per slide −24 % to +7 %).

## Model weights and licenses

| What | Where to get it | Put it in |
|---|---|---|
| MSIDETECT CNNs `Exp0_MODEL_Full` … `Exp8_MODEL_Full` (Echle *et al.* [4]) | Zenodo record [5151502](https://zenodo.org/records/5151502) (CC BY 4.0). These are the 9 PyTorch ResNet-18 models used here, not the 6 MATLAB models of record 3627523 | `./MSIDETECT_models/` |
| Trained MSI-SEER weights, incl. `norm_stats.npz` (feature statistics of the training cohort) | Available from the authors on request (see [Contact](#contact)); we are preparing an open release | `./MSI-SEER_weights/` |

The MSIDETECT CNNs are used twice: as tile feature extractors (classification head removed) and, through their classification heads, as the prior mean function of the DGP.

Expected layout of the MSI-SEER weights:
```
MSI-SEER_weights/
  crc_yonsei1/                         colorectal model (trained on Yonsei-1)
    norm_stats.npz                     feature normalization statistics of the training cohort
    MODEL_0/dgp_vi_0 ... MODEL_8/dgp_vi_9
  gastric_tcga_stad_yonsei_classic/    gastric model (trained on TCGA-STAD + Yonsei-Classic)
    norm_stats.npz
    MODEL_0/dgp_vi_0 ... MODEL_8/dgp_vi_9
```
As recommended in the paper, use the colorectal model trained on Yonsei-1 for colorectal slides and the gastric model trained on TCGA-STAD + Yonsei-Classic for gastric slides.

Licenses:
- **This repository:** the license will be added.
- Macenko stain normalization (`msiseer/preprocessing/macenko.py`) is based on HEnorm_python, © 2019 Mitko Veta and Geoffrey F. Schau, MIT License (`THIRD_PARTY_LICENSES/HEnorm_python_LICENSE.txt`), as modified by Isaiah Pressman for wsitiler (Jean R. Clemenceau). The tissue detection and tiling steps follow wsitiler.
- MSIDETECT models: Echle *et al.* [4], Zenodo 5151502, CC BY 4.0.
- Example slides: CPTAC-COAD, CC BY 4.0 (see [Example data](#example-data)).

## Contact

- Trained weights: please email **sunho (dot) park (at) vumc (dot) org** (replace (at) and (dot)).
- Questions about the code: please open a GitHub issue.

## AI assistance

The MSI-SEER model and its original training and inference code (`models/`, `script_msi_seer_train_inference.py`, `baselines/`) were written by the authors. For the December 2026 update, the preprocessing package (`msiseer/`), the command-line scripts (`msiseer_preprocess.py`, `msiseer_predict.py`, `msiseer_heatmap.py`), the notebooks `01`–`03`, `run_example.sh`, `examples/`, `environment.yml` and `CITATION.cff`, as well as small edits to the model-loading code in `models/wsl_binary_classifier_fea_vi_agg_ensemble.py` (file paths and device handling only; the model itself is unchanged) and edits to `script_msi_seer_train_inference.py` and `main_inference_heatmaps.ipynb` (the same setting; in the training script and `baselines/train_patch_level.py` also generic dataset names and no local data path), were drafted with an AI coding assistant (Claude, Anthropic, through Claude Code), following the authors' instructions. The authors reviewed the code and take responsibility for it. Its outputs were checked: on the 221 CPTAC-COAD slides, the released prediction code (`--norm cohort`) matches our internal pipeline run on the same features and seed (largest difference in slide-level probability 3 × 10⁻⁸); against the paper's original per-slide predictions the largest difference is 0.02, the size of seed-to-seed variation.

## Citation

If you use MSI-SEER, please cite the paper (see also `CITATION.cff`):

Park S, Pettigrew MF, Cha YJ, Kim I-H, Kim M, Banerjee I, Barnfather I, Clemenceau JR, Jang I, Kim H, Kim Y, Pai RK, Park JH, Samadder NJ, Song KY, Sung J-Y, Cheong J-H, Kang J, Lee SH, Wang SC, Hwang TH. Deep Gaussian process with uncertainty estimation for microsatellite instability and immunotherapy response prediction from histology. *npj Digital Medicine* **8**, 294 (2025). https://doi.org/10.1038/s41746-025-01580-8

## References

[1] Damianou, A., Lawrence, N.: Deep Gaussian Processes. In: Carvalho, C.M., Ravikumar, P. (eds.) Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS), vol. 31. Scottsdale, Arizona, USA, pp. 207–215 (2013)

[2] Satopaa, V.A., Baron, J., Foster, D.P., Mellers, B.A., Tetlock, P.E., Ungar, L.H.: Combining multiple probability predictions using a simple logit model. International Journal of Forecasting 30(2), 344–356 (2014). https://doi.org/10.1016/j.ijforecast.2013.09.009

[3] Wang, X., Yang, S., Zhang, J., Wang, M., Zhang, J., Yang, W., Huang, J., Han, X.: Transformer-based unsupervised contrastive learning for histopathological image classification. Medical Image Analysis 81, 102559 (2022).

[4] Echle, A., Grabsch, H.I., Quirke, P., van den Brandt, P.A., West, N.P., Hutchins, G.G.A., Heij, L.R., Tan, X., Richman, S.D., Krause, J., Alwers, E., Jenniskens, J., Offermans, K., Gray, R., Brenner, H., Chang-Claude, J., Trautwein, C., Pearson, A.T., Boor, P., Luedde, T., Gaisa, N.T., Hoffmeister, M., Kather, J.N.: Clinical-Grade Detection of Microsatellite Instability in Colorectal Tumors by Deep Learning. Gastroenterology 159(4), 1406–1416 (2020).
