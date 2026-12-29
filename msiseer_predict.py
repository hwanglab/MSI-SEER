"""
Step 2 — MSIDETECT features -> MSI-SEER slide-level MSI-H probability + Bayesian confidence score.

Feature normalization (--norm):
  reference (default)  z-score with fixed per-feature mean/SD of the model's training cohort, shipped
                       with the weights (<weights_dir>/<subdir>/norm_stats.npz). A slide's prediction does
                       not depend on which other slides are run with it; works for a single slide.
  cohort               z-score over all tiles of all slides given in one run (test-set normalization).
                       This is what the paper did. Predictions depend on which slides are run together;
                       use it only for a whole cohort run in one call (e.g. to reproduce the paper).
  On CPTAC-COAD (221 slides, colorectal model, seed 11111) `cohort` gives AUROC 0.896 (paper's per-slide
  predictions: 0.898); `reference` gives 0.884, with 13/221 calls at 0.5 differing from the paper.

Inputs:
  --features_dir   output of msiseer_preprocess.py (MODEL_0 ... MODEL_8)
  --weights_dir    trained MSI-SEER weights (available upon request), layout
                   <weights_dir>/<crc_yonsei1|gastric_tcga_stad_yonsei_classic>/MODEL_k/dgp_vi_j
  --msidetect_dir  Exp0_MODEL_Full ... Exp8_MODEL_Full (Zenodo 5151502); their classification
                   heads are the prior mean of the model
Output (--output_dir):
  predictions.tsv  slide_id, P_MSI_H, BCS, aleatoric, epistemic, call (MSI-H if P_MSI_H > 0.5)
  tiles/MODEL_k/<slide_id>_patch_maps.npz, _patch_probs.txt   tile-level outputs (for the heatmap)
"""
import argparse
import copy
import glob
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd

from models.utils import get_MSI_data_with_tileinfo, data_feature_mat, seed_everything
from msiseer.registry import WEIGHTS_SUBDIR

N_MODELS = 9


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--features_dir', required=True)
    p.add_argument('--cancer_type', required=True, choices=sorted(WEIGHTS_SUBDIR))
    p.add_argument('--weights_dir', required=True)
    p.add_argument('--msidetect_dir', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--seed', type=int, default=11111)
    p.add_argument('--norm', choices=['reference', 'cohort'], default='reference',
                   help='reference (default): fixed training-cohort mean/SD shipped with the weights; '
                        'cohort: z-score over the slides of this run, as in the paper')
    p.add_argument('--gpu_id', default='0')
    args = p.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    # imported after CUDA_VISIBLE_DEVICES is set (the model module picks its device at import)
    from models.wsl_binary_classifier_fea_vi_agg_ensemble import wsl_classifier, cal_unc_quntities

    weights = os.path.join(args.weights_dir, WEIGHTS_SUBDIR[args.cancer_type])
    for i in range(N_MODELS):
        for j in range(10):
            f = os.path.join(weights, f'MODEL_{i}', f'dgp_vi_{j}')
            if not os.path.isfile(f):
                raise FileNotFoundError(f'MSI-SEER weight file missing: {f}')

    if args.norm == 'reference':
        stats_file = os.path.join(weights, 'norm_stats.npz')
        if not os.path.isfile(stats_file):
            raise FileNotFoundError(f'{stats_file} missing (shipped with the MSI-SEER weights); '
                                    'or use --norm cohort with a whole cohort')
        ref_stats = np.load(stats_file)
    else:
        n_slides = len(glob.glob(os.path.join(args.features_dir, 'MODEL_0', '*.npz')))
        if n_slides < 30:
            print(f'[warning] --norm cohort with {n_slides} slides: normalization statistics from so few '
                  'slides are unstable and predictions can differ strongly from the paper. '
                  'Use --norm reference for small runs.')

    setting = SimpleNamespace(batch_size=8, max_epoch=100, minimum_epoch=75, sub_Ni=300, sel_instances='sampling',
                              nMCsamples=10, alpha=0.5, n_layers=6, n_RFs=100, ker_type='arccosin',
                              exp_ensemble=True, n_runs=10, flag_mean_function=True, iter_print=False,
                              save_directory=weights, w_pos=1.0, msidetect_dir=args.msidetect_dir)
    seed_everything(args.seed)
    print(f'[info] cancer_type={args.cancer_type}  weights={weights}  norm={args.norm}  seed={args.seed}')

    Yest_list = []
    for i in range(N_MODELS):
        names, tile_names, X, _, _ = get_MSI_data_with_tileinfo(os.path.join(args.features_dir, f'MODEL_{i}'))
        if i == 0:
            ref = copy.deepcopy(names)
        else:
            idx = [names.index(s) for s in ref]
            X = [X[k] for k in idx]
            tile_names = [tile_names[k] for k in idx]
        if args.norm == 'reference':
            mu, sd = ref_stats['mu'][i][None].copy(), ref_stats['sd'][i][None].copy()
        else:  # test-set z-score (paper)
            Xall = np.vstack(X)
            mu, sd = Xall.mean(axis=0, keepdims=True), Xall.std(axis=0, keepdims=True)
        sd[sd == 0] = 1.0
        X_cs = data_feature_mat(sample_ids=ref, tile_names=tile_names, data_mat=[(x - mu) / sd for x in X])

        model = wsl_classifier(X_cs, None, setting, str_trndata=f'MODEL_{i}')
        probs, _ = model.predict(np.arange(len(ref)), data_set_=X_cs,
                                 save_pred_path=os.path.join(args.output_dir, 'tiles', f'MODEL_{i}'))
        Yest_list.append(probs)
        print(f'[info] MODEL_{i} done ({len(ref)} slides)')

    Yest_all = [np.hstack([Yest_list[i][s] for i in range(N_MODELS)]) for s in range(len(ref))]
    p_bar, aleat, epist = cal_unc_quntities(Yest_all)
    p_bar, aleat, epist = p_bar.ravel(), aleat.ravel(), epist.ravel()
    df = pd.DataFrame({'slide_id': ref, 'P_MSI_H': p_bar, 'BCS': 1 - 2 * np.sqrt(aleat + epist),
                       'aleatoric': aleat, 'epistemic': epist})
    df['call'] = np.where(df['P_MSI_H'] > 0.5, 'MSI-H', 'MSS')
    df.to_csv(os.path.join(args.output_dir, 'predictions.tsv'), sep='\t', index=False)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
