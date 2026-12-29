"""
Step 3 — tile-level MSI-H probability heatmap over the slide thumbnail.

Tile probability = mean over the 9 models x 10 runs x 50 Monte Carlo samples of sigmoid(F),
where F is the tile-level output saved by msiseer_predict.py. Drawing follows the paper's Figure 4
code (Gaussian smoothing, 'cb.solstice' colour map from cblind, alpha 0.4 over the thumbnail).

Inputs: --features_dir (slides.tsv + thumbnails/ from msiseer_preprocess.py), --pred_dir (from
msiseer_predict.py). Optional --labels: a tab-separated file with columns slide_id and msi_status (e.g. MSI-H /
MSS); when given, the known label is shown in the title (for checking examples only; it is not used by the model).
Output (--pred_dir/heatmaps): <slide_id>_heatmap.png, <slide_id>_tile_probs.tsv
"""
import argparse
import os

import cblind  # noqa: F401  registers the 'cb.solstice' colour map with matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

from models.utils import fill_heatmap_grid_upscale

N_MODELS = 9
sigmoid_np = lambda x: 1.0 / (1.0 + np.exp(-x))


def tile_probs(pred_dir, slide_id):
    for i in range(N_MODELS):
        m = np.load(os.path.join(pred_dir, 'tiles', f'MODEL_{i}', f'{slide_id}_patch_maps.npz'), allow_pickle=True)
        if i == 0:
            ids, F = m['arr_0'], m['arr_1']
        else:
            if not np.array_equal(m['arr_0'], ids):
                raise ValueError(f'{slide_id}: tile order differs between MODEL_0 and MODEL_{i}')
            F = np.concatenate((F, m['arr_1']), axis=1)
    return ids, np.mean(sigmoid_np(F), axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--features_dir', required=True)
    p.add_argument('--pred_dir', required=True)
    p.add_argument('--labels', default=None, help='optional TSV with slide_id, msi_status (shown in the title)')
    args = p.parse_args()

    slides = pd.read_csv(os.path.join(args.features_dir, 'slides.tsv'), sep='\t')
    preds = pd.read_csv(os.path.join(args.pred_dir, 'predictions.tsv'), sep='\t').set_index('slide_id')
    labels = {}
    if args.labels:
        labels = pd.read_csv(args.labels, sep='\t').set_index('slide_id')['msi_status'].to_dict()
    out = os.path.join(args.pred_dir, 'heatmaps')
    os.makedirs(out, exist_ok=True)

    for r in slides.itertuples():
        ids, probs = tile_probs(args.pred_dir, r.slide_id)
        pd.DataFrame({'tile': ids, 'P_tile_MSI_H': probs}).to_csv(
            os.path.join(out, f'{r.slide_id}_tile_probs.tsv'), sep='\t', index=False)

        thumb = Image.open(os.path.join(args.features_dir, 'thumbnails', f'{r.slide_id}.png'))
        width, height = thumb.size
        heat = np.array(fill_heatmap_grid_upscale([r.width, r.height], r.tile_px, [width, height],
                                                  [str(t) for t in ids], probs))
        grid_h = int(r.height / r.tile_px)
        smooth = gaussian_filter(heat, sigma=np.sqrt(width / max(grid_h, 1)))

        fig = plt.figure(figsize=(8, 8 * height / width + 0.5))
        plt.imshow(thumb)
        plt.imshow(np.ma.array(smooth, mask=heat == 0), interpolation='hanning', alpha=0.4,
                   cmap=plt.get_cmap('cb.solstice', 20), vmin=0, vmax=1)
        cbar = plt.colorbar(fraction=0.046, pad=0.02)
        cbar.set_label('MSI-H predictive probability')
        s = preds.loc[r.slide_id]
        title = f'{r.slide_id}\nslide P(MSI-H) = {s.P_MSI_H:.3f}, BCS = {s.BCS:.3f}, {len(ids)} tiles'
        if r.slide_id in labels:
            title += f'\ntrue label: {labels[r.slide_id]}'
        plt.title(title, fontsize=9)
        plt.axis('off')
        plt.tight_layout()
        fig.savefig(os.path.join(out, f'{r.slide_id}_heatmap.png'), dpi=100)
        plt.close(fig)
        print(f'[done] {r.slide_id}: {len(ids)} tiles -> {out}/{r.slide_id}_heatmap.png')


if __name__ == '__main__':
    main()
