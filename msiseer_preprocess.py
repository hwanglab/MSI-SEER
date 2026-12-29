"""
Step 1 — slide -> tiles -> Macenko -> MSIDETECT features.

Input: a tab-separated slide list with columns  slide_id, slide_path, tumor_mask_path
  slide_path: any format OpenSlide opens (.svs, .ndpi, DICOM WSI file, ...)
  tumor_mask_path: binary image covering the whole slide (non-zero = tumor)
Output (--output_dir):
  MODEL_0 ... MODEL_8/<slide_id>.npz   Fea (N_tiles x 512), Info (tile ids)
  MODEL_k/label_info.txt               slide list (label NA)
  slides.tsv                           slide size, mpp, tile size, number of tiles
  thumbnails/<slide_id>.png            slide thumbnail for the heatmap

Example:
  python msiseer_preprocess.py --slide_list slides.tsv --msidetect_dir ./MSIDETECT_models \
      --output_dir ./outputs/features
"""
import argparse
import os
import time

import numpy as np
import openslide
import pandas as pd
import torch

from msiseer.preprocessing.macenko import MacenkoNormalizer
from msiseer.preprocessing.tiling import TILE_SIZE_UM, get_tiles, load_tumor_mask, slide_mpp, tile_name
from msiseer.preprocessing.features_msidetect import N_MODELS, load_msidetect_models, read_tiles, extract_features

THUMB_MAX = 2048


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--slide_list', required=True, help='TSV: slide_id, slide_path, tumor_mask_path (header row)')
    p.add_argument('--msidetect_dir', required=True, help='folder with Exp0_MODEL_Full ... Exp8_MODEL_Full')
    p.add_argument('--output_dir', required=True)
    p.add_argument('--max_background', type=float, default=0.5,
                   help='discard a tile if its background fraction is >= this (paper: 0.5)')
    p.add_argument('--min_tumor', type=float, default=0.5,
                   help='keep a tile if the tumor-mask fraction of the tile is >= this (default 0.5)')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    slides = pd.read_csv(args.slide_list, sep='\t')
    missing = {'slide_id', 'slide_path', 'tumor_mask_path'} - set(slides.columns)
    if missing:
        raise ValueError(f'slide list is missing columns: {sorted(missing)}')

    device = torch.device(args.device)
    normalizer = MacenkoNormalizer()
    models = load_msidetect_models(args.msidetect_dir, device)
    for i in range(N_MODELS):
        os.makedirs(os.path.join(args.output_dir, f'MODEL_{i}'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'thumbnails'), exist_ok=True)
    print(f'[info] device={device}  slides={len(slides)}  max_background={args.max_background}  '
          f'min_tumor={args.min_tumor}')

    info = []
    for r in slides.itertuples():
        t0 = time.time()
        wsi = openslide.OpenSlide(r.slide_path)
        tiles, tile_px = get_tiles(wsi, load_tumor_mask(r.tumor_mask_path), TILE_SIZE_UM,
                                   args.max_background, args.min_tumor)
        w0, h0 = wsi.level_dimensions[0]
        s = THUMB_MAX / max(w0, h0)
        wsi.get_thumbnail((round(w0 * s), round(h0 * s))).convert('RGB').save(
            os.path.join(args.output_dir, 'thumbnails', f'{r.slide_id}.png'))
        if len(tiles) == 0:
            print(f'[skip] {r.slide_id}: no tile passes the background and tumor rules')
            wsi.close()
            continue
        feats = extract_features(read_tiles(wsi, tiles, tile_px, normalizer), models, device, args.batch_size)
        wsi_mpp = slide_mpp(wsi)
        wsi.close()
        names = np.array([tile_name(x, y, tile_px) for x, y in zip(tiles['x'], tiles['y'])])
        for i in range(N_MODELS):
            np.savez(os.path.join(args.output_dir, f'MODEL_{i}', f'{r.slide_id}.npz'), Fea=feats[i], Info=names)
        info.append({'slide_id': r.slide_id, 'width': w0, 'height': h0, 'mpp': wsi_mpp,
                     'tile_px': tile_px, 'n_tiles': len(tiles)})
        print(f'[done] {r.slide_id}: {len(tiles)} tiles ({tile_px} px) in {time.time() - t0:.0f} s')

    df = pd.DataFrame(info)
    df.to_csv(os.path.join(args.output_dir, 'slides.tsv'), sep='\t', index=False)
    lab = pd.DataFrame({'pID': df['slide_id'], 'label': 'NA', 'Ni': df['n_tiles'], 'tmp': ''})
    for i in range(N_MODELS):
        lab.to_csv(os.path.join(args.output_dir, f'MODEL_{i}', 'label_info.txt'), sep='\t', index=False)
    print(f'[info] features for {len(df)}/{len(slides)} slides in {args.output_dir}')


if __name__ == '__main__':
    main()
