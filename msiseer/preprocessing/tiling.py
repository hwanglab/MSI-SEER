"""
Whole-slide tiling for MSI-SEER.

Tissue detection follows the tiler used to compute the MSI-SEER features (wsitiler, Jean R. Clemenceau,
2021): lowest-resolution thumbnail -> grayscale -> Otsu threshold -> remove small objects -> morphological
closing and opening. Tiles: fixed 256 um grid at level 0 starting at the slide origin (in the paper, the
grid origin differed per slide).

Tile selection (two rules, both applied):
  1. Background: a tile is discarded if its background (non-tissue) fraction is >= max_background.
     Default 0.5, from the paper (Methods, Image preprocessing): "an image tile containing
     non-tissue regions or consisting of >=50% of white background was discarded".
  2. Tumor: the paper used only tiles "containing mainly tumor". MSI-SEER does not ship a tumor
     detector; the user provides a binary tumor mask per slide (see load_tumor_mask). A tile is kept
     if the masked fraction of the tile is >= min_tumor (default 0.5).
"""
from math import ceil

import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects, closing, opening, footprint_rectangle

TILE_SIZE_UM = 256.0      # tile side length in microns (paper)
NOISE_SIZE_UM = 256       # tissue-mask objects smaller than this are removed


def slide_mpp(wsi):
    """Microns per pixel at level 0."""
    mpp = wsi.properties.get('openslide.mpp-x')
    if mpp is None:
        raise ValueError('The slide has no openslide.mpp-x property; the 256 um tile size cannot be set.')
    return float(mpp)


def tissue_mask_from_thumbnail(wsi, noise_size_um=NOISE_SIZE_UM):
    """Binary tissue mask on the lowest-resolution level. Returns (mask, thumbnail_ratio)."""
    w0 = wsi.level_dimensions[0][0]
    thumb = np.array(wsi.get_thumbnail(size=wsi.level_dimensions[-1]).convert('RGB'))
    gray = (rgb2gray(thumb) * 255).astype(np.uint8)
    ratio = w0 / gray.shape[1]
    noise_pix = round(noise_size_um / (slide_mpp(wsi) * ratio))
    mask = gray < threshold_otsu(gray)
    mask = remove_small_objects(mask, max(noise_pix, 1))
    mask = closing(mask, footprint_rectangle((5, 5)))
    mask = opening(mask, footprint_rectangle((5, 5)))
    return mask, ratio


def load_tumor_mask(path):
    """Load a binary tumor mask (PNG/TIFF/JPG). Any non-zero pixel = tumor.

    The mask must cover the whole slide (level 0 extent) at any downsample, i.e. its aspect ratio
    must match the slide. It is rescaled to the slide internally.
    """
    m = np.array(Image.open(path).convert('L')) > 0
    if not m.any():
        raise ValueError(f'Tumor mask is empty: {path}')
    return m


def get_tiles(wsi, tumor_mask, tile_size_um=TILE_SIZE_UM, max_background=0.5, min_tumor=0.5):
    """Tile grid at level 0. Returns (DataFrame[x, y, tissue_fraction, tumor_fraction], tile_px)."""
    w0, h0 = wsi.level_dimensions[0]
    tile_px = round(tile_size_um / slide_mpp(wsi))

    tissue, ratio = tissue_mask_from_thumbnail(wsi)
    t_px = ceil(tile_px / ratio)
    tile_area = t_px * t_px

    # tumor mask -> same grid as the tissue mask
    if abs(tumor_mask.shape[1] / tumor_mask.shape[0] - w0 / h0) > 0.02 * (w0 / h0):
        raise ValueError(f'Tumor mask aspect ratio {tumor_mask.shape[1]}x{tumor_mask.shape[0]} does not '
                         f'match the slide {w0}x{h0}.')
    tumor = np.array(Image.fromarray(tumor_mask.astype(np.uint8) * 255).resize(
        (tissue.shape[1], tissue.shape[0]), Image.Resampling.NEAREST)) > 0

    rows = []
    for ty in range(ceil(h0 / tile_px)):
        for tx in range(ceil(w0 / tile_px)):
            x, y = tx * tile_px, ty * tile_px
            x0, y0 = int(x / ratio), int(y / ratio)
            x1, y1 = min(x0 + t_px, tissue.shape[1]), min(y0 + t_px, tissue.shape[0])
            sub = tissue[y0:y1, x0:x1]
            if sub.size == 0:
                continue
            tissue_frac = sub.sum() / tile_area
            tumor_frac = tumor[y0:y1, x0:x1].sum() / tile_area
            if (1.0 - tissue_frac) < max_background and tumor_frac >= min_tumor:
                rows.append({'x': x, 'y': y, 'tissue_fraction': tissue_frac, 'tumor_fraction': tumor_frac})
    return pd.DataFrame(rows, columns=['x', 'y', 'tissue_fraction', 'tumor_fraction']), tile_px


def tile_name(x, y, tile_px):
    """Tile id used in the feature files and heatmaps."""
    return f'__x{x}_y{y}_dx{tile_px}_dy{tile_px}'
