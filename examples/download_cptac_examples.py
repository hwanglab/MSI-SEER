"""
Download the CPTAC-COAD example slides used in the notebooks.

Source: NCI Imaging Data Commons (IDC), collection cptac_coad, data release v22 (DICOM whole-slide images,
public bucket, no login). Each file is fetched by URL and checked against its md5
(examples/cptac_coad_example_files.tsv). Later IDC releases re-encoded these slides in a JPEG 2000 colour
format that OpenSlide cannot read, so the v22 files are used.
Data: National Cancer Institute Clinical Proteomic Tumor Analysis Consortium (CPTAC), CPTAC-COAD collection,
The Cancer Imaging Archive, https://doi.org/10.7937/TCIA.YZWQ-ZZ63 (CC BY 4.0).

Writes <out_dir>/slides/<slide_id>/*.dcm and <out_dir>/slides.tsv (slide_id, slide_path, tumor_mask_path)
for msiseer_preprocess.py. Tumor masks are read from examples/masks/<slide_id>.png.

Usage:  python examples/download_cptac_examples.py --out_dir examples/data
"""
import argparse
import hashlib
import os
import shutil
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def md5sum(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out_dir', default=os.path.join('examples', 'data'))
    p.add_argument('--mask_dir', default=os.path.join('examples', 'masks'))
    args = p.parse_args()

    ex = pd.read_csv(os.path.join(HERE, 'cptac_coad_examples.tsv'), sep='\t')
    files = pd.read_csv(os.path.join(HERE, 'cptac_coad_example_files.tsv'), sep='\t')
    rows = []
    for r in ex.itertuples():
        d = os.path.join(args.out_dir, 'slides', r.slide_id)
        os.makedirs(d, exist_ok=True)
        for f in files[files.slide_id == r.slide_id].itertuples():
            dst = os.path.join(d, f.file)
            if not (os.path.isfile(dst) and md5sum(dst) == f.md5):
                with urllib.request.urlopen(f.url) as src, open(dst + '.part', 'wb') as out:
                    shutil.copyfileobj(src, out, 1 << 24)
                os.replace(dst + '.part', dst)
                if md5sum(dst) != f.md5:
                    raise RuntimeError(f'md5 mismatch for {dst} ({f.url})')
        rows.append({'slide_id': r.slide_id, 'slide_path': os.path.join(d, r.level0_file),
                     'tumor_mask_path': os.path.join(args.mask_dir, f'{r.slide_id}.png')})
        print(f'[ok] {r.slide_id}')
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'slides.tsv'), sep='\t', index=False)
    print(f'[ok] slide list: {os.path.join(args.out_dir, "slides.tsv")}')


if __name__ == '__main__':
    main()
