"""
Macenko stain normalization (numpy), as used in the MSI-SEER paper.

Method: Macenko et al., "A method for normalizing histology slides for quantitative
analysis", IEEE ISBI 2009.

Code based on HEnorm_python (https://github.com/schaugf/HEnorm_python),
Copyright (c) 2019 Mitko Veta and Geoffrey F. Schau, MIT License
(see THIRD_PARTY_LICENSES/HEnorm_python_LICENSE.txt), as modified by Isaiah Pressman
for wsitiler (Jean R. Clemenceau).

The stain target (HERef, maxCRef) is shipped as numbers in
msiseer/assets/macenko_target.json instead of a reference image. These are the values
obtained by fitting this normalizer to the reference image used in the paper, so the
stain target is identical to the paper's.
"""
import json
import os

import numpy as np

DEFAULT_TARGET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              'assets', 'macenko_target.json')


class MacenkoNormalizer:
    """Numpy Macenko stain normalizer."""

    def __init__(self, target_json=DEFAULT_TARGET):
        if target_json is None:
            # HEnorm_python defaults (not the paper's target)
            self.HERef = np.array([[0.5626, 0.2159],
                                   [0.7201, 0.8012],
                                   [0.4062, 0.5581]])
            self.maxCRef = np.array([1.9705, 1.0308])
        else:
            self.load_target(target_json)

    @staticmethod
    def _get_HE_maxC(img, Io=240, alpha=1, beta=0.15):
        """Stain basis HE (3, 2) and 99th-percentile concentrations maxC (2,) of an RGB uint8 image."""
        img = img.reshape((-1, 3))
        OD = -np.log((img.astype(np.float32) + 1) / Io)
        ODhat = OD[~np.any(OD < beta, axis=1)]
        if ODhat.shape[0] < 10:
            raise ValueError("Too few valid OD pixels for Macenko decomposition")
        eigvals, eigvecs = np.linalg.eigh(np.cov(ODhat.T))
        That = ODhat.dot(eigvecs[:, 1:3])
        phi = np.arctan2(That[:, 1], That[:, 0])
        minPhi = np.percentile(phi, alpha)
        maxPhi = np.percentile(phi, 100 - alpha)
        vMin = eigvecs[:, 1:3].dot(np.array([(np.cos(minPhi), np.sin(minPhi))]).T)
        vMax = eigvecs[:, 1:3].dot(np.array([(np.cos(maxPhi), np.sin(maxPhi))]).T)
        if vMin[0] > vMax[0]:
            HE = np.array((vMin[:, 0], vMax[:, 0])).T
        else:
            HE = np.array((vMax[:, 0], vMin[:, 0])).T
        Y = np.reshape(OD, (-1, 3)).T
        C = np.linalg.lstsq(HE, Y, rcond=None)[0]
        maxC = np.array([np.percentile(C[0, :], 99), np.percentile(C[1, :], 99)])
        return HE, maxC

    def fit(self, reference_img):
        """Fit the stain target to a reference RGB uint8 image."""
        self.HERef, self.maxCRef = self._get_HE_maxC(reference_img)

    def save_target(self, path):
        with open(path, 'w') as f:
            json.dump({'HERef': self.HERef.tolist(), 'maxCRef': self.maxCRef.tolist(),
                       'dtype': str(self.HERef.dtype)}, f, indent=2)

    def load_target(self, path):
        with open(path) as f:
            d = json.load(f)
        dtype = np.dtype(d.get('dtype', 'float64'))
        self.HERef = np.array(d['HERef'], dtype=dtype)
        self.maxCRef = np.array(d['maxCRef'], dtype=dtype)

    def transform(self, img, Io=240, alpha=1, beta=0.15):
        """Normalize an RGB uint8 tile. Tiles with < 10 stained pixels are returned unchanged."""
        h, w, c = img.shape
        img_flat = img.reshape((-1, 3))
        OD = -np.log((img_flat.astype(np.float32) + 1) / Io)
        ODhat = OD[~np.any(OD < beta, axis=1)]
        if ODhat.shape[0] < 10:
            return img
        eigvals, eigvecs = np.linalg.eigh(np.cov(ODhat.T))
        That = ODhat.dot(eigvecs[:, 1:3])
        phi = np.arctan2(That[:, 1], That[:, 0])
        minPhi = np.percentile(phi, alpha)
        maxPhi = np.percentile(phi, 100 - alpha)
        vMin = eigvecs[:, 1:3].dot(np.array([(np.cos(minPhi), np.sin(minPhi))]).T)
        vMax = eigvecs[:, 1:3].dot(np.array([(np.cos(maxPhi), np.sin(maxPhi))]).T)
        if vMin[0] > vMax[0]:
            HE = np.array((vMin[:, 0], vMax[:, 0])).T
        else:
            HE = np.array((vMax[:, 0], vMin[:, 0])).T
        Y = np.reshape(OD, (-1, 3)).T
        C = np.linalg.lstsq(HE, Y, rcond=None)[0]
        maxC = np.array([np.percentile(C[0, :], 99), np.percentile(C[1, :], 99)])
        tmp = np.divide(maxC, self.maxCRef)
        C2 = np.divide(C, tmp[:, np.newaxis])
        Inorm = np.multiply(Io, np.exp(-self.HERef.dot(C2)))
        Inorm[Inorm > 255] = 254
        Inorm = np.reshape(Inorm.T, (h, w, 3)).astype(np.uint8)
        return Inorm
