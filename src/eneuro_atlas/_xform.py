import re
from pathlib import Path

import numpy as np


def matrix_from_path(path: Path) -> np.ndarray:
    p = {
        k: np.array(v.split(), float)
        for k, v in re.findall(
            r"^\s*(xlate|rotate|scale|shear|center)\s+([^\n]+)", path.read_text(), re.M
        )
    }
    a, t, f = np.radians(p["rotate"])
    c0, s0, c1, s1, c2, s2 = (
        np.cos(a),
        np.sin(a),
        np.cos(t),
        np.sin(t),
        np.cos(f),
        np.sin(f),
    )
    R = np.array(
        [
            [c1 * c2, -c1 * s2, -s1],
            [s0 * s1 * c2 + c0 * s2, -s0 * s1 * s2 + c0 * c2, s0 * c1],
            [c0 * s1 * c2 - s0 * s2, -c0 * s1 * s2 - s0 * c2, c0 * c1],
        ]
    )
    SS = np.diag(p["scale"])
    SS[1, 0], SS[2, 0], SS[2, 1] = p["shear"]
    M = np.eye(4)
    M[:3, :3] = SS @ R
    c = p["center"]
    M[3, :3] = p["xlate"] - c @ M[:3, :3] + c
    return M


class CMTKtransform:
    """CMTK affine_xform (TYPEDSTREAM) reader; row-vector convention x' = [x 1] @ M."""

    def __init__(
        self, path: Path | str | None = None, matrix: np.ndarray | None = None
    ):
        if matrix is None:
            assert path is not None
            self.matrix = matrix_from_path(Path(path))
        else:
            self.matrix = matrix

    def __neg__(self):
        return CMTKtransform(matrix=np.linalg.inv(self.matrix))

    def xform(self, points):
        pts = np.asarray(points, float)
        return np.c_[pts, np.ones(len(pts))] @ self.matrix[:, :3]
