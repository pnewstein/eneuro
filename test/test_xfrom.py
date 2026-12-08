from pytest import fixture, mark
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from eneuro_atlas._xform import CMTKtransform

points1 = np.array(
    [[49, 38, 34], [22, 38, 33], [22, 31, 14], [33, 46, 11], [45, 19, 43]]
)

exp1 = np.array(
    [
        [[25, 88, 30], [31, 89, 30], [29, 92, 32], [26, 96, 35], [26, 82, 25]],
        [[8, 126, 26], [15, 126, 26], [17, 129, 33], [15, 134, 36], [8, 119, 20]],
        [[18, 89, 37], [24, 89, 37], [24, 90, 36], [22, 94, 38], [19, 83, 35]],
        [
            [-729, -1249, -816],
            [-559, -1159, -753],
            [-302, -758, -397],
            [-143, -367, -130],
            [-1078, -1918, -1293],
        ],
        [
            [26, -469, -133],
            [133, -467, -123],
            [102, -440, -72],
            [30, -347, -43],
            [89, -604, -190],
        ],
        [
            [-102, 107, 415],
            [18, 72, 377],
            [14, -147, 120],
            [-32, -197, -40],
            [-88, 242, 711],
        ],
    ]
)

points2 = np.array([[36, 13, 10], [18, 34, 8], [10, 47, 6], [11, 14, 10], [7, 23, 23]])
exp2 = np.array(
    [
        [[24, 89, 31], [29, 95, 34], [31, 98, 36], [30, 90, 31], [33, 89, 30]],
        [[15, 125, 33], [19, 131, 36], [21, 135, 38], [21, 125, 32], [20, 124, 28]],
        [[21, 87, 34], [25, 92, 37], [27, 95, 38], [26, 87, 34], [27, 87, 35]],
        [
            [-512, -1067, -574],
            [-139, -508, -205],
            [87, -147, 37],
            [-359, -988, -524],
            [-465, -1161, -703],
        ],
        [
            [62, -525, -90],
            [101, -404, -48],
            [110, -326, -20],
            [162, -521, -82],
            [193, -516, -110],
        ],
        [
            [-54, -156, 209],
            [32, -228, -5],
            [71, -279, -148],
            [59, -178, 181],
            [81, -38, 320],
        ],
    ]
)


xform1 = """! TYPEDSTREAM 2.4

affine_xform {
	xlate 28.37399115 172.8451638 9.062892345 
	rotate 149.4392466 0.0288980517 174.033912 
	scale 0.2241102534 0.2432757499 0.03597489663 
	shear -0.06088811351 -0.09119375865 -0.3177403932 
	center -0.8461538462 -108.2307692 7.461538462 
}"""

xform2 = """! TYPEDSTREAM 2.4

affine_xform {
	xlate 25.2973856 203.0041756 10.00240004 
	rotate 155.6163694 -6.637878048 -175.2335741 
	scale 0.2424976405 0.2803879896 0.2808275215 
	shear 0.06114696721 0.06162120024 -0.4239145281 
	center 1.5 -109.2857143 7.857142857 
}"""

xform3 = """! TYPEDSTREAM 2.4

affine_xform {
	xlate 25.04000231 167.9678369 12.48638576 
	rotate 25.58000961 4.411146317 3.512148766 
	scale -0.2227101168 0.2571041341 0.05467866632 
	shear -0.006329651948 0.001903995487 -0.1629078598 
	center 1.5 -109.2857143 7.857142857 
}"""


@fixture
def temp_dir():
    with TemporaryDirectory() as tmpdir:
        path = Path(tmpdir)
        (path / "xform1").write_text(xform1)
        (path / "xform2").write_text(xform2)
        (path / "xform3").write_text(xform3)
        yield path


@mark.parametrize("points,expected", [(points1, exp1), (points2, exp2)])
def test_xform(temp_dir, points, expected):
    calc = (
        np.stack(
            (
                CMTKtransform(temp_dir / "xform1").xform(points),
                CMTKtransform(temp_dir / "xform2").xform(points),
                CMTKtransform(temp_dir / "xform3").xform(points),
                (-CMTKtransform(temp_dir / "xform1")).xform(points),
                (-CMTKtransform(temp_dir / "xform2")).xform(points),
                (-CMTKtransform(temp_dir / "xform3")).xform(points),
            )
        )
        .round()
        .astype(int)
    )
    assert np.array_equal(calc, expected)
