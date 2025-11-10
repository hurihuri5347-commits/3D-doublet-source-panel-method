import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def get_geom(airfoil, span, n_spanwise, n_chordwise, sweep, r_chord, t_chord):
    n_spanwise = int(n_spanwise)
    n_chordwise = int(n_chordwise)
    assert airfoil.shape[0] == n_chordwise, "n_chordwise != airfoil rows"

    y_half = np.linspace(0.0, span/2.0, n_spanwise)          # [0, b/2]
    geom_right = np.zeros((n_spanwise, n_chordwise, 3))
    tan_sw = np.tan(sweep)                                    # sweep in rad

    for i, y in enumerate(y_half):
        # 루트(0)→팁(b/2) 선형 보간
        chord = r_chord + (t_chord - r_chord) * (2.0*y/span)
        x_le = y * tan_sw                                     # LE 스윕
        geom_right[i, :, 0] = x_le + airfoil[:, 0] * chord
        geom_right[i, :, 1] = y
        geom_right[i, :, 2] = airfoil[:, 1] * chord

    # y=0 스트립 제외하고 좌측 미러 생성
    left_mirror = geom_right[1:][::-1].copy()
    left_mirror[:, :, 1] *= -1.0

    # 좌측(음의 y) + 우측(양의 y)
    geom_full = np.concatenate([left_mirror, geom_right], axis=0)

    # TE 좌표
    TE = geom_full[:, -1, :]
    # collocation point (Ns-1, Nc-1, 3)
    left_down = geom_full[:-1,:-1,:]
    left_up = geom_full[:-1,1:,:]
    right_down = geom_full[1:,:-1,:]
    right_up = geom_full[1:,1:,:]
    collocation_point = 0.25 * (left_down + left_up + right_down + right_up)

    # 법선벡터
    n1 = left_up - left_down
    n2 = right_down - left_down
    normals = np.cross(n2,n1)

    # Wake grid
    wake_start = TE
    wake_end = TE + np.array([1.0, 0.0, 0.0]) * 5.0 * r_chord
    wake_grid = np.linspace(wake_start, wake_end, 5)  # (5, 3)
    
    return geom_full,TE,collocation_point, normals, wake_grid
