import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 등록용

def _std_wake(wake_grid):
    """wake_grid -> (Nw, Ns, 3)로 통일"""
    W = np.asarray(wake_grid, float)
    if W.ndim != 3 or W.shape[-1] != 3:
        raise ValueError("wake_grid는 (..., ..., 3) 모양이어야 함")
    return W if W.shape[0] < W.shape[1] else np.transpose(W, (1, 0, 2))

def vis(geom, collocation_point=None, wake_grid=None):
    """
    geom: (Ns, Nc, 3)
    collocation_point: (Ns-1, Nc-1, 3) | (Nc-1, Ns-1, 3) | (Ns, Nc, 3) | (Nc, Ns, 3)
    wake_grid: (Nw, Ns, 3) | (Ns, Nw, 3)  # wake를 x·y 둘 다 연결해서 그림
    """
    ns, nc = geom.shape[:2]
    X, Y, Z = geom[:, :, 0].astype(float), geom[:, :, 1].astype(float), geom[:, :, 2].astype(float)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # --- wing wire ---
    ax.plot_wireframe(X, Y, Z, color='k', linewidth=0.6)

    # --- collocation scatter ---
    C = None
    if collocation_point is not None:
        C = np.asarray(collocation_point, float)
        if C.shape[-1] != 3:
            raise ValueError("collocation_point 마지막 차원은 3이어야 함")
        if C.shape[:2] in [(ns, nc), (ns-1, nc-1)]:
            pass
        elif C.shape[:2] in [(nc, ns), (nc-1, ns-1)]:
            C = np.transpose(C, (1, 0, 2))
        else:
            raise ValueError("collocation_point (row,col) 크기 불일치")
        ax.scatter(C[:, :, 0], C[:, :, 1], C[:, :, 2],
                   s=18, marker='x', c='tab:orange', label='collocation')

    # --- wake: streamwise + spanwise lines ---
    W = None
    if wake_grid is not None:
        W = _std_wake(wake_grid)          # (Nw, Ns, 3)
        Nw, Ns = W.shape[0], W.shape[1]
        # streamwise (x방향)
        for s in range(Ns):
            ax.plot(W[:, s, 0], W[:, s, 1], W[:, s, 2],
                    linewidth=0.9, color='tab:blue')
        # spanwise (y방향 cross)
        for k in range(Nw):
            ax.plot(W[k, :, 0], W[k, :, 1], W[k, :, 2],
                    linewidth=0.6, color='tab:blue', alpha=0.6)

    # --- axis limits (모든 요소 포함) ---
    xs, ys, zs = [X], [Y], [Z]
    if C is not None:
        xs.append(C[:, :, 0]); ys.append(C[:, :, 1]); zs.append(C[:, :, 2])
    if W is not None:
        xs.append(W[:, :, 0]); ys.append(W[:, :, 1]); zs.append(W[:, :, 2])

    def _rng(a): return (np.nanmin(a), np.nanmax(a))
    xmin, xmax = min(_rng(a)[0] for a in xs), max(_rng(a)[1] for a in xs)
    ymin, ymax = min(_rng(a)[0] for a in ys), max(_rng(a)[1] for a in ys)
    zmin, zmax = min(_rng(a)[0] for a in zs), max(_rng(a)[1] for a in zs)
    L = max(xmax-xmin, ymax-ymin, zmax-zmin, 1e-12)
    cx, cy, cz = (xmax+xmin)/2, (ymax+ymin)/2, (zmax+zmin)/2

    ax.set_xlim(cx - L/2, cx + L/2)
    ax.set_ylim(cy - L/2, cy + L/2)
    ax.set_zlim(cz - L/2, cz + L/2)
    try:
        ax.set_box_aspect([1, 1, 0.3])
    except Exception:
        pass

    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title('Geometry + Collocation + Wake')
    if C is not None:
        ax.legend(loc='best')
    plt.show()
