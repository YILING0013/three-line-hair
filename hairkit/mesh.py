# -*- coding: utf-8 -*-
"""三条线转面片。每束是一根三面的管子：正面（A-B）、窄的侧面、贴里的背面，各自带一点弧。"""
import numpy as np

from .draw import sample, unit

FRONT, SIDE, BACK = 6, 2, 4  # 三个面横着分几格


def tube(knots, near, role, step):
    """把一束转成网格。

    Args:
        knots: {'A','B','T'} 三条贝塞尔。
        near: 厚的一侧。
        role: 里层弧度小一些，免得顶破外层。
        step: 沿长度方向的格长，毫米。
    Returns:
        (顶点, 三角形, uv, 走向, 沿长度 0-1, 属于哪个面)
    """
    n = len(knots['A'])
    dense = np.linspace(0, n - 1, 16 * n)
    line = sum(sample(knots[r], dense) for r in 'AB') / 2
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    rows = max(8, int(round(s[-1] / step)))
    # 根和梢多分几格，尖端才圆顺。
    g = np.linspace(0, 1, rows + 1)
    g = np.unique(np.r_[g, .012, .03, .985])
    u = np.interp(g * s[-1], s, dense)
    e = {r: sample(knots[r], u) for r in 'ABT'}
    flow = unit(np.gradient(sum(e.values()) / 3, axis=0))
    mid = sum(e.values()) / 3
    a, b, t = e['A'], e['B'], e['T']
    width = np.linalg.norm(a - b, axis=1)
    core = width > width.max() * .45
    depth = np.linalg.norm(np.cross((b - a)[core], (t - a)[core]), axis=1) / width[core]
    ratio = float(np.median(depth / width[core]))
    inner = role == '里层'
    arch = .092 if inner else float(np.clip(.226 - .25 * ratio, .16, .22))
    walls = [('A', 'B', FRONT, arch)]
    other = 'B' if near == 'A' else 'A'
    walls += [('B', 'T', SIDE if near == 'B' else BACK, None), ('T', 'A', SIDE if near == 'A' else BACK, None)]
    P, F, UV, T, V, W = [], [], [], [], [], []
    base = 0
    for w, (p, q, k, bulge) in enumerate(walls):
        if bulge is None:
            bulge = (.095 if inner else .138) if k == SIDE else -.03
        x = np.linspace(0, 1, k + 1)
        chord = e[q] - e[p]
        nrm = np.cross(chord, flow)
        away = (e[p] + e[q]) / 2 - mid
        nrm *= np.sign((nrm * away).sum(1, keepdims=True) + 1e-12)
        pt = e[p][:, None] + chord[:, None] * x[None, :, None] + nrm[:, None] * (bulge * 4 * x * (1 - x))[None, :, None]
        r, c = len(u), k + 1
        i = (np.arange(r - 1)[:, None] * c + np.arange(k)[None]).ravel() + base
        quad = np.stack([i, i + 1, i + c + 1, i + c], 1)
        tri = np.vstack([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
        pt = pt.reshape(-1, 3)
        P.append(pt)
        # 统一让面朝外。
        k0 = tri - base
        fn = np.cross(pt[k0[:, 1]] - pt[k0[:, 0]], pt[k0[:, 2]] - pt[k0[:, 0]])
        out = pt[k0].mean(1) - np.repeat(mid, c, 0)[k0[:, 0]]
        F.append(tri if (fn * out).sum() > 0 else tri[:, ::-1])
        UV.append(np.stack([np.tile(x, r), np.repeat(g, c)], 1))
        T.append(np.repeat(flow, c, 0))
        V.append(np.repeat(g, c))
        W.append(np.full(len(pt), w))
        base += len(pt)
    return tuple(np.concatenate(z) for z in (P, F, UV, T, V, W))


class Mesh:
    """整头面片。P 顶点（头内毫米）、F 三角形、N 法线、UV、T 走向、V 沿长度 0-1、K 属于第几束、L 属于第几层。"""

    def __init__(self, hair, step=3., built=None):
        """
        Args:
            hair: Hair。
            step: 沿长度方向的格长，毫米。
            built: 插件已经转好的每一束，见 plugin.convert；不给就用自带的转法。
        """
        out, base = [], 0
        self.names, self.roles, self.layer_names = [], [], [f'{l.role} · {l.name}' for l in hair.layers]
        # 编号「第几层.第几束」，和 HairMesh 工程里的束名一致。
        self.codes = [f'{i:02}.{j:02}' for i, l in enumerate(hair.layers, 1) for j in range(1, len(l.locks) + 1)]
        self.colors, self.faces = [l.color for l in hair.layers], 0
        for n, (i, l, k) in enumerate(hair.pieces()):
            P, F, UV, T, V, W, q = built[n] if built else (*tube(k.knots(), k.thick, l.role, step), None)
            self.faces += q or len(F) // 2
            out.append((P, F + base, UV, T, V, W, np.full(len(P), n), np.full(len(P), i)))
            base += len(P)
            self.names.append(f'{i + 1:02}. {l.name} / {k.name}')
            self.roles.append(l.role)
        if not out:
            raise ValueError('还没有画任何一束')
        self.P, self.F, self.UV, self.T, self.V, self.W, self.K, self.L = (np.concatenate(z) for z in zip(*out))
        self.N = self._normals()

    def _normals(self):
        """面内平滑，三个面交界的棱上取平均，看起来是圆的一束而不是三棱柱。"""
        fn = np.cross(self.P[self.F[:, 1]] - self.P[self.F[:, 0]], self.P[self.F[:, 2]] - self.P[self.F[:, 0]])
        _, same = np.unique(np.round(np.c_[self.P, self.K], 4), axis=0, return_inverse=True)
        same = same.ravel()
        weld = np.zeros((same.max() + 1, 3))
        own = np.zeros_like(self.P)
        for j in range(3):
            np.add.at(own, self.F[:, j], fn)
        # 棱两边各算一票，不按面积算，方向才稳。
        own = unit(own)
        np.add.at(weld, same, own)
        return unit(own * .45 + unit(weld[same]) * .55)
