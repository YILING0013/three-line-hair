# -*- coding: utf-8 -*-
"""纯 numpy 的三角形光栅化和平行射线遮挡判断。没有显卡、没有 Blender 也能出图和查漏。"""
import numpy as np

CHUNK = 1_500_000  # 一次最多展开多少个候选像素，控制内存
BATCH = 40_000  # 一批画多少个三角形


def raster(xy, depth, faces, w, h, far=False, both=True):
    """把三角形画进深度缓冲。

    Args:
        xy: 顶点像素坐标 (n, 2)，y 向下。
        depth: 顶点深度，小的在前。
        faces: 三角形顶点编号 (m, 3)。
        w, h: 画面宽高。
        far: 为真时保留最远的一层。
        both: 为假时只画屏幕上逆时针的面（封闭发束可省一半计算）。
    Returns:
        (每个像素的三角形编号，空处为 -1；深度图，空处为 inf)。
    """
    zbuf = np.full(w * h, np.inf, np.float32)
    tid = np.full(w * h, -1, np.int64)
    p = xy[faces]
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    y0 = np.maximum(np.ceil(p[:, :, 1].min(1) - .5), 0).astype(np.int64)
    y1 = np.minimum(np.floor(p[:, :, 1].max(1) - .5), h - 1).astype(np.int64)
    keep = (y1 >= y0) & (p[:, :, 0].max(1) > 0) & (p[:, :, 0].min(1) < w) & ((np.abs(area) > 1e-9) if both else (area < -1e-9))
    del a, b, c
    keep = np.flatnonzero(keep)
    for i in range(0, len(keep), BATCH):
        _paint(keep[i:i + BATCH], p, area, y0, y1, depth, faces, w, far, zbuf, tid)
    if far:
        zbuf = np.where(np.isinf(zbuf), zbuf, -zbuf)
    return tid.reshape(h, w), zbuf.reshape(h, w)


def _paint(sel, p, area, y0, y1, depth, faces, w, far, zbuf, tid):
    """画一批三角形，直接改 zbuf 和 tid。"""
    z = depth[faces[sel]] * (-1 if far else 1)
    q, inv = p[sel], 1 / area[sel]
    # 每个三角形的深度平面 z = z0 + gx * x + gy * y。
    d1, d2 = z[:, 1] - z[:, 0], z[:, 2] - z[:, 0]
    gx = (d1 * (q[:, 2, 1] - q[:, 0, 1]) - d2 * (q[:, 1, 1] - q[:, 0, 1])) * inv
    gy = (d2 * (q[:, 1, 0] - q[:, 0, 0]) - d1 * (q[:, 2, 0] - q[:, 0, 0])) * inv
    z0 = z[:, 0] - gx * q[:, 0, 0] - gy * q[:, 0, 1]
    # 先拆成一行一段，再把每段展开成像素。只碰真正盖住的像素。
    n = y1[sel] - y0[sel] + 1
    k = np.repeat(np.arange(len(sel)), n)
    row = y0[sel][k] + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    y = row + .5
    left, right = np.full(len(k), np.inf), np.full(len(k), -np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        ya, yb = q[k, i, 1], q[k, j, 1]
        with np.errstate(divide='ignore', invalid='ignore'):
            s = (y - ya) / (yb - ya)
            x = q[k, i, 0] + s * (q[k, j, 0] - q[k, i, 0])
        ok = (s >= 0) & (s <= 1)
        left = np.where(ok, np.minimum(left, x), left)
        right = np.where(ok, np.maximum(right, x), right)
    ok = right >= left
    x0 = np.maximum(np.ceil(left[ok] - .5), 0).astype(np.int64)
    x1 = np.minimum(np.floor(right[ok] - .5), w - 1).astype(np.int64)
    k, row = k[ok], row[ok]
    ok = x1 >= x0
    k, row, x0, m = k[ok], row[ok], x0[ok], (x1 - x0 + 1)[ok]
    zr = z0[k] + gy[k] * (row + .5) + gx[k] * (x0 + .5)
    ends = np.cumsum(m)
    i0 = 0
    while i0 < len(k):
        base = ends[i0 - 1] if i0 else 0
        i1 = max(i0 + 1, int(np.searchsorted(ends, base + CHUNK, 'right')))
        mm = m[i0:i1]
        r = np.repeat(np.arange(i0, i1), mm)
        off = np.arange(len(r)) - np.repeat(np.cumsum(mm) - mm, mm)
        zz = (zr[r] + gx[k[r]] * off).astype(np.float32)
        flat = row[r] * w + x0[r] + off
        live = zz < zbuf[flat]
        zz, flat, r = zz[live], flat[live], r[live]
        np.minimum.at(zbuf, flat, zz)
        win = zz == zbuf[flat]
        tid[flat[win]] = sel[k[r[win]]]
        i0 = i1


def bary(xy, faces, tid):
    """求每个有面像素的重心坐标。

    Args:
        xy, faces: 与 raster 相同。
        tid: raster 返回的三角形编号图。
    Returns:
        (像素行, 像素列, 三角形编号, 重心坐标 (k, 3))。
    """
    r, c = np.nonzero(tid >= 0)
    t = tid[r, c]
    A, B, C = (xy[faces[t, i]] for i in range(3))
    x, y = c + .5, r + .5
    area = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
    w2 = ((B[:, 0] - A[:, 0]) * (y - A[:, 1]) - (B[:, 1] - A[:, 1]) * (x - A[:, 0])) / area
    w1 = ((x - A[:, 0]) * (C[:, 1] - A[:, 1]) - (y - A[:, 1]) * (C[:, 0] - A[:, 0])) / area
    return r, c, t, np.stack([1 - w1 - w2, w1, w2], 1)


def basis(d):
    """给定朝外的方向，返回屏幕右、屏幕上两个单位向量。"""
    d = np.asarray(d, float) / np.linalg.norm(d)
    up = np.array([0, 1., 0]) if abs(d[1]) < .999 else np.array([0, 0, -1.])
    u = np.cross(up, d)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def hit_along(points, d, P, F, cell=2., start=.02):
    """从一组点朝同一个方向发平行射线，精确判断有没有碰到三角面。

    Args:
        points: 射线起点 (n, 3)，毫米。
        d: 单位方向。
        P, F: 网格顶点和三角形。
        cell: 分格大小，毫米，只影响速度。
        start: 起点往前让开多少毫米，避免碰到自己所在的面。
    Returns:
        每条射线碰到的最近距离，没碰到为 inf。
    """
    best = np.full(len(points), np.inf)
    u, v = basis(d)
    q = np.stack([points @ u, points @ v], 1)
    qd = points @ d
    lo = q.min(0) - cell
    nx, ny = (np.ceil((q.max(0) - lo) / cell).astype(int) + 1)
    pc = np.floor((q - lo) / cell).astype(np.int64)
    key = pc[:, 1] * nx + pc[:, 0]
    order = np.argsort(key, kind='stable')
    first = np.searchsorted(key[order], np.arange(nx * ny + 1))
    s = np.stack([P @ u, P @ v], 1)
    sd = P @ d
    t = s[F]
    far = sd[F].max(1) > qd.min() + start
    c0 = np.floor((t.min(1) - lo) / cell).astype(np.int64)
    c1 = np.floor((t.max(1) - lo) / cell).astype(np.int64)
    c0 = np.maximum(c0, 0)
    c1 = np.minimum(c1, [nx - 1, ny - 1])
    sel = np.flatnonzero(far & (c1 >= c0).all(1))
    if not len(sel):
        return best
    bw, bh = (c1[sel] - c0[sel] + 1).T
    n = bw * bh
    k = np.repeat(np.arange(len(sel)), n)
    off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    cc = (c0[sel, 1][k] + off // bw[k]) * nx + c0[sel, 0][k] + off % bw[k]
    a, m = first[cc], first[cc + 1] - first[cc]
    live = m > 0
    k, a, m = k[live], a[live], m[live]
    ends = np.cumsum(m)
    i0 = 0
    while i0 < len(k):
        base = ends[i0 - 1] if i0 else 0
        i1 = max(i0 + 1, int(np.searchsorted(ends, base + CHUNK, 'right')))
        mm = m[i0:i1]
        kk = np.repeat(k[i0:i1], mm)
        pi = order[np.repeat(a[i0:i1], mm) + np.arange(mm.sum()) - np.repeat(np.cumsum(mm) - mm, mm)]
        tri = sel[kk]
        A, B, C = t[tri, 0], t[tri, 1], t[tri, 2]
        x, y = q[pi].T
        area = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
        with np.errstate(divide='ignore', invalid='ignore'):
            w2 = ((B[:, 0] - A[:, 0]) * (y - A[:, 1]) - (B[:, 1] - A[:, 1]) * (x - A[:, 0])) / area
            w1 = ((x - A[:, 0]) * (C[:, 1] - A[:, 1]) - (y - A[:, 1]) * (C[:, 0] - A[:, 0])) / area
            w0 = 1 - w1 - w2
            ok = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        f = F[tri[ok]]
        dist = w0[ok] * sd[f[:, 0]] + w1[ok] * sd[f[:, 1]] + w2[ok] * sd[f[:, 2]] - qd[pi[ok]]
        good = dist > start
        np.minimum.at(best, pi[ok][good], dist[good])
        i0 = i1
    return best
