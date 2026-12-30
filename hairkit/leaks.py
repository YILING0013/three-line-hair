# -*- coding: utf-8 -*-
"""查漏：从头皮往外射线，看哪里没被头发挡住。想看的时候用，不是考试。"""
import numpy as np

from .draw import unit
from .head import ZONES
from .raster import hit_along


def sphere(n):
    """球面上均匀的 n 个方向。"""
    i = np.arange(n) + .5
    y = 1 - 2 * i / n
    a = i * np.pi * (3 - 5 ** .5)
    r = np.sqrt(1 - y * y)
    return np.stack([np.cos(a) * r, y, np.sin(a) * r], 1)


def leaks(head, mesh, gap=2.6, rays=110):
    """找没被头发挡住的头皮。

    Args:
        head, mesh: 头和面片。
        gap: 头皮取点间距，毫米。
        rays: 整个球面取多少个方向，每个点用到朝外的约四成。
    Returns:
        (漏的点, 小堆列表, 总点数)。每堆含位置 (绕头, 仰角)、区名、点数、从哪个方向看得见，
        front 是离正对面 60° 以内就能看见的射线数，为零的只有贴着头皮斜看才露。
    """
    P, N, zone = head.scalp(gap)
    skin = np.vstack([p['P'][p['F']].reshape(-1, 3) for p in head.parts if p['tex'] is None] or [head.P[head.F].reshape(-1, 3)])
    skinf = np.arange(len(skin)).reshape(-1, 3)
    out, front, way = np.zeros(len(P), int), np.zeros(len(P), int), np.zeros((len(P), 3))
    F = mesh.F
    fn = np.cross(mesh.P[F[:, 1]] - mesh.P[F[:, 0]], mesh.P[F[:, 2]] - mesh.P[F[:, 0]])
    for d in sphere(rays):
        c = N @ d
        i = np.flatnonzero(c > .10)          # 离法线 84° 以内
        if not len(i):
            continue
        # 发束是封闭的管子，射线从里往外必定穿过朝向 d 的那一面，只算这一半。
        i = i[np.isinf(hit_along(P[i], d, mesh.P, F[fn @ d > 0]))]
        if len(i):
            i = i[np.isinf(hit_along(P[i], d, skin, skinf, start=.05))]
        out[i] += 1
        front[i] += c[i] > .5
        way[i] += d
    hit = np.flatnonzero(out)
    piles, rest = [], hit[np.argsort(-out[hit])]
    while len(rest):
        near = np.linalg.norm(P[rest] - P[rest[0]], axis=1) < 14
        g, rest = rest[near], rest[~near]
        p, v = P[g].mean(0), unit(way[g].sum(0))
        deg = lambda q: (round(float(np.degrees(np.arctan2(q[0], q[2])))), round(float(np.degrees(np.arcsin(np.clip(q[1] / np.linalg.norm(q), -1, 1))))))
        piles.append(dict(at=deg(p), zone=ZONES[np.bincount(zone[g]).argmax()], points=len(g), front=int(front[g].sum()), seen_from=deg(v)))
    piles.sort(key=lambda q: (-q['front'], -q['points']))
    return P[hit], piles, len(P)
