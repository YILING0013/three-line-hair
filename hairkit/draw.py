# -*- coding: utf-8 -*-
"""画线：一束头发 = 三条贝塞尔曲线 A、B、T。A 和 B 是两条轮廓，T 在里侧管厚度，三条在发梢收到一点。"""
import json
from pathlib import Path

import numpy as np

COLORS = ['#beabff', '#7ed9c9', '#ffc188', '#9bcaff', '#f99eb8', '#e6dc94', '#9ce2bc', '#d4baf1']
ROLES = ('里层', '中层', '外层', '碎发')

# 沿一束从根(0)到梢(1)的默认宽度和厚度曲线。发根几乎为零，走到 10% 才三分之一宽，中段最宽，发梢收尖。
S = np.array([0, .04, .10, .20, .33, .48, .63, .77, .89, 1.])
WIDTH = np.array([.035, .12, .34, .68, .93, 1., .97, .82, .50, 0.])
THICK = np.array([.05, .14, .34, .66, .95, 1., .92, .70, .38, 0.])
ROOT = np.interp(S, [0, .04, .10, .18, .26, 1], [.035, .13, .36, .72, 1, 1])   # 手给宽度时仍强制收根
TIP = np.interp(S, [0, .74, .84, .92, 1], [1, 1, .86, .52, 0])

LONG = 240.  # 超过这个长度（毫米）的束，收根不再跟着变长


def grid(n):
    """n 个站点落在全长的什么位置。一般十个，两头密中间疏；弯多的长束加点，除了发根都均匀排。"""
    return S if n <= 10 else np.r_[0, .04, np.linspace(.1, 1, n - 2)]


def unit(v):
    """取单位长度。"""
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def tangents(p, t):
    """三点差分求切向。相邻段方向连续，数字给得不匀也不会甩出去。"""
    return np.gradient(p, t, axis=0, edge_order=2 if len(p) > 2 else 1)


def bezier(p, m, t):
    """锚点加切向，写成「锚点、入柄、出柄」九个数一行。"""
    h = np.diff(t) / 3
    return np.hstack([p, p - m * np.r_[h[:1], h][:, None], p + m * np.r_[h, h[-1:]][:, None]])


def sample(knots, u):
    """在一条曲线上取点。

    Args:
        knots: (n, 9) 的贝塞尔锚点。
        u: 0 到 n-1 的参数，整数处就是锚点。
    Returns:
        点 (len(u), 3)。
    """
    k = np.asarray(knots, float)
    i = np.minimum(u.astype(int), len(k) - 2)
    f = (u - i)[:, None]
    a, b = k[i], k[i + 1]
    return (1 - f) ** 3 * a[:, :3] + 3 * (1 - f) ** 2 * f * a[:, 6:9] + 3 * (1 - f) * f ** 2 * b[:, 3:6] + f ** 3 * b[:, :3]


def even(knots, n=10):
    """把一条曲线按长度重取成 n 个锚点。画布里手画的三条边点数往往不同，这样就能对上。"""
    st = grid(n)
    u = np.linspace(0, len(knots) - 1, 40 * len(knots))
    p = sample(knots, u)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    p = sample(knots, np.interp(st, s / s[-1], u))
    return bezier(p, tangents(p, st), st)


class Lock:
    """一束头发。s 是各站点在全长的位置，mid 中线，side 宽度方向，up 朝外方向，w、d 宽和厚。"""

    def __init__(self, name, mid, side, up, w, d, thick, visible=True, s=S):
        self.s = s
        self.name, self.mid, self.side, self.up, self.w, self.d, self.thick, self.visible = name, mid, side, up, w, d, thick, visible
        self.edges = None

    def at(self, s):
        """取全长 s 处（0 根，1 梢）的中线点、宽度方向、朝外方向、宽、厚。"""
        q = self.s
        f = lambda a: np.stack([np.interp(s, q, a[:, k]) for k in range(3)], -1)
        k = bezier(self.mid, tangents(self.mid, q), q)
        return sample(k, np.interp(np.atleast_1d(s), q, np.arange(len(q)))), unit(f(self.side)), unit(f(self.up)), np.interp(s, q, self.w), np.interp(s, q, self.d)

    def length(self):
        """中线长度，毫米。"""
        return float(np.linalg.norm(np.diff(self.at(np.linspace(0, 1, 8 * len(self.s)))[0], axis=0), axis=1).sum())

    def knots(self):
        """三条边的贝塞尔锚点，头内坐标毫米。"""
        if self.edges is not None:
            return self.edges
        half = self.side * self.w[:, None] / 2
        k = .33 if self.thick == 'B' else -.33
        pts = dict(A=self.mid - half, B=self.mid + half, T=self.mid + half * 2 * k - self.up * self.d[:, None])
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.mid, axis=0), axis=1))]
        return {r: bezier(p, tangents(p, t), t) for r, p in pts.items()}


def twist(lock):
    """截面拧得最急的地方。三条线各自都顺，合起来的截面也可能在一小段里翻个面，光看线看不出来。

    Returns:
        (十分之一长度里最多拧了几度, 在全长的什么位置)。
    """
    e = lock.knots()
    u = np.linspace(0, len(e['A']) - 1, 400)
    a, b, t = (sample(e[r], u) for r in 'ABT')
    m = (a + b + t) / 3
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m, axis=0), axis=1))]
    g = np.linspace(.02, .92, 91)
    pick = lambda v: np.stack([np.interp(g * s[-1], s, v[:, j]) for j in range(3)], 1)
    flow, w = unit(np.gradient(pick(m), axis=0)), pick(b - a)
    w = unit(w - flow * (w * flow).sum(1, keepdims=True))
    # 去掉发束自己拐弯带来的转动，只留绕走向的那部分。
    axis = np.cross(flow[:-1], flow[1:])
    c = (flow[:-1] * flow[1:]).sum(1, keepdims=True)
    moved = w[:-1] * c + np.cross(axis, w[:-1]) + axis * (axis * w[:-1]).sum(1, keepdims=True) / (1 + c)
    turn = np.r_[0, np.cumsum(np.arctan2((np.cross(moved, w[1:]) * flow[1:]).sum(1), (moved * w[1:]).sum(1)))]
    d = np.degrees(np.abs(turn[10:] - turn[:-10]))
    i = int(d.argmax())
    return float(d[i]), float(g[i + 5])


def dig(head, lock):
    """扎进头里最深的地方。厚度往里长，离头皮的高度不够时会戳穿头皮，严重的会从眼缝、耳朵露出来。

    Returns:
        (最深几毫米, 在全长的什么位置)。发根那一段本来就要埋，不算。
    """
    e = lock.knots()
    u = np.linspace(0, len(e['A']) - 1, 80)
    p = np.stack([sample(e[r], u) for r in 'ABT'])
    p = np.concatenate([p, (p[1:2] + p[2:3]) / 2, (p[:1] + p[2:3]) / 2])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:3].mean(0), axis=0), axis=1))]
    s /= s[-1]
    d = (head.radius(p) - np.linalg.norm(p, axis=2)).max(0) * (s > .15)
    i = int(d.argmax())
    return float(d[i]), float(s[i])


class Layer:
    """一个图层。role 决定它在拆层图里算哪一组，也决定转面片时的弧度。"""

    def __init__(self, hair, name, role, color):
        self.hair, self.name, self.role, self.color, self.locks = hair, name, role, color, []

    def lock(self, name, path, width, thick, roll=0., side='B', out=None, sink=1.2, ramp=True, belly=0., wave=None, visible=True):
        """画一束。

        Args:
            name: 这束叫什么。
            path: 从根到梢的几个点（头内坐标毫米），一般 4 到 9 个，弯多的长束可以更多，至少 3 个。
            width: 最宽处的毫米数；或跟 path 等长的一列数，逐点给宽。
            thick: 最厚处的毫米数；或逐点给厚。一般是宽的三分之一上下。
            roll: 绕走向翻转的度数，一个数或逐点给。正数让 B 边往里收。
            side: 厚的一侧靠 'A' 还是靠 'B'。相邻的束错开用，明暗才不会一样。
            out: 朝外的方向。默认在头上背离颅骨中心，垂下来以后水平朝外；马尾这类不围着头的发束给 (x, y, z) 向量，或给一个「点 → 方向」的函数，用 tail 画的直接传 s.out。
            sink: 发根往里压多少毫米，藏进下面一层。
            ramp: 为假时不自动收根，根会是一道平头，只在根完全被别的束盖住时用。贴着发际线的里层请逐点给宽，根部给最宽处的四分之一左右。
            belly: 最宽处往梢移 (正) 或往根移 (负)，-0.2 到 0.2。
            wave: 波浪卷，(摆幅毫米, 波长毫米) 或再加一个相位度数。点只管大走向，波浪由它加。
                起伏按高度算，波长和相位相同的束在同一高度一起摆，层和层不会互相戳穿。相位 0 时，从外面看，颅骨中心往下先往左摆；相位加大，波浪整条往上挪。
                同一绺里用同一个相位，相邻两绺错开 20 到 70 度，再多就对穿了。
        Returns:
            画好的 Lock，可以再传给 split、wisp、fill。
        """
        p = np.array([np.asarray(q, float) for q in path])
        if len(p) < 3:
            raise ValueError(f'{name}: 至少给三个点')
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if (np.diff(t) < 1e-6).any():
            raise ValueError(f'{name}: 有两个点重合')
        k = bezier(p, tangents(p, t), t)
        # 先按弧长重取站点，根部和梢部更密，后面的收根收梢都落在固定位置。
        u = np.linspace(0, len(p) - 1, 24 * len(p))
        fine = sample(k, u)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
        st = grid(min(80, max(10, len(p) + 2 if len(p) > 9 else 0, int(s[-1] / wave[1] * 10) + 3 if wave else 0)))
        # 收根按毫米算：长束不会因为长就细一大截。
        quick = max(1., s[-1] / LONG)
        s /= s[-1]
        mid = np.stack([np.interp(st, s, fine[:, j]) for j in range(3)], 1)
        here = np.interp(st, s, np.interp(u, np.arange(len(p)), t / t[-1]))
        along = lambda v: np.interp(here, t / t[-1], v)
        warp = np.clip(st - belly * np.sin(np.pi * st), 0, 1)

        def size(v, shape):
            if np.ndim(v) == 0:
                g = np.minimum(np.interp(np.minimum(warp * quick, .48), S, shape), np.interp(np.maximum(warp, .48), S, shape)) * v
                return g if ramp else np.where(st < .33, np.maximum(g, v * np.interp(st, [0, .33], [.75, .95])), g)
            g = along(np.asarray(v, float)) * np.interp(st, S, TIP)
            return g * np.interp(np.minimum(st * quick, .48), S, ROOT) if ramp else g
        w, d = size(width, WIDTH), size(thick, THICK)
        r = np.radians(np.full(len(st), float(roll)) if np.ndim(roll) == 0 else along(np.asarray(roll, float)))
        flow = unit(tangents(mid, st))
        # 头上背离颅骨中心，垂下来以后水平朝外，宽面才不会乱转。
        ref = np.c_[mid[:, 0], np.maximum(mid[:, 1], 0), mid[:, 2]] if out is None else (np.array([out(q) for q in mid]) if callable(out) else np.tile(np.asarray(out, float), (len(st), 1)))
        ref = unit(ref)
        up = np.zeros_like(mid)
        for i in range(len(st)):
            # 走向和朝外方向快平行时，沿用上一站的朝向，避免翻面。
            n = ref[i] - flow[i] * (ref[i] @ flow[i])
            a = np.linalg.norm(n)
            if i:
                keep = up[i - 1] - flow[i] * (up[i - 1] @ flow[i])
                keep /= max(np.linalg.norm(keep), 1e-9)
                if n @ keep < 0:
                    n = -n if a < .35 else n
                m = np.clip((a - .15) / .45, 0, 1)
                n = n / max(a, 1e-9) * m + keep * (1 - m)
            up[i] = unit(n) if np.linalg.norm(n) > 1e-6 else unit(np.cross(flow[i], [1., 0, 0]))
        lat = np.cross(flow, up)
        sway, rise = lat, up
        lat, up = lat * np.cos(r)[:, None] - up * np.sin(r)[:, None], up * np.cos(r)[:, None] + lat * np.sin(r)[:, None]
        if sink:
            mid = mid - unit(mid) * (sink * np.interp(st, [0, .10, .22], [1, .35, 0]))[:, None]
        if wave:
            # 两条边跟着没加波浪的中线平移，弯的内侧就不会自己叠起来。
            a = 2 * np.pi * -mid[:, 1] / wave[1] + np.radians(wave[2] if len(wave) > 2 else 0)
            env = wave[0] * np.interp(st, [0, .15, .5, 1], [0, 0, 1, 1])
            mid = mid + sway * (env * np.sin(a))[:, None] + rise * (env * .4 * (1 + np.cos(a)))[:, None]
        k = Lock(name, mid, lat, up, w, d, side, visible, st)
        self.locks.append(k)
        return k

    def edges(self, name, a, b, thick, side='B'):
        """直接画两条边。照着参考图描轮廓时最顺手：正面图读 X、Y，侧面图读 Z、Y。

        Args:
            a, b: 边线 A 和 B，从根到梢各一串点（头内坐标毫米），点数相同，同序号的两点在同一个横截面上，最后一点重合。从外面看、发根朝上时，B 在左手边。
            thick: 厚度，毫米。一个数（自动两头薄中间厚），或逐点给。
            side: 厚的一侧靠 'A' 还是靠 'B'。
        Returns:
            画好的 Lock。
        """
        a, b = np.array(a, float), np.array(b, float)
        if a.shape != b.shape or len(a) < 3:
            raise ValueError(f'{name}: 两条边的点数要一样，至少三个点')
        b[-1] = a[-1]
        p, span = (a + b) / 2, b - a
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        s, st = t / t[-1], grid(len(a))
        flow = unit(tangents(p, t))
        n = np.cross(span, flow)
        n[-1] = n[-2]
        up = unit(n)
        # 走向和宽度方向定下来以后，朝外的那一面永远背离头。
        if (up[:-1] * unit(p[:-1])).sum() < 0:
            a, b, span, up, side = b, a, -span, -up, 'A' if side == 'B' else 'B'
        d = np.interp(s, S, THICK) * thick if np.ndim(thick) == 0 else np.asarray(thick, float) * (s < 1)
        k = .33 if side == 'B' else -.33
        re = lambda v: np.stack([np.interp(st, s, v[:, j]) for j in range(3)], 1)
        w = np.linalg.norm(span, axis=1)
        o = Lock(name, re(p), unit(re(np.vstack([span[:-1], span[-2]]))), unit(re(up)), np.interp(st, s, w), np.interp(st, s, d), side, s=st)
        o.edges = {r: bezier(v, tangents(v, t), t) for r, v in dict(A=a, B=b, T=p + span * k - up * d[:, None]).items()}
        self.locks.append(o)
        return o

    def _add(self, name, mid, side, up, w, d, thick, st):
        k = Lock(name, mid, side, up, w, d, thick, s=st)
        self.locks.append(k)
        return k

    def split(self, parent, name, edge=1, start=.15, leave=.45, width=.38, out=9., lift=3., drop=0., longer=1.05, thick=None):
        """从大束旁边带出一小束：先埋在大束里跟着走，再慢慢分开。解决「布片感」主要靠它。

        Args:
            parent: 大束。
            edge: 1 从 B 边出来，-1 从 A 边出来。从外面看、发根朝上时，lock 画的束 B 边在左手边。
            start: 从大束全长的哪里起笔。起笔埋在大束里面，看不见。刘海这类短束给 .05 到 .1，不然根会从中间冒出来。
            leave: 从全长的哪里开始离开大束。
            width: 相对大束最宽处的比例。
            out: 到发梢时往旁边离开多少毫米。
            lift: 到发梢时往外翘多少毫米，负数往里收。
            drop: 到发梢时再往下垂多少毫米。
            longer: 相对大束的长度，1.05 是长出 5%，0.8 是短一截。
        Returns:
            新的 Lock。
        """
        st = parent.s
        e = start + (longer - start) * st
        c, sd, up, w, d = parent.at(np.minimum(e, 1))
        tail = unit(np.diff(parent.at(np.array([.93, 1.]))[0], axis=0))[0]
        c = c + tail * (np.maximum(e - 1, 0) * parent.length())[:, None]
        g = np.clip((e - leave) / max(longer - leave, .05), 0, 1) ** 1.7
        body = np.maximum(d, .15 * parent.d.max())
        half = np.maximum(w, .22 * parent.w.max() * (e > .3))
        side = half * .36 + out * g
        # 根埋在大束里，往外走的时候贴着大束鼓起来的那个面，不会被它吞掉。
        top = .19 * w * np.clip(1 - (2 * side / np.maximum(w, 1e-3)) ** 2, 0, 1)
        deep = np.interp(st, [0, .12, .35], [1, .55, 0])
        mid = c + sd * (edge * side)[:, None] + up * (top * (1 - deep) - .55 * body * deep + .3 + lift * g)[:, None] - np.array([0, 1., 0]) * (drop * g)[:, None]
        flow = unit(tangents(mid, st))
        lat = unit(sd - flow * (sd * flow).sum(1, keepdims=True))
        n = np.cross(lat, flow)
        n *= np.sign((n * up).sum(1, keepdims=True) + 1e-9)
        W = parent.w.max() * width
        return self._add(name, mid, lat, n, W * np.interp(st, S, WIDTH), (thick or W * .34) * np.interp(st, S, THICK), 'B' if edge > 0 else 'A', st)

    def wisp(self, parent, name, edge=1, start=.2, leave=.35, width=2.2, out=14., lift=5., drop=0., longer=1.12):
        """细丝，做法和 split 一样，宽度直接给毫米。每个方向几根就够。"""
        return self.split(parent, name, edge, start, leave, width / parent.w.max(), out, lift, drop, longer, thick=width * .45)

    def fill(self, a, b, n, name='补', seed=1, vary=.25, lift=0.):
        """在相邻两束之间补出 n 束，用来铺里层。每束的宽、长、翻转都略有不同。

        Args:
            a, b: 已经画好的两束，走向要大致相同。
            n: 补几束。
            vary: 变化幅度，0 到 0.4。
            lift: 整体再抬高（正）或压低（负）多少毫米。
        Returns:
            新的 Lock 列表。
        """
        rng = np.random.default_rng(seed)
        st = a.s if len(a.s) >= len(b.s) else b.s
        (am, aside, aup, aw, ad), (bm, bside, bup, bw, bd) = a.at(st), b.at(st)
        # 绕着头取中间：头顶绕颅骨中心，垂下来的部分绕竖轴，长束也不会抄近路穿进头里。
        ca, cb = (np.minimum(m, 0) * [0, 1, 0] for m in (am, bm))
        ra, rb = np.linalg.norm(am - ca, axis=1), np.linalg.norm(bm - cb, axis=1)
        out = []
        for i in range(n):
            q = (i + 1 + rng.uniform(-vary, vary) * .8) / (n + 1)
            mix = lambda x, y: x * (1 - q) + y * q
            mid = unit(mix(unit(am - ca), unit(bm - cb))) * mix(ra, rb)[:, None] + mix(ca, cb)
            e = np.minimum(st * (1 + rng.uniform(-vary, vary) * .4), 1.12)
            k = bezier(mid, tangents(mid, st), st)
            tail = unit(mid[-1] - mid[-2])
            mid = sample(k, np.interp(np.minimum(e, 1), st, np.arange(len(st)))) + tail * (np.maximum(e - 1, 0) * a.length())[:, None]
            bump = np.sin(np.pi * st) ** 2
            up, side = unit(mix(aup, bup)), unit(mix(aside, bside))
            mid = mid + (up * rng.uniform(-1.3, 1.3) + side * rng.uniform(-1, 1) * vary * 8) * bump[:, None] + up * (lift * np.interp(st, [0, .15], [0, 1]))[:, None]
            c, s = np.cos(t := np.radians(rng.uniform(-9, 9))), np.sin(t)
            side, up = side * c - up * s, up * c + side * s
            flow = unit(tangents(mid, st))
            side = unit(side - flow * (side * flow).sum(1, keepdims=True))
            up2 = np.cross(side, flow)
            up = up2 * np.sign((up2 * up).sum(1, keepdims=True) + 1e-9)
            g = 1 + rng.uniform(-vary, vary)
            out.append(self._add(f'{name} {i + 1}', mid, side, up, mix(aw, bw) * g, mix(ad, bd) * (1 + rng.uniform(-vary, vary)), rng.choice(['A', 'B']), st))
        return out

    def mirror(self, k, name, turn=0., lift=0., width=1., longer=1.):
        """把一束镜像到另一侧，同时改一点，避免左右一模一样。

        Args:
            k: 要镜像的 Lock。
            turn: 发梢绕竖轴多转几度。
            lift: 中段多抬几毫米。
            width: 宽度系数。
            longer: 长度系数，0.85 到 1.15。
        """
        flip, st = np.array([-1., 1, 1]), k.s
        e = st * longer
        base = bezier(k.mid, tangents(k.mid, st), st)
        mid = sample(base, np.interp(np.minimum(e, 1), st, np.arange(len(st)))) + unit(k.mid[-1] - k.mid[-2]) * (np.maximum(e - 1, 0) * k.length())[:, None]
        a = np.radians(turn) * st ** 2
        turned = lambda v: np.stack([v[:, 0] * np.cos(a) + v[:, 2] * np.sin(a), v[:, 1], v[:, 2] * np.cos(a) - v[:, 0] * np.sin(a)], 1)
        mid = turned(mid + k.up * (lift * np.sin(np.pi * st) ** 2)[:, None]) * flip
        return self._add(name, mid, -turned(k.side) * flip, turned(k.up) * flip, k.w * (1 + (width - 1) * np.sin(np.pi * st)), k.d.copy(), 'A' if k.thick == 'B' else 'B', st)


class Hair:
    """一头头发。"""

    def __init__(self, head, title):
        self.head, self.title, self.layers = head, title, []

    def layer(self, name, role='外层', color=None):
        """开一个图层。role 只能是 里层、中层、外层、碎发。"""
        if role not in ROLES:
            raise ValueError(f'role 只能是 {ROLES}')
        self.layers.append(Layer(self, name, role, color or COLORS[len(self.layers) % len(COLORS)]))
        return self.layers[-1]

    def over(self, start, end, lifts, ear=False):
        """贴着头皮从一处走到另一处的路径。

        Args:
            start, end: (绕头角度, 仰角)。绕头角度可以超过 180，例如从 170 走到 200。
            lifts: 每一站离头皮的毫米数，几个数就有几站。
        Returns:
            可直接交给 lock 的点列表。
        """
        from .head import direction
        a, b = direction(*start), direction(*end)
        w = np.arccos(np.clip(a @ b, -1, 1))
        t = np.linspace(0, 1, len(lifts))
        d = unit(((np.sin((1 - t) * w)[:, None] * a + np.sin(t * w)[:, None] * b) / np.sin(w)) if w > 1e-3 else np.tile(a, (len(t), 1)))
        return list(d * (self.head.radius(d, ear) + np.asarray(lifts, float))[:, None])

    def seam(self, marks):
        """分缝尺：两边的发束都从这条线上起笔，中间才不会空出一条头皮。

        Args:
            marks: 分缝经过的几处 (绕头角度, 仰角)，从额前到发旋。
        Returns:
            函数 s(t, side, lift)：t 0 额前、1 发旋；side 往角色左边 (正) 或右边 (负) 偏几毫米，两边各偏 1 到 2 就够。
        """
        from .head import direction
        d = np.array([direction(*m) for m in marks])
        a = np.r_[0, np.cumsum(np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1))))]

        def s(t, side=0., lift=0.):
            q = np.array([np.interp(t * a[-1], a, d[:, k]) for k in range(3)])
            p = np.array([np.interp(min(t + .03, 1.03) * a[-1], a, d[:, k]) for k in range(3)]) - q
            if np.linalg.norm(p) < 1e-6:
                p = d[-1] - d[-2]
            q /= np.linalg.norm(q)
            x = unit(np.cross(p, q))
            # 从额前往发旋走时，叉积朝角色左边。
            v = unit(q * float(self.head.radius(q)) + x * side)
            return v * (float(self.head.radius(v)) + lift)
        return s

    def tail(self, axis, radius):
        """马尾、辫子、披发这类成股头发的尺：给一条中轴和每处的粗细，在它的截面上取点。

        Args:
            axis: 中轴从根到梢的几个点。
            radius: 每个点处的半径，毫米，和 axis 等长。
        Returns:
            函数 s(t, turn, r)：t 0 根 1 梢；turn 0 朝外（背离头），90 朝角色左边，180 朝头；r 离中心几成，可以大于 1。
            画的时候 lock 的 out 传 s.out，厚度才会朝着中轴。
        """
        p, rad = np.array(axis, float), np.array(radius, float)
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        k, g = bezier(p, tangents(p, a), a), np.linspace(0, 1, 160)
        line = sample(k, np.interp(g, a / a[-1], np.arange(len(p))))
        flow = unit(np.gradient(line, axis=0))
        away = np.zeros_like(line)
        v = unit(line[len(line) // 3]) * [0, 0, 1] - [0, 0, .2]
        for i, f in enumerate(flow):
            v = v - f * (v @ f)
            v = v / max(np.linalg.norm(v), 1e-9)
            away[i] = v
        left = np.cross(away, flow)
        left *= np.sign(left[:, 0].sum() or 1)

        def s(t, turn, r=1.):
            q = lambda m: np.array([np.interp(t, g, m[:, j]) for j in range(3)])
            c = np.radians(turn)
            w = np.interp(t, a / a[-1], rad) * r
            return q(line) + (q(away) * np.cos(c) + q(left) * np.sin(c)) * w
        s.out = lambda x: unit(x - line[np.argmin(((line - x) ** 2).sum(1))] + 1e-6)
        return s

    def pieces(self):
        """依次给出 (图层序号, 图层, 束)。"""
        for i, l in enumerate(self.layers):
            for k in l.locks:
                yield i, l, k

    def save(self, path):
        """存成三维画布能打开的纯曲线文件，坐标是世界米。"""
        c = np.tile(self.head.center, 3)
        doc = dict(format='nibelle-space-1', title=self.title, model=None, layers=[])
        for i, l in enumerate(self.layers, 1):
            ps = []
            for j, k in enumerate(l.locks, 1):
                e = k.knots()
                ps.append(dict(id=f'{i:02}-{j:03}', name=k.name, visible=k.visible, locked=False,
                               edges=[dict(id=f'{i:02}-{j:03}-{r}', role=r, knots=((e[r] + c) / 1000).round(7).tolist()) for r in 'ABT']))
            doc['layers'].append(dict(id=f'layer-{i:02}', name=f'{l.role} · {l.name}', color=l.color, visible=True, locked=False, pieces=ps))
        Path(path).write_text(json.dumps(doc, ensure_ascii=False, separators=(',', ':')), 'utf8')
        return doc


def load(head, path, roles=None):
    """读回画布里改过的曲线，之后可以照样转面片、出图、检查。

    Args:
        head: Head。
        path: .curves.json 或 .nib3d。
        roles: 图层名 → 层别 的函数；默认看图层名开头的「里层 · 」这类字样。
    Returns:
        Hair。
    """
    doc = json.loads(Path(path).read_text('utf-8-sig'))
    h = Hair(head, doc['title'])
    c = np.tile(head.center, 3)
    for l in doc['layers']:
        first = l['name'].split(' · ')[0]
        n = l['name']
        guess = '里层' if n.startswith(('内层', '底层')) else ('碎发' if '碎' in n or '丝' in n else '外层')
        role = roles(n) if roles else (first if first in ROLES else guess)
        y = h.layer(l['name'].split(' · ', 1)[1] if first in ROLES else l['name'], role, l['color'])
        for p in l['pieces']:
            e = {q['role']: np.asarray(q['knots'], float) * 1000 - c for q in p['edges']}
            if set(e) != set('ABT') or min(len(v) for v in e.values()) < 2:
                print(f'跳过 {l["name"]} / {p["name"]}: 三条线没画全')
                continue
            if len({len(v) for v in e.values()}) != 1:
                e = {r: even(v, max(10, *map(len, e.values()))) for r, v in e.items()}
            a, b, t = (e[r][:, :3] for r in 'ABT')
            m = (a + b) / 2
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m, axis=0), axis=1))]
            s /= s[-1]
            st = grid(len(m))
            re = lambda v: np.stack([np.interp(st, s, v[:, j]) for j in range(3)], 1)
            span = b - a
            w = np.linalg.norm(span, axis=1)
            flow = unit(tangents(m, s))
            up = unit(np.cross(span, flow))
            d = ((m - t) * up).sum(1)
            up, d = up * np.sign(np.median(d) or 1), np.abs(d)
            near = 'A' if np.linalg.norm(t - a) < np.linalg.norm(t - b) else 'B'
            k = Lock(p['name'], re(m), unit(re(span) + 1e-9), unit(re(up) + 1e-9), np.interp(st, s, w), np.interp(st, s, d), near, p.get('visible', True), st)
            k.edges = e
            y.locks.append(k)
    return h
