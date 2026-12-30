# -*- coding: utf-8 -*-
"""读头模，量头皮，给画线提供坐标尺。

画线时统一用「头内坐标」：原点在颅骨中心，单位毫米，
+X 是角色左边，+Y 向上，+Z 是脸的朝向。
"""
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from .raster import basis, raster

# 默认发际线：绕头角度（0 正前，180 正后）对应的高度，按颅顶到中心的距离归一。
HAIRLINE = np.array([
    (0, .55), (10, .54), (20, .46), (30, .37), (40, .20), (45, .04), (50, -.05), (55, -.17), (60, -.25),
    (70, -.31), (80, -.35), (90, -.39), (98, -.31), (106, -.26), (112, -.29), (116, -.37), (118, -.46),
    (119, -.73), (124, -.84), (130, -.91), (140, -1.02), (150, -1.08), (160, -1.12), (166, -1.12), (174, -1.06), (180, -1.02)])

KIND = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
WIDE = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def read_glb(path):
    """读取 GLB，展开节点变换。

    Args:
        path: 贴图内嵌的 .glb 文件。
    Returns:
        部件列表，每个含 name、P、F、N、UV、color、tex、alpha，坐标为文件原单位。
    """
    raw = Path(path).read_bytes()
    size = struct.unpack_from('<I', raw, 12)[0]
    js = json.loads(raw[20:20 + size])
    blob = raw[28 + size:]

    def array(i):
        acc = js['accessors'][i]
        view = js['bufferViews'][acc['bufferView']]
        kind, k = np.dtype(KIND[acc['componentType']]), WIDE[acc['type']]
        at = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
        step = view.get('byteStride') or kind.itemsize * k
        if step == kind.itemsize * k:
            return np.frombuffer(blob, kind, acc['count'] * k, at).reshape(-1, k)
        rows = np.frombuffer(blob, 'u1', step * (acc['count'] - 1) + kind.itemsize * k, at)
        return np.stack([np.frombuffer(rows[j * step:j * step + kind.itemsize * k].tobytes(), kind) for j in range(acc['count'])])

    images = []
    for im in js.get('images', []):
        if 'bufferView' in im:
            v = js['bufferViews'][im['bufferView']]
            images.append(np.asarray(Image.open(io.BytesIO(blob[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']])).convert('RGBA')))
        else:
            images.append(None)

    def local(n):
        if 'matrix' in n:
            return np.array(n['matrix'], float).reshape(4, 4).T
        m = np.eye(4)
        x, y, z, w = n.get('rotation', (0, 0, 0, 1))
        m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * n.get('scale', (1, 1, 1))
        m[:3, 3] = n.get('translation', (0, 0, 0))
        return m

    parts = []

    def walk(i, m):
        n = js['nodes'][i]
        m = m @ local(n)
        if 'mesh' in n:
            for pr in js['meshes'][n['mesh']]['primitives']:
                P = array(pr['attributes']['POSITION']).astype(float) @ m[:3, :3].T + m[:3, 3]
                F = (array(pr['indices']).reshape(-1, 3) if 'indices' in pr else np.arange(len(P)).reshape(-1, 3)).astype(np.int64)
                N = array(pr['attributes']['NORMAL']).astype(float) @ m[:3, :3].T if 'NORMAL' in pr['attributes'] else normals(P, F)
                mat = js.get('materials', [{}])[pr.get('material', 0)] if js.get('materials') else {}
                pbr = mat.get('pbrMetallicRoughness', {})
                tex = pbr.get('baseColorTexture')
                parts.append(dict(name=n.get('name', ''), P=P, F=F, N=N,
                                  UV=array(pr['attributes']['TEXCOORD_0']).astype(float) if 'TEXCOORD_0' in pr['attributes'] else None,
                                  color=np.array(pbr.get('baseColorFactor', (1, 1, 1, 1)), float),
                                  tex=images[js['textures'][tex['index']]['source']] if tex else None,
                                  alpha=mat.get('alphaMode', 'OPAQUE')))
        for c in n.get('children', []):
            walk(c, m)

    for i in js['scenes'][js.get('scene', 0)]['nodes']:
        walk(i, np.eye(4))
    return parts


def normals(P, F):
    """按面积加权求顶点法线。"""
    n = np.zeros_like(P)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def direction(az, el):
    """绕头角度、仰角（度）换成方向。0 正前，90 角色左耳，180 正后。"""
    a, e = np.radians(az), np.radians(el)
    return np.stack(np.broadcast_arrays(np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)), -1)


class Head:
    """一个头模加一张头皮尺。

    同目录若有 head.json，可覆盖 center（米，世界坐标）、hairline（[[角度, 头内高度毫米], …]）和 skin（皮肤部件名）。
    """

    def __init__(self, path):
        self.path = Path(path)
        self.parts = read_glb(path)
        cfg = self.path.with_name('head.json')
        self.cfg = json.loads(cfg.read_text('utf8')) if cfg.exists() else {}
        big = np.vstack([p['P'] for p in self.parts])
        # 米制的头高零点几，毫米制上百。统一成毫米。
        self.unit = 1000. if np.ptp(big[:, 1]) < 5 else (10. if np.ptp(big[:, 1]) < 60 else 1.)
        skin = [p for p in self.parts if p['name'] == self.cfg['skin']] if 'skin' in self.cfg else self.parts
        skin = max(skin, key=lambda p: len(p['F']))
        P = skin['P'] * self.unit
        self.center = np.array(self.cfg['center'], float) * 1000 if 'center' in self.cfg else self._center(P)
        for p in self.parts:
            p['P'] = p['P'] * self.unit - self.center
        self.P, self.F = skin['P'], skin['F']
        self.N = normals(self.P, self.F)
        self.top = float(self.P[np.hypot(self.P[:, 0], self.P[:, 2]) < 25, 1].max())
        self._cube()
        line = np.array(self.cfg['hairline'], float) if 'hairline' in self.cfg else HAIRLINE * [1, self.top]
        self.line = line[np.argsort(line[:, 0])]

    @staticmethod
    def _center(P):
        """用颅骨前后深度估中心：中心约在颅顶以下 0.46 倍深度处。"""
        top, depth = P[:, 1].max(), 170.
        x0 = np.median(P[P[:, 1] > top - 30, 0])
        for _ in range(8):
            band = P[(np.abs(P[:, 1] - (top - .46 * depth)) < 5) & (np.abs(P[:, 0] - x0) < 30)]
            depth = np.ptp(band[:, 2])
        return np.array([x0, top - .46 * depth, (band[:, 2].max() + band[:, 2].min()) / 2])

    def _cube(self, n=320):
        """从中心往外看六个面，记下每个方向的第一层（颅骨）和最外层（含耳朵）距离。"""
        self.axes = [np.array(a, float) for a in (((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
                                                  ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
                                                  ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)))]
        self.near, self.far, self.n = [], [], n
        for d, u, v in self.axes:
            z = self.P @ d
            f = self.F[(z[self.F] > 4).all(1)]
            safe = np.maximum(z, 4)
            xy = np.stack([(self.P @ u / safe / 1.06 + 1) * n / 2, (self.P @ v / safe / 1.06 + 1) * n / 2], 1)
            g = (np.arange(n) + .5) / n * 2 - 1
            ray = np.sqrt(1 + (g[None] * 1.06) ** 2 + (g[:, None] * 1.06) ** 2)
            for far, keep in ((False, self.near), (True, self.far)):
                _, inv = raster(xy, -1 / safe, f, n, n, far=far)
                r = np.where(np.isinf(inv), np.nan, -1 / np.where(np.isinf(inv), 1, inv)) * ray
                keep.append(self._fill(r))

    @staticmethod
    def _fill(r):
        """眼眶、颈底这类没有面的方向，用周围的读数补上。"""
        if np.isnan(r).all():
            return np.full_like(r, 90.)
        while np.isnan(r).any():
            pad = np.pad(r, 1, constant_values=np.nan)
            ring = np.stack([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
            with np.errstate(all='ignore'):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    mean = np.nanmean(ring, 0)
            r = np.where(np.isnan(r), mean, r)
        return r

    def radius(self, dirs, ear=False):
        """某个方向上，中心到头皮的距离。

        Args:
            dirs: 方向 (…, 3)，不必归一。
            ear: 为真时取最外层，把耳朵算进去。
        Returns:
            距离，毫米。
        """
        d = np.asarray(dirs, float)
        shape = d.shape[:-1]
        d = d.reshape(-1, 3)
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        maps = self.far if ear else self.near
        face = np.argmax(np.stack([d @ a[0] for a in self.axes], 1), 1)
        out = np.empty(len(d))
        for k, (ax, u, v) in enumerate(self.axes):
            m = face == k
            if not m.any():
                continue
            z = d[m] @ ax
            x = np.clip((d[m] @ u / z / 1.06 + 1) * self.n / 2 - .5, 0, self.n - 1.001)
            y = np.clip((d[m] @ v / z / 1.06 + 1) * self.n / 2 - .5, 0, self.n - 1.001)
            i, j = x.astype(int), y.astype(int)
            fx, fy, g = x - i, y - j, maps[k]
            out[m] = (g[j, i] * (1 - fx) + g[j, i + 1] * fx) * (1 - fy) + (g[j + 1, i] * (1 - fx) + g[j + 1, i + 1] * fx) * fy
        return out.reshape(shape)

    # ---- 画线用的尺子 ----
    def on(self, az, el, lift=0., ear=False):
        """按「绕头角度、仰角、离头皮多高」取一个点。

        Args:
            az: 0 正前，90 角色左耳，-90 右耳，180 正后。
            el: 0 与颅骨中心等高，90 头顶，负数往下。
            lift: 离头皮的毫米数，负数是压进头皮里。
            ear: 头发要从耳朵外面过时设为真。
        Returns:
            头内坐标，毫米。
        """
        d = direction(az, el)
        return d * (self.radius(d, ear) + lift)[..., None] if np.ndim(az) or np.ndim(el) else d * (float(self.radius(d, ear)) + lift)

    def read(self, view, h, y, lift=6., ear=False):
        """照坐标图上读到的数取点，补上看不见的那一维：这一点离头皮 lift 毫米，在看得见的那一侧。

        Args:
            view: 从哪张图上读的，视角名或 (绕头角度, 仰角)。
            h: 横轴的读数。正面和背面是 X，侧面是 Z，斜角度是图上标的「横」。
            y: 高度读数。
        Returns:
            头内坐标，毫米。读的位置在头的轮廓外面时，取离头最近的深度；往下垂的部分自己定深度更准。
            靠近头的轮廓边时深度变得很快，读数差一点就跑很远，那里改用 on。
        """
        from .look import VIEWS, eye
        from .ref import across
        d = eye(*(VIEWS[view] if isinstance(view, str) else view))
        u, v = basis(d)
        z = np.linspace(190, -40, 921)
        p = u * (h * across(view)[1]) + v * y + z[:, None] * d
        gap = np.linalg.norm(p, axis=1) - self.radius(p, ear) - lift
        inside = np.flatnonzero(gap <= 0)
        return p[inside[0] if len(inside) else int(np.argmin(gap))]

    def arc(self, a, b, lifts, bend=0., ear=False):
        """贴着头皮从 a 走到 b，均匀取几个点。画贴头的那段最快。

        Args:
            a, b: 起点和终点，(绕头, 仰角)，或空间里的一个点。
            lifts: 沿路每个点离头皮几毫米，给几个数就取几个点。
            bend: 路线中间往旁边弯几度，正数往走向的左手边。
            ear: 为真时从耳朵外面过。
        Returns:
            点的列表，可以接着往后加垂下来的点。
        """
        a, b = (direction(*q) if len(q) == 2 else np.asarray(q, float) / np.linalg.norm(q) for q in (a, b))
        w = np.arccos(np.clip(a @ b, -1, 1))
        t = np.linspace(0, 1, len(lifts))
        d = (np.sin((1 - t) * w)[:, None] * a + np.sin(t * w)[:, None] * b) / np.sin(w)
        n = np.cross(a, b)
        d = d + n / np.linalg.norm(n) * (np.tan(np.radians(bend)) * np.sin(np.pi * t))[:, None]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return list(d * (self.radius(d, ear) + np.asarray(lifts, float))[:, None])

    def fall(self, az, y, out=10.):
        """离开头往下垂的那段：从头在这个方向最宽的地方垂直落下来，再往外 out 毫米，不会切进耳朵和脸。

        Args:
            az: 绕头角度。
            y: 高度，一般在 -20 以下。
            out: 离开几毫米。越往下给得越大，头发就越往外张；给负数是往脖子收。
        """
        el = np.linspace(-45, 60, 43)
        p = self.on(np.full(43, float(az)), el, ear=True)
        r = np.hypot(p[:, 0], p[:, 2]).max() + out
        a = np.radians(az)
        return np.array([r * np.sin(a), y, r * np.cos(a)])

    def rim(self, t, up=0.):
        """沿发际线均匀取位置，用来排里层的起点。发际线在鬓角和耳后几乎是竖的，按绕头角度等分那里会漏。

        Args:
            t: 0 额头正中，1 后颈正中，负数走角色右边。0 到 1 之间按发际线的实际长度等分。
            up: 往里（往头顶）挪几度。
        Returns:
            (绕头角度, 仰角)，可以直接给 on 和 over：on(*head.rim(.3), 2)。
        """
        if not hasattr(self, '_rim'):
            az, el = np.linspace(0, 180, 361), np.linspace(-85, 88, 693)
            y = self.on(np.repeat(az, len(el)), np.tile(el, len(az)))[:, 1].reshape(len(az), -1)
            e = el[np.argmin(np.abs(y - self.hairline(az)[:, None]), 1)]
            p = self.on(az, e)
            self._rim = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))], az, e
        s, az, e = self._rim
        q = abs(t) * s[-1]
        return float(np.sign(t) * np.interp(q, s, az)), float(np.interp(q, s, e)) + up

    def pole(self, az, el):
        """以头皮上一点（马尾扎口、发旋）为极点，返回一把放射状的尺。

        Args:
            az, el: 极点的绕头角度和仰角。高马尾扎口约 (180, 37)，发旋约 (180, 65)。
        Returns:
            函数 at(dist, turn, lift)：dist 离极点多少度，turn 0 朝额头、正数朝角色左边、180 朝后颈。
        """
        axis = direction(az, el)
        up = np.array([0, 0, 1.]) if abs(axis[1]) > .999 else np.array([0, 1., 0])
        front = up - axis * (up @ axis)
        # turn = 0 指向头顶再往额头。极点在脑后时，头顶方向就是朝前。
        front /= np.linalg.norm(front)
        side = np.array([1., 0, 0]) - axis * axis[0]
        side -= front * (side @ front)
        side /= np.linalg.norm(side)

        def at(dist, turn, lift=0., ear=False):
            b, t = np.radians(dist), np.radians(turn)
            d = np.cos(b) * axis + np.sin(b) * (np.cos(t) * front + np.sin(t) * side)
            return d * (float(self.radius(d, ear)) + lift)
        return at

    @staticmethod
    def ring(az, y, r):
        """头发离开头皮往下垂的部分用这把尺：绕头角度、头内高度、离中轴多远。

        Args:
            az: 0 正前，90 角色左边。
            y: 高度，毫米。眉毛、下巴这类高度先用 head 命令的核对图量。
            r: 离颅骨中心竖直轴的水平距离，毫米。
        """
        a = np.radians(az)
        return np.array([r * np.sin(a), y, r * np.cos(a)])

    def hairline(self, az):
        """某个绕头角度上，发际线的头内高度。"""
        return np.interp(np.abs((np.asarray(az, float) + 180) % 360 - 180), *self.line.T)

    def scalp(self, gap=2.6, seed=7):
        """在发际线以内的头皮上均匀取点。

        Args:
            gap: 点距，毫米。
        Returns:
            (点, 法线, 分区编号)。分区名见 ZONES。
        """
        tri = self.P[self.F]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
        rng = np.random.default_rng(seed)
        want = area / gap ** 2
        n = np.floor(want).astype(int) + (rng.random(len(area)) < want % 1)
        k = np.repeat(np.arange(len(area)), n)
        r1, r2 = np.sqrt(rng.random(len(k))), rng.random(len(k))
        w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
        p = (tri[k] * w[:, :, None]).sum(1)
        nn = (self.N[self.F[k]] * w[:, :, None]).sum(1)
        nn /= np.linalg.norm(nn, axis=1, keepdims=True)
        az = np.degrees(np.arctan2(p[:, 0], p[:, 2]))
        r = np.linalg.norm(p, axis=1)
        ok = (p[:, 1] > self.hairline(az)) & (np.abs(r - self.radius(p)) < .6) & ((nn * p).sum(1) > 0)
        p, nn, az = p[ok], nn[ok], np.abs(az[ok])
        zone = np.select([p[:, 1] > .64 * self.top, az < 45, az < 90, az < 119, az < 140, p[:, 1] < -.54 * self.top], [0, 1, 2, 3, 4, 5], 6)
        return p, nn, zone

    def report(self):
        """量出落笔要用的几个位置，单位毫米，头内坐标。"""
        rows = [f'颅骨中心（世界坐标，米）: {np.round(self.center / 1000, 4).tolist()}', f'颅顶高 {self.top:.1f}']
        for name, az, el in (('额头正中', 0, 25), ('左太阳穴', 60, 10), ('后枕最凸处', 180, 0)):
            rows.append(f'{name} on({az},{el}): {np.round(self.on(az, el), 1).tolist()}')
        rows.append('发际线（绕头角度: 高度 → 对应仰角）')
        for az in (0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180):
            y = float(self.hairline(az))
            els = np.linspace(-85, 85, 341)
            e = els[np.argmin(np.abs(self.on(np.full(341, float(az)), els)[:, 1] - y))]
            rows.append(f'  {az:>3}°: {y:6.1f} → {e:5.1f}°   头皮点 {np.round(self.on(az, e), 1).tolist()}')
        ear = [(az, el, float(self.radius(direction(az, el), True) - self.radius(direction(az, el)))) for az in range(70, 131, 3) for el in range(-60, 31, 3)]
        ear = [e for e in ear if e[2] > 3]
        if ear:
            rows.append(f'耳朵大约在 绕头 {min(e[0] for e in ear)}°–{max(e[0] for e in ear)}°，仰角 {min(e[1] for e in ear)}°–{max(e[1] for e in ear)}°，最多凸出 {max(e[2] for e in ear):.0f} 毫米')
        return '\n'.join(rows)


ZONES = ['顶冠', '额际', '鬓角', '耳上', '耳后', '后颈', '后枕']
