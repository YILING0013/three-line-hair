# -*- coding: utf-8 -*-
"""出图：素模、三渲二、拆层、发根。全部用 numpy 算，不需要显卡。"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .raster import bary, basis, raster

# 名称: (绕头角度, 仰角)。角度是相机所在的方向。
VIEWS = {'正面': (0, 0), '左前': (38, 6), '左侧': (90, 0), '左后': (142, 8), '背面': (180, 0), '右后': (-142, 8), '右侧': (-90, 0), '右前': (-38, 6), '俯视': (0, 78), '斜上': (30, 42), '后上': (180, 50)}
PAPER = np.array([236, 233, 240.]) / 255
LIGHT = np.array([.38, .62, .69])


def eye(az, el):
    """相机方向的单位向量。"""
    a, e = np.radians(az), np.radians(el)
    return np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])


def font(size):
    """找一个能写中文的字体，找不到就用默认。"""
    for f in ('msyh.ttc', 'PingFang.ttc', '/System/Library/Fonts/PingFang.ttc', 'NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 'wqy-zenhei.ttc', 'arial.ttf'):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def blur(a, r):
    """方框模糊两遍，边界取边缘值。"""
    r = int(r)
    if r < 1:
        return a
    for ax in (0, 1, 0, 1):
        pad = [(0, 0)] * a.ndim
        pad[ax] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad, mode='edge'), axis=ax)
        n = c.shape[ax]
        a = (np.take(c, range(2 * r + 1, n), ax) - np.take(c, range(0, n - 2 * r - 1), ax)) / (2 * r + 1)
    return a


def tones(color, s):
    """发色。一个颜色，或用逗号隔开的几个，从根到梢渐变。

    Returns:
        每个点的颜色 (n, 3)。
    """
    c = np.array([[int(x.strip()[i:i + 2], 16) for i in (1, 3, 5)] for x in color.split(',')]) / 255
    return np.stack([np.interp(s, np.linspace(.1, .95, len(c)), c[:, k]) for k in range(3)], -1)


def shift(a, dy, dx):
    """整张图平移，空出来的地方用边缘值补，不从对边绕回来。"""
    h, w = a.shape
    return a[np.clip(np.arange(h) - dy, 0, h - 1)][:, np.clip(np.arange(w) - dx, 0, w - 1)]


class Stage:
    """头和头发合成一个场景，按视角出图。"""

    def __init__(self, head, mesh=None, hide=()):
        """
        Args:
            head: Head。
            mesh: Mesh，可以为空，只看头。
            hide: 要隐藏的层别，如 ('外层', '碎发')。
        """
        self.head, self.mesh = head, mesh
        P, F, N, part, base = [], [], [], [], 0
        self.src = []
        for i, p in enumerate(head.parts):
            P.append(p['P']), F.append(p['F'] + base), N.append(p['N'])
            part.append(np.full(len(p['F']), -1 - i))
            base += len(p['P'])
        self.nhead = base
        if mesh is not None:
            f = mesh.F
            if hide:
                off = np.array([r in hide for r in mesh.roles])
                f = f[~off[mesh.K[f[:, 0]]]]
            P.append(mesh.P), F.append(f + base), N.append(mesh.N)
            part.append(mesh.K[f[:, 0]])
        self.P, self.F, self.N, self.part = (np.concatenate(z) for z in (P, F, N, part))

    def box(self):
        """全部可见内容的中心和边长，毫米。"""
        q = self.P[np.unique(self.F)]
        lo, hi = q.min(0), q.max(0)
        lo[1] = max(lo[1], hi[1] - 1e9)
        return (lo + hi) / 2, float((hi - lo).max()) * 1.06

    def shot(self, view, size=720, mode='clay', at=None, span=None, ss=2, color='#4a4260', mark=None):
        """出一张图。

        Args:
            view: VIEWS 里的名字，或 (绕头角度, 仰角)。
            size: 边长像素。
            mode: clay 素模、toon 三渲二、layer 按图层上色、root 发根标红、id 每束一色。
            at: 画面中心，头内坐标；默认整头居中。
            span: 画面边长对应多少毫米。
            ss: 抗锯齿倍数，1 最快。
            color: 三渲二的发色，见 tones。
            mark: 额外标的点 [(坐标, 颜色)]。
        Returns:
            PIL 图像。
        """
        d = eye(*(VIEWS[view] if isinstance(view, str) else view))
        c, w0 = self.box()
        at, span = c if at is None else np.asarray(at, float), span or w0
        W = int(size * ss)
        u, v = basis(d)
        q = self.P - at
        xy = np.stack([(q @ u / span + .5) * W, (.5 - q @ v / span) * W], 1)
        dep = -(q @ d)
        # 半透明的贴图部件（睫毛、眼影）先挖掉透明处，避免整片发黑。
        tid, z = raster(xy, dep, self.F, W, W)
        tid, z = self._holes(xy, dep, tid, z, W)
        r, cc, t, b = bary(xy, self.F, tid)
        tri = self.F[t]
        mix = lambda a: (a[tri] * b[:, :, None]).sum(1)
        n = mix(self.N)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        # 正反面看三角形自己的朝向。棱上的法线是平均出来的，会稍微背过去，压回侧面，不能翻面，不然棱上会亮出一条边。
        p0, p1, p2 = (self.P[tri[:, j]] for j in range(3))
        n *= np.where((np.cross(p1 - p0, p2 - p0) * d).sum(1) < 0, -1, 1)[:, None]
        n -= d * np.minimum((n * d).sum(1), 0)[:, None]
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        pos = mix(self.P)
        part = self.part[t]
        hair = part >= 0
        sh = self._shadow(pos, n, d)
        zz = np.where(np.isinf(z), dep.max() + 60, z)
        ao = self._ao(zz, span / W)[r, cc]
        lamb = n @ (LIGHT @ np.array([u, v, d]) / np.linalg.norm(LIGHT))
        img = np.tile(PAPER, (W, W, 1))
        rgb = np.empty((len(t), 3))
        rgb[~hair] = self._skin(t[~hair], b[~hair], part[~hair], lamb[~hair], sh[~hair], ao[~hair], mode)
        if hair.any():
            m = self.mesh
            tm = tri[hair] - self.nhead
            bb = b[hair]
            get = lambda a: (a[tm] * bb[:, :, None]).sum(1) if a.ndim > 1 else (a[tm] * bb).sum(1)
            k = part[hair]
            h_n, h_l, h_s, h_a = n[hair], lamb[hair], sh[hair], ao[hair]
            uv, s, tan = get(m.UV), get(m.V), get(m.T)
            tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
            if mode == 'toon':
                rgb[hair] = self._toon(k, uv, s, tan, h_n, h_l, h_s, h_a, u, v, d, color)
            else:
                lit = np.clip(.50 + .50 * h_l, 0, 1) * (.58 + .42 * h_s) * (.35 + .65 * h_a)
                if mode == 'layer':
                    base = np.array([[int(x[i:i + 2], 16) for i in (1, 3, 5)] for x in m.colors]) / 255
                    base = base[m.L[tm[:, 0]]] * .85
                elif mode == 'id':
                    base = np.random.default_rng(3).uniform(.35, .95, (len(m.names), 3))[k]
                else:
                    base = np.tile(np.array([.70, .67, .76]), (len(k), 1))
                    if mode == 'root':
                        base = np.where((s < .10)[:, None], [.98, .72, .20], base)
                        base = np.where((s < .03)[:, None], [.95, .16, .28], base)
                rgb[hair] = base * lit[:, None] * 1.32
        img[r, cc] = rgb
        img *= (1 - self._lines(zz, tid, part, r, cc, W, span / W, mode))[:, :, None] * np.ones(3)
        out = Image.fromarray((np.clip(img, 0, 1) * 255 + .5).astype('u1'))
        if ss > 1:
            out = out.resize((size, size), Image.LANCZOS)
        if mark:
            g = ImageDraw.Draw(out)
            for p, col in mark:
                q = np.asarray(p) - at
                x, y = (q @ u / span + .5) * size, (.5 - q @ v / span) * size
                g.ellipse([x - 4, y - 4, x + 4, y + 4], outline=col, width=2)
        return out

    def labels(self, img, view, at=None, span=None):
        """在图上标出看得见的每一束的编号，说问题时好指明是哪束。

        Returns:
            看得见的束的序号，按出现面积从大到小。
        """
        d = eye(*(VIEWS[view] if isinstance(view, str) else view))
        c, w0 = self.box()
        at, span = c if at is None else np.asarray(at, float), span or w0
        w = img.width
        u, v = basis(d)
        q = self.P - at
        tid, _ = raster(np.stack([(q @ u / span + .5) * w, (.5 - q @ v / span) * w], 1), -(q @ d), self.F, w, w)
        k = np.where(tid >= 0, self.part[np.maximum(tid, 0)], -1)
        n = np.bincount(k[k >= 0], minlength=len(self.mesh.names))
        g, f, out = ImageDraw.Draw(img), font(max(12, w // 62)), []
        for i in np.argsort(-n):
            if n[i] < w * w * .0006:
                break
            y, x = np.nonzero(k == i)
            j = np.argmin((x - x.mean()) ** 2 + (y - y.mean()) ** 2)
            s = self.mesh.codes[i]
            g.text((x[j], y[j]), s, (255, 255, 255), f, anchor='mm', stroke_width=2, stroke_fill=(30, 20, 60))
            out.append(int(i))
        return out

    def _holes(self, xy, dep, tid, z, W):
        """贴图透明的地方看穿过去。最多剥三层。"""
        soft = [i for i, p in enumerate(self.head.parts) if p['tex'] is not None and (p['alpha'] != 'OPAQUE' or p['tex'][:, :, 3].min() < 128)]
        if not soft:
            return tid, z
        live = np.ones(len(self.F), bool)
        cut = np.isin(self.part, [-1 - i for i in soft])
        solid_t, solid_z = None, None
        for _ in range(2):
            r, c, t, b = bary(xy, self.F, tid)
            m = cut[t]
            if not m.any():
                break
            a = self._texel(t[m], b[m])[:, 3]
            bad = np.zeros(tid.shape, bool)
            bad[r[m][a < .5], c[m][a < .5]] = True
            if not bad.any():
                break
            if solid_t is None:
                live = ~cut
                f = np.flatnonzero(live)
                st, solid_z = raster(xy, dep, self.F[f], W, W)
                solid_t = np.where(st >= 0, f[np.maximum(st, 0)], -1)
            # 挖掉的像素换成后面的实体；没挖掉的半透明层保持原样。
            tid, z = np.where(bad, solid_t, tid), np.where(bad, solid_z, z)
        return tid, z

    def _texel(self, t, b):
        """头部件的底色，含贴图。"""
        out = np.ones((len(t), 4))
        for i, p in enumerate(self.head.parts):
            m = self.part[t] == -1 - i
            if not m.any():
                continue
            col = np.tile(p['color'], (m.sum(), 1))
            col[:, :3] = np.clip(col[:, :3], 0, 1) ** (1 / 2.2)
            if p['tex'] is not None and p['UV'] is not None:
                off = sum(len(q['P']) for q in self.head.parts[:i])
                uv = (p['UV'][self.F[t[m]] - off] * b[m][:, :, None]).sum(1) % 1
                h, w = p['tex'].shape[:2]
                col = p['tex'][np.minimum((uv[:, 1] * h).astype(int), h - 1), np.minimum((uv[:, 0] * w).astype(int), w - 1)] / 255. * [*p['color'][:3] ** (1 / 2.2), 1]
            out[m] = col
        return out

    def _skin(self, t, b, part, lamb, sh, ao, mode):
        """头的颜色。素模里也保留眼睛和眉毛，方便判断刘海落在哪。"""
        col = self._texel(t, b)[:, :3]
        plain = np.isin(part, [-1 - i for i, p in enumerate(self.head.parts) if p['tex'] is None and p['color'][:3].max() > .5])
        if mode != 'toon':
            base = np.where(plain[:, None], [.95, .89, .87], col * .8 + .12)
            return base * (np.clip(.70 + .30 * lamb, 0, 1) * (.78 + .22 * sh) * (.60 + .40 * ao))[:, None] * 1.08
        k = np.clip((np.minimum(lamb + .25, sh * 1.4 - .35) + .12) * 7, 0, 1)[:, None]
        base = np.where(plain[:, None], [.985, .90, .875], col)
        return base * (k + (1 - k) * [.86, .70, .74]) * (.82 + .18 * ao)[:, None]

    def _toon(self, k, uv, s, tan, n, lamb, sh, ao, u, v, d, color):
        """三渲二：两级明暗、顺着发流的细纹、一条断续的高光带。"""
        base = tones(color, s)
        rnd = np.random.default_rng(5).uniform(0, 1, (int(k.max()) + 1, 4))[k]
        tone = np.clip((np.minimum(lamb * .9 + .18, sh * 1.5 - .45) + .10) * 5, 0, 1)
        # 深色头发暗部压得深、亮部提一点才看得清；浅色头发暗部只能浅浅地压，不然像两种颜色。
        pale = np.clip((base @ [.3, .59, .11] - .3) / .35, 0, 1)[:, None]
        dark = base * (np.array([.50, .46, .60]) * (1 - pale) + np.array([.70, .72, .84]) * pale)
        out = dark + (base * (1.28 - .18 * pale) - dark) * tone[:, None]
        # 细纹：同一束里按横向位置生成，沿长度不变，所以永远顺着头发走。
        x = uv[:, 0] * 9 + rnd[:, 0] * 40
        i = np.floor(x)
        h = lambda q: np.modf(np.abs(np.sin(q * 127.1 + rnd[:, 1] * 311.7)) * 43758.5)[0]
        f = x - i
        f = f * f * (3 - 2 * f)
        grain = h(i) * (1 - f) + h(i + 1) * f
        fine = h(np.floor(uv[:, 0] * 31 + rnd[:, 2] * 50))
        out *= (.88 + .16 * grain + .06 * fine)[:, None]
        light = np.array([.15, .80, .55]) @ np.array([u, v, d])
        half = light / np.linalg.norm(light) + d
        half /= np.linalg.norm(half)
        th = tan @ half + (grain - .5) * .16 + (rnd[:, 3] - .5) * .10
        band = np.clip((np.sqrt(np.maximum(1 - th * th, 0)) - .972) * 60, 0, 1) * np.clip(tone + .15, 0, 1) * (n @ d > .12)
        band *= np.interp(s, [.05, .18, .70, .92], [0, 1, 1, 0])
        shine = np.clip(base * .55 + .50, 0, 1)
        out += band[:, None] * (shine - out) * (.38 + .42 * grain)[:, None]
        out *= (.50 + .50 * ao)[:, None]
        rim = np.clip(1 - n @ d, 0, 1) ** 4
        return out + rim[:, None] * np.array([.12, .11, .18]) * ao[:, None]

    def _shadow(self, pos, n, d):
        """从左上前方投一层影子，头发对头发、头发对脸都有。"""
        u, v = basis(d)
        l = LIGHT / np.linalg.norm(LIGHT) @ np.array([u, v, d])
        a, b = basis(l)
        q, x = (np.stack([p @ a, p @ b], 1) for p in (self.P, pos))
        # 影子图只铺画面里看得见的范围，放大看时影子边缘才不会发毛。
        lo, span, size = x.min(0), max(np.ptp(x, axis=0).max() * 1.01, 1.), 1100
        _, z = raster((q - lo) / span * size, -(self.P @ l), self.F, size, size)
        x = (x - lo) / span * size
        me = -(pos @ l) - 1.1 - 1.6 * (1 - np.clip(n @ l, 0, 1))
        s = np.zeros(len(pos))
        for dx, dy in ((0, 0), (1.2, .4), (-.4, 1.2), (-1.2, -.4), (.4, -1.2)):
            i = np.clip((x + [dx, dy]).astype(int), 0, size - 1)
            s += z[i[:, 1], i[:, 0]] >= me
        return s / 5

    @staticmethod
    def _ao(z, mm):
        """屏幕空间遮蔽，让束与束之间的沟变深。在低分辨率上算完再放大，省内存，放大看也没有叠影。"""
        full, k = z.shape, max(1, int(round(.42 / mm)))
        z, mm = z[k // 2::k, k // 2::k].astype(np.float32), mm * k
        occ = np.zeros_like(z)
        total = 0
        for rad, w in ((2.2, 1.), (4., .7), (7., .8), (11., .5), (16., .5)):
            for j in range(12):
                a = j * np.pi / 6 + rad
                dx, dy = int(round(np.cos(a) * rad / mm)), int(round(np.sin(a) * rad / mm))
                g = z - shift(z, dy, dx)
                occ += w * np.clip((g - .25 * rad) / rad, 0, 1) * (g < rad * 5)
                total += w
        ao = np.clip(1 - 1.75 * occ / total, 0, 1)
        return ao if k == 1 else np.clip(np.asarray(Image.fromarray(blur(ao, 1).astype(np.float32)).resize(full[::-1], Image.BICUBIC)), 0, 1)

    def _lines(self, z, tid, part, r, c, W, mm, mode):
        """勾线：前后落差大的地方，以及不同发束的交界。"""
        full = np.full((W, W), -10 ** 6)
        full[r, c] = np.where(part < 0, -1, part)
        e = np.zeros((W, W))
        step = max(1, W // 900)
        for dy, dx in ((0, step), (step, 0), (0, -step), (-step, 0)):
            q = shift(z, dy, dx)
            other = shift(full, dy, dx) != full
            e = np.maximum(e, other * np.clip(((q - z) - .5) / 2.2, 0, 1))
        return blur(e, 0) * (.62 if mode == 'toon' else .42)


def lines(head, hair, view, size=640, at=None, span=None, hide=()):
    """只看画的线：轮廓粗，厚度线细，被头挡住的淡一些。

    Returns:
        PIL 图像。
    """
    from .draw import sample
    st = Stage(head)
    d = eye(*(VIEWS[view] if isinstance(view, str) else view))
    u, v = basis(d)
    if at is None:
        q = np.vstack([st.P, *(np.asarray(k.knots()['A'])[:, :3] for _, _, k in hair.pieces())])
        lo, hi = q.min(0), q.max(0)
        at, span = (lo + hi) / 2, float((hi - lo).max()) * 1.06
    at, w = np.asarray(at, float), size * 2
    page = st.shot(view, size, 'clay', at=at, span=span, ss=1).resize((w, w)).convert('RGBA')
    q = st.P - at
    _, z = raster(np.stack([(q @ u / span + .5) * w, (.5 - q @ v / span) * w], 1), -(q @ d), st.F, w, w)
    lay = Image.new('RGBA', (w, w), (0, 0, 0, 0))
    g, todo = ImageDraw.Draw(lay), []
    for _, l, k in hair.pieces():
        if l.role in hide:
            continue
        c = tuple(int(int(l.color[j:j + 2], 16) * .78) for j in (1, 3, 5))
        for r, e in k.knots().items():
            p = sample(e, np.linspace(0, len(e) - 1, 60)) - at
            todo.append((float((p @ d).mean()), c, r, np.stack([(p @ u / span + .5) * w, (.5 - p @ v / span) * w], 1), -(p @ d)))
    for _, c, r, s, dep in sorted(todo, key=lambda q: q[0]):
        for i in range(len(s) - 1):
            x, y = np.clip(s[i].astype(int), 0, w - 1)
            hid = dep[i] > z[y, x] + 1
            g.line([tuple(s[i]), tuple(s[i + 1])], fill=(*c, 40 if hid else (150 if r == 'T' else 255)), width=2 if hid or r == 'T' else 4)
    return Image.alpha_composite(page, lay).convert('RGB').resize((size, size), Image.LANCZOS)


def sheet(images, labels, cols, path, title=None):
    """把几张图拼成一页，方便一次看全。"""
    w, h = images[0].size
    rows = -(-len(images) // cols)
    top = 44 if title else 0
    page = Image.new('RGB', (cols * w, rows * h + top), (236, 233, 240))
    g = ImageDraw.Draw(page)
    if title:
        g.text((14, 8), title, (40, 34, 52), font(24))
    for i, (im, s) in enumerate(zip(images, labels)):
        x, y = i % cols * w, i // cols * h + top
        page.paste(im, (x, y))
        g.text((x + 12, y + 8), s, (40, 34, 52), font(20))
    page.save(path, quality=92)
    return path
