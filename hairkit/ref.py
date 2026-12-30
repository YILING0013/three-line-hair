# -*- coding: utf-8 -*-
"""给参考图对上头模的坐标：铺一张毫米格，看着图就能读出每束头发该画在哪。"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .look import VIEWS, eye, font
from .raster import basis

AXES = {'X': np.array([1., 0, 0]), 'Z': np.array([0, 0, 1.])}


def across(view):
    """某个视角里，画面往右对应哪根轴。

    Returns:
        (轴名, 正负号)。斜角度没有对应的轴，返回 ('横', 1)。
    """
    u = basis(eye(*(VIEWS[view] if isinstance(view, str) else view)))[0]
    for name, a in AXES.items():
        if abs(u @ a) > .99:
            return name, 1. if u @ a > 0 else -1.
    return '横', 1.


def grid(img, view, at, span, step=20):
    """在图上铺毫米格，线上标头内坐标。

    Args:
        img: 方图。
        view: 视角。
        at: 画面中心（往右多少毫米，高多少毫米）。
        span: 画面边长对应多少毫米。
        step: 格距，毫米。
    Returns:
        铺好格子的新图。
    """
    name, sign = across(view)
    img = img.convert('RGB')
    w = img.width
    lay = Image.new('RGBA', img.size, (0, 0, 0, 0))
    g = ImageDraw.Draw(lay)
    f = font(max(11, w // 60))
    for k in range(int(np.ceil((at[0] - span / 2) / step)), int((at[0] + span / 2) // step) + 1):
        x = (k * step - at[0]) / span * w + w / 2
        g.line([(x, 0), (x, w)], fill=(20, 90, 200, 190 if k == 0 else 70), width=1)
        if k % 2 == 0:
            g.text((x + 2, w - f.size - 5 if hasattr(f, 'size') else w - 16), f'{name}{int(k * step * sign)}', (10, 60, 170, 255), f)
    for k in range(int(np.ceil((at[1] - span / 2) / step)), int((at[1] + span / 2) // step) + 1):
        y = w / 2 - (k * step - at[1]) / span * w
        g.line([(0, y), (w, y)], fill=(200, 60, 40, 190 if k == 0 else 70), width=1)
        if k % 2 == 0:
            g.text((3, y + 1), f'Y{k * step}', (170, 40, 20, 255), f)
    return Image.alpha_composite(img.convert('RGBA'), lay).convert('RGB')


def pin(image, view, pins, folder, crop=None, size=1000):
    """用两三个对应点，把参考图的一个视角对到头内坐标。

    Args:
        image: 参考图路径。
        view: 这个视角的名字，见 VIEWS，或 (绕头角度, 仰角)。脸朝画面左边的侧面是「左侧」，朝右是「右侧」。
        pins: [((像素 x, 像素 y), 位置), …]，至少两个，上下离得越远越准。位置写图上的 (横坐标, 高度)，或空间点 (X, Y, Z)。
        folder: 存放目录，发型脚本里用 REF 指过来。
        crop: 这个视角在参考图里的范围 (x0, y0, x1, y1)，默认整张。
        size: 输出边长。
    Returns:
        (带格子的图的路径, 每毫米几个像素)。
    """
    src = Image.open(image).convert('RGB')
    x0, y0, x1, y1 = crop or (0, 0, *src.size)
    sign, (u, v) = across(view)[1], basis(eye(*(VIEWS[view] if isinstance(view, str) else view)))
    A, b = [], []
    for (px, py), q in pins:
        # 空间点先投到这个视角的画面上。
        h, y = q if len(q) == 2 else (np.array(q) @ u * sign, np.array(q) @ v)
        A += [[h * sign, 1, 0], [-y, 0, 1]]
        b += [px, py]
    s, ox, oy = np.linalg.lstsq(np.array(A, float), np.array(b, float), rcond=None)[0]
    if s <= 0:
        raise ValueError('对应点方向反了，检查像素和毫米有没有写颠倒')
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    page = Image.new('RGB', (side, side), (236, 233, 240))
    page.paste(src.crop((x0, y0, x1, y1)), (int(side / 2 - (x1 - x0) / 2), int(side / 2 - (y1 - y0) / 2)))
    page = page.resize((size, size), Image.LANCZOS)
    at, span = ((cx - ox) / s, (oy - cy) / s), side / s
    folder, tag = Path(folder), view if isinstance(view, str) else '{:g},{:g}'.format(*view)
    folder.mkdir(parents=True, exist_ok=True)
    page.save(folder / f'{tag}.png')
    grid(page, view, at, span).save(folder / f'{tag}_坐标.jpg', quality=93)
    f = folder / 'refs.json'
    all_ = json.loads(f.read_text('utf8')) if f.exists() else {}
    all_[tag] = dict(at=[round(float(v), 2) for v in at], span=round(float(span), 2))
    f.write_text(json.dumps(all_, ensure_ascii=False, indent=1), 'utf8')
    return folder / f'{tag}_坐标.jpg', float(s)


def load(folder):
    """读回对好的参考图。

    Returns:
        {视角: (图, 画面中心, 边长毫米)}，没有就是空的。
    """
    f = Path(folder) / 'refs.json'
    if not f.exists():
        return {}
    return {v: (Image.open(f.with_name(f'{v}.png')), r['at'], r['span']) for v, r in json.loads(f.read_text('utf8')).items()}


def center(view, at):
    """把画面中心换成空间点，交给出图用，两张图就完全对齐。"""
    u, v = basis(eye(*(VIEWS[view] if isinstance(view, str) else view)))
    return u * at[0] + v * at[1]
