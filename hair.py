# -*- coding: utf-8 -*-
"""三条线画头发。

  python hair.py head  头.glb                        看头模的坐标：几个方向铺毫米格，标出发际线
  python hair.py ref   参考.png --view 正面 --crop 0,0,470,510 --pin 235,250=0,-20 --pin 235,350=0,-90 --out 我的发型/ref
                                                     给参考图对上同一套坐标
  python hair.py look  我的发型.py                    快看一眼，有参考图就并排对着看
  python hair.py view  我的发型.py 左前 斜上          换角度细看，可加 --mode --zoom --at --hide --label
  python hair.py make  我的发型.py                    转面片，导出 HairMesh 工程、.glb、曲线、画布工程和整套图
  python hair.py leaks 我的发型.py                    看哪里露头皮
后四个命令也接受画布里改过的 .curves.json 或 .nib3d，加 --head 头.glb。

我的发型.py 里写：HEAD = '头.glb'，可选 REF = 'ref'、COLOR = '#4a4260'，以及 build(head) → Hair。路径都相对这个脚本。
"""
import argparse
import importlib.util
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(k, '2')
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
from PIL import Image

from hairkit import export, plugin, ref
from hairkit.draw import ROLES, dig, load, twist
from hairkit.head import Head
from hairkit.leaks import leaks
from hairkit.look import VIEWS, Stage, eye, lines, sheet
from hairkit.mesh import Mesh

STAGE = {}
DEEP = 6  # 扎进头皮多少毫米以上才提醒
WIDE = .5  # 外层走到一成处（最多 24 毫米），超过最宽处的几成才提醒


def open_hair(a):
    """读入发型脚本或曲线文件。

    Returns:
        (Head, Hair, 发色, {视角: 参考图})。
    """
    src = Path(a.source).resolve()
    if src.suffix != '.py':
        if not a.head:
            raise SystemExit('曲线文件要用 --head 指明头模')
        h = Head(a.head)
        return h, load(h, src), a.color or '#4a4260', ref.load(a.ref) if a.ref else {}
    spec = importlib.util.spec_from_file_location('style', src)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(src.parent))
    spec.loader.exec_module(mod)
    h = Head(a.head or (src.parent / mod.HEAD))
    r = a.ref or (src.parent / mod.REF if getattr(mod, 'REF', None) else None)
    c = getattr(mod, 'COLOR', '#4a4260')
    return h, mod.build(h), a.color or (c if isinstance(c, str) else ','.join(c)), ref.load(r) if r else {}


def to_mesh(a, head, hair, color, path=None):
    """转面片：有 HairMesh 插件就用它，没有就用自带的转法。

    Returns:
        (Mesh, 说明用了哪种)。
    """
    where = plugin.find(a.plugin)
    if not where:
        return Mesh(hair, 3.), '没找到 HairMesh 插件，用自带的转法'
    mesh, version, lost = plugin.convert(head, hair, where, path, color)
    if lost:
        print('这几束插件没转出来，先用自带的转法顶上，回去看它们的线：', '、'.join(lost[:12]))
    return mesh, f'HairMesh {version}'


def hints(head, hair):
    """列出几种看线容易漏的毛病：厚度扎进头里，发根一露头就很宽，截面在一小段里拧得很急。"""
    deep = [(d, at, f'{i + 1:02}.{l.locks.index(k) + 1:02} {k.name}') for i, l, k in hair.pieces() for d, at in [dig(head, k)] if d > DEEP]
    if deep:
        print(f'{len(deep)} 束扎进头里，抬高一点或减薄：', '、'.join(f'{n}（{at:.0%} 处，{d:.0f} 毫米）' for d, at, n in sorted(deep, reverse=True)[:10]))
    root = [(w, f'{i + 1:02}.{l.locks.index(k) + 1:02} {k.name}') for i, l, k in hair.pieces() if l.role == '外层' for w in [float(k.at(np.array([min(.1, 24 / k.length())]))[3][0] / k.w.max())] if w > WIDE]
    if root:
        print(f'{len(root)} 束外层刚露头就超过半宽，根没藏好就会像贴上去的：', '、'.join(f'{n}（{w:.0%}）' for w, n in sorted(root, reverse=True)[:10]))
    bad = [(t, at, f'{i + 1:02}.{l.locks.index(k) + 1:02} {k.name}') for i, l, k in hair.pieces() for t, at in [twist(k)] if t > 42]
    if bad:
        print('截面拧得急，看看是不是有意的：', '、'.join(f'{n}（全长 {at:.0%} 处）' for _, at, n in sorted(bad, reverse=True)[:10]))


def folder(a):
    """输出目录，默认 out/发型名。"""
    out = Path(a.out or f'out/{Path(a.source).name.split(".")[0]}')
    out.mkdir(parents=True, exist_ok=True)
    return out


def _start(head, mesh):
    STAGE.update(head=head, mesh=mesh)


def _shot(job):
    """在子进程里出一张图。"""
    view, size, mode, kw = job
    kw = dict(kw)
    return Stage(STAGE['head'], STAGE['mesh'], kw.pop('hide', ())).shot(view, size, mode, **kw)


def shots(head, mesh, jobs):
    """并行出图，最多开三个进程，八 GB 内存也够用。"""
    n = min(3, os.cpu_count() or 1, len(jobs))
    if len(jobs) < 3 or n < 2:
        _start(head, mesh)
        return [_shot(j) for j in jobs]
    with ProcessPoolExecutor(n, initializer=_start, initargs=(head, mesh)) as pool:
        return list(pool.map(_shot, jobs))


def as_view(v):
    """视角名，或「绕头角度,仰角」。"""
    if v in VIEWS:
        return v
    try:
        az, el = v.split(',')
        return float(az), float(el)
    except ValueError:
        raise SystemExit(f'没有「{v}」这个视角，可用：{"、".join(VIEWS)}，或写成 绕头角度,仰角')


def cmd_head(a):
    head = Head(a.source)
    print(head.report())
    mark = []
    for x in np.arange(-180, 180, 4.):
        el = np.linspace(-80, 80, 161)
        p = head.on(np.full(161, x), el, 1.)
        mark.append((p[np.argmin(np.abs(p[:, 1] - float(head.hairline(x))))], '#e4502e'))
    names, at, span = ['正面', '左侧', '背面', '左前', '右前', '俯视'], (0, -10), 300
    ims = [ref.grid(Stage(head).shot(v, 760, 'clay', at=ref.center(v, at if v != '俯视' else (0, 0)), span=span, mark=[m for m in mark if m[0] @ eye(*VIEWS[v]) > 0]), v, at if v != '俯视' else (0, 0), span) if v != '俯视'
           else Stage(head).shot(v, 760, 'clay', at=(0, 0, 0), span=span, mark=[m for m in mark if m[0] @ eye(*VIEWS[v]) > 0]) for v in names]
    print('坐标图:', sheet(ims, names, 3, folder(a) / '头模坐标.jpg', '毫米，原点在颅骨中心。红圈是发际线'))


def cmd_ref(a):
    if not a.view or len(a.pin or []) < 2:
        raise SystemExit('要写 --view 视角，和至少两个 --pin 像素x,像素y=横,高（或 =X,Y,Z）')
    pins = [tuple(tuple(float(n) for n in side.split(',')) for side in p.split('=')) for p in a.pin]
    crop = [int(float(v)) for v in a.crop.split(',')] if a.crop else None
    path, s = ref.pin(a.source, as_view(a.view), pins, a.out or 'ref', crop)
    print(f'{path}　每毫米 {s:.2f} 像素')


def cmd_look(a):
    head, hair, color, refs = open_hair(a)
    refs = {as_view(v): r for v, r in refs.items()}
    mesh = Mesh(hair, 4.)
    views = [as_view(v) for v in a.views] or list(refs) or ['正面', '左前', '左侧', '背面']
    mode = a.mode or 'clay'
    jobs, frames = [], []
    for v in views:
        kw = dict(ss=1, color=color)
        if v in refs:
            kw.update(at=ref.center(v, refs[v][1]), span=refs[v][2])
        jobs.append((v, 640, mode, kw))
    ims, tags = [], []
    pics = [lines(head, hair, v, 640, kw.get('at'), kw.get('span')) for v, _, _, kw in jobs] if mode == 'line' else shots(head, mesh, jobs)
    for v, im in zip(views, pics):
        if v in refs:
            pic, at, span = refs[v]
            ims += [ref.grid(pic.resize((640, 640), Image.LANCZOS), v, at, span), ref.grid(im, v, at, span)]
            tags += [f'参考 · {tag(v)}', f'画的 · {tag(v)}']
        else:
            ims.append(im), tags.append(tag(v))
    print(len(mesh.names), '束;', sheet(ims, tags, min(4, len(ims)), folder(a) / 'look.jpg'))
    hints(head, hair)


def tag(v):
    """视角写进文件名，换角度看时不会互相覆盖。"""
    return v if isinstance(v, str) else f'{v[0]:g},{v[1]:g}'


def cmd_view(a):
    head, hair, color, _ = open_hair(a)
    mesh = to_mesh(a, head, hair, color)[0] if a.mode != 'line' or a.label else None
    views = [as_view(v) for v in a.views] or ['左前']
    kw = dict(color=color)
    if a.zoom:
        kw.update(span=a.zoom, at=[float(x) for x in a.at.split(',')])
    if a.hide:
        kw.update(hide=tuple(a.hide.split(',')))
    if a.mode == 'line':
        ims = [lines(head, hair, v, 900, kw.get('at'), kw.get('span'), kw.get('hide', ())) for v in views]
    else:
        ims = shots(head, mesh, [(v, 900, a.mode or 'toon', dict(kw, ss=1.5)) for v in views])
    if a.label:
        st, seen = Stage(head, mesh, kw.get('hide', ())), []
        for v, im in zip(views, ims):
            seen += st.labels(im, v, kw.get('at'), kw.get('span'))
        for i in sorted(set(seen)):
            print(f'{mesh.codes[i]}　{mesh.names[i].split(". ", 1)[1]}')
    print(sheet(ims, [tag(v) for v in views], min(3, len(views)), folder(a) / ('_'.join(['view', *map(tag, views), a.mode or 'toon', *([f'放大{a.zoom:g}'] if a.zoom else []), *([f'藏{a.hide}'] if a.hide else [])]) + '.jpg')))


def cmd_make(a):
    t0 = time.time()
    head, hair, color, refs = open_hair(a)
    out, name = folder(a), Path(a.source).name.split('.')[0]
    mesh, how = to_mesh(a, head, hair, color, out / f'{name}.hairmesh')
    doc = hair.save(out / f'{name}.curves.json')
    export.nib3d(hair, doc, out / f'{name}.nib3d')
    export.glb(head, mesh, out / f'{name}.glb', color)
    around = ['正面', '左前', '左侧', '左后', '背面', '右后', '右侧', '右前']
    have = [r for r in ROLES if any(l.role == r and l.locks for l in hair.layers)]
    steps = [(f'只看{r}' if not i else f'加上{r}', tuple(have[i + 1:])) for i, r in enumerate(have)]
    three, four = ('正面', '左侧', '斜上'), list(dict.fromkeys([*map(as_view, refs), '左前', '正面', '左侧', '背面']))[:4]
    jobs = [(v, 620, 'clay', dict(ss=1.5)) for v in around]
    jobs += [(v, 520, 'layer', dict(ss=1.2, hide=h, at=[0, 12, 5], span=300)) for _, h in steps for v in three]
    jobs += [(v, 900, 'toon', dict(ss=1.5, color=color)) for v in four]
    ims = shots(head, mesh, jobs)
    sheet(ims[:8], around, 4, out / '素模.jpg', hair.title)
    n = 8 + 3 * len(steps)
    sheet(ims[8:n], [f'{s} · {v}' for s, _ in steps for v in three], 3, out / '拆层.jpg')
    sheet(ims[n:], [tag(v) for v in four], 2, out / '三渲二.jpg', hair.title)
    native = f'{name}.hairmesh 插件工程、' if how.startswith('HairMesh') else ''
    print(f'{how}：{len(hair.layers)} 层、{len(mesh.names)} 束，转出 {mesh.faces:,} 个面，用时 {time.time() - t0:.0f} 秒。\n{out}：{native}{name}.glb 面片、{name}.curves.json 曲线、{name}.nib3d 画布工程、素模.jpg、拆层.jpg、三渲二.jpg')
    hints(head, hair)


def cmd_leaks(a):
    head, hair, _, _ = open_hair(a)
    P, piles, total = leaks(head, Mesh(hair, 4.), a.gap)
    if not len(P):
        return print(f'头皮上 {total:,} 个点，哪个方向都看不到。')
    print(f'头皮上 {total:,} 个点，{len(P):,} 个能从外面看到。前面的更显眼：')
    for q in piles[:16]:
        print(f'  {q["zone"]} on({q["at"][0]}, {q["at"][1]}) 一带 {q["points"]} 个点，从 {q["seen_from"][0]},{q["seen_from"][1]} 看过去露着' + ('' if q['front'] else '（贴着头皮斜看才露）'))
    if len(piles) > 16:
        print(f'  还有 {len(piles) - 16} 处小的')
    vs = ['正面', '左侧', '背面', '右侧', '俯视', (180, -35)]
    ims = [Stage(head).shot(v, 520, 'clay', mark=[(p, '#e4502e') for p in P if p @ eye(*(VIEWS[v] if isinstance(v, str) else v)) > 0]) for v in vs]
    print(sheet(ims, [v if isinstance(v, str) else '后下' for v in vs], 3, folder(a) / '露头皮.jpg', '红圈是能看见的头皮'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['head', 'ref', 'look', 'view', 'make', 'leaks'])
    p.add_argument('source', help='头模、参考图、发型脚本或曲线文件')
    p.add_argument('views', nargs='*', help=f'视角：{"、".join(VIEWS)}，或 绕头角度,仰角')
    p.add_argument('--out', help='输出目录')
    p.add_argument('--head', help='头模 .glb，默认用脚本里的 HEAD')
    p.add_argument('--ref', help='对好坐标的参考图目录，默认用脚本里的 REF')
    p.add_argument('--plugin', help='HairMesh 插件的 zip 或文件夹，默认找项目里的 plugin 文件夹和 Blender 里装过的')
    p.add_argument('--color', help='发色，如 #4a4260；几个颜色用逗号隔开，从根到梢渐变')
    p.add_argument('--mode', choices=['clay', 'toon', 'line', 'layer', 'root', 'id'], help='clay 素模，line 只看线，toon 三渲二，layer 按图层上色，root 标出发根，id 每束一色')
    p.add_argument('--zoom', type=float, help='view：画面宽多少毫米')
    p.add_argument('--at', default='0,0,0', help='view：画面中心，头内坐标')
    p.add_argument('--hide', help='view：隐藏哪些层别，如 外层,碎发')
    p.add_argument('--label', action='store_true', help='view：标出每束的编号，并列出名字')
    p.add_argument('--view', help='ref：这是哪个视角')
    p.add_argument('--crop', help='ref：这个视角在图里的范围 x0,y0,x1,y1')
    p.add_argument('--pin', action='append', help='ref：像素x,像素y=横坐标,高度，或 =X,Y,Z，至少两个')
    p.add_argument('--gap', type=float, default=2.6, help='leaks：头皮取点间距，毫米')
    # 「-142,20」这样的负角度前面补个空格，免得被当成参数名。
    a = p.parse_args([f' {x}' if re.fullmatch(r'-\d[\d.,-]*', x) else x for x in sys.argv[1:]])
    globals()[f'cmd_{a.cmd}'](a)
