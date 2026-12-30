# -*- coding: utf-8 -*-
"""用 HairMesh 插件把曲线转成发片和 .hairmesh 工程。

插件的核心是纯 Python，这里直接读它的安装包，不用装 Blender。
插件本身不随项目附带：https://github.com/riel-gab/hairmesh （GPL-3.0），下载 zip 放进 plugin 文件夹即可，不用解压。
"""
import hashlib
import importlib
import json
import os
import re
import sys
import tempfile
from itertools import count
from pathlib import Path

import numpy as np

from .draw import S, sample, unit
from .mesh import Mesh, tube

CONV = dict(step=.003, dev=.3, straighten=.9, loopOrient=.8, tipMode='point', relax=0, mergeTrunks=False, mergeDist=None, proxy=True)


def find(path=None):
    """找插件：先看指定的位置，再看项目的 plugin 文件夹，最后看 Blender 里装过的。

    Returns:
        插件 zip 或文件夹，没有就是 None。
    """
    if path:
        spots = [Path(path)]
    else:
        here = Path(__file__).resolve().parents[1] / 'plugin'
        spots = sorted(here.glob('hairmesh*.zip'), reverse=True) + [here / 'hairmesh']
        for r in (os.environ.get('APPDATA', ''), Path.home() / 'Library/Application Support', Path.home() / '.config'):
            for b in ('Blender Foundation/Blender', 'Blender', 'blender'):
                spots += sorted(Path(r, b).glob('*/extensions/*/hairmesh'), reverse=True) if r else []
    for p in spots:
        if p.suffix == '.zip' and p.is_file() or (p / 'core' / 'hairmesh_io.py').is_file():
            return p.resolve()
    if path:
        raise SystemExit(f'{path} 不是 HairMesh 插件的 zip 或文件夹')
    return None


def core(where):
    """载入插件的核心模块，和版本号。"""
    if str(where) not in sys.path:
        sys.path.insert(0, str(where))
    mods = [importlib.import_module(f'core.{m}') for m in ('hairmesh_io', 'scene', 'rows', 'convert')]
    if where.suffix == '.zip':
        from zipfile import ZipFile
        text = ZipFile(where).read('blender_manifest.toml').decode('utf8')
    else:
        text = (where / 'blender_manifest.toml').read_text('utf8')
    return mods, re.search(r'^version = "(.+?)"', text, re.M)[1]


def add_lock(data, group, lock, center, ids, label, inner):
    """把一束写成 HairMesh 的三条曲线和正、侧、背三个面。

    Args:
        data: 工程字典。
        group: 所在图层。
        lock: Lock。
        center: 颅骨中心，毫米。
        ids: 全工程共用的编号。
        label: 编号和名字。
        inner: 是不是里层。里层拱得低，免得顶破外层。
    """
    c = np.tile(center, 3)
    lines = {r: (np.asarray(e, float) + c) / 1000 for r, e in lock.knots().items()}
    a, b, t = (lines[r][:, :3] for r in 'ABT')
    width = np.linalg.norm(a - b, axis=1)
    near = 'A' if np.linalg.norm(t - a) < np.linalg.norm(t - b) else 'B'
    tips, curves, common = {}, {}, dict(parent=group['id'], visible=lock.visible)
    for role in 'ABT':
        curves[role] = cid = next(ids)
        curve = dict(id=cid, type='curve', name=f'{label} · {role}', anchors=[], ovr=[], fair=0, **common)
        for j, knot in enumerate(lines[role]):
            pos, left, right = knot.reshape(3, 3)
            # 三条线在梢上重合时共用一个锚点，改一处三条一起动，手柄仍各存各的。
            last, key = j == len(lines[role]) - 1, tuple(pos.round(7))
            if last and key in tips:
                uid = tips[key]
            else:
                uid = next(ids)
                data['anchors'].append(dict(id=uid, p=pos.round(7).tolist(), s=1))
                if last:
                    tips[key] = uid
            curve['anchors'].append(uid)
            curve['ovr'].append([uid, {'in': (left - pos).round(7).tolist(), 'out': (right - pos).round(7).tolist()}])
        group['children'].append(cid)
        data['items'].append(curve)
    core_ = width > width.max() * .45
    ratio = float(np.median(np.linalg.norm(np.cross((b - a)[core_], (t - a)[core_]), axis=1) / width[core_] ** 2))
    front = .092 if inner else float(np.clip(.226 - .25 * ratio, .16, .22))
    for pair in ('AB', 'BT', 'TA'):
        if pair == 'AB':
            name, segs, bulge = '正', 6, front
        elif near in pair:
            name, segs, bulge = '侧', 2, .095 if inner else .138
        else:
            name, segs, bulge = '背', 4, -.03
        fid = next(ids)
        data['items'].append(dict(id=fid, type='surface', name=f'{label} · {name}', **common, a=curves[pair[0]], b=curves[pair[1]],
                                  p=dict(segs=segs, bulge=bulge, flip=False, b2on=False)))
        group['children'].append(fid)


def head_obj(head):
    """头模写成 OBJ 文本，嵌进工程，打开就能对着头改。"""
    rows, base = [], 1
    for i, p in enumerate(head.parts):
        rows.append(f'usemtl {p["name"] or i}'.replace('\n', ' '))
        rows += ['v %.5f %.5f %.5f' % tuple(v) for v in (p['P'] + head.center) / 1000]
        rows += ['f %d %d %d' % tuple(f) for f in p['F'] + base]
        base += len(p['P'])
    return '\n'.join(rows)


def project_data(head, hair, color='#40394f'):
    """整头曲线写成 HairMesh 工程字典。图层就是插件里的组，束名带「第几层.第几束」。"""
    data = dict(app='anime-hair-modeler', version=1, roots=[], anchors=[], items=[], settings=CONV)
    ids = count(1)
    data['head'] = dict(id=next(ids), name=head.path.stem, visible=True, showWire=False, src=dict(ext='obj', text=head_obj(head)))
    dark = '#' + ''.join(f'{int(int(color[i:i + 2], 16) * .8):02x}' for i in (1, 3, 5))
    for i, layer in enumerate(hair.layers, 1):
        inner = layer.role == '里层'
        g = dict(id=next(ids), type='group', name=f'{layer.role} · {layer.name}', parent=None, visible=True, children=[],
                 color=dark if inner else color, expanded=False, guides='auto', conv=dict(CONV))
        data['items'].append(g)
        data['roots'].append(g['id'])
        for j, k in enumerate(layer.locks, 1):
            add_lock(data, g, k, head.center, ids, f'{i:02}.{j:02} {k.name}', inner)
    return data


def crease(P, F, angle=60.):
    """把锐边上的点拆开。插件的正面和侧面在棱上共用一个点，两边法线差一百多度，平均出来会忽左忽右，棱上发毛。

    Returns:
        (拆开后的点, 三角形)，每个面片内部仍然是连着的。
    """
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n = unit(n)
    root = np.arange(3 * len(F))

    def top(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    # 角 = 三角形的一个顶点。两个三角形隔着一条不锐的边，就把边两头的角并到一起。
    edges = {}
    lim = np.cos(np.radians(angle))
    for i, f in enumerate(F.tolist()):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            p, q = (a, b) if f[a] < f[b] else (b, a)
            j = edges.setdefault((f[p], f[q]), (i, p, q))
            if j[0] != i and n[i] @ n[j[0]] > lim:
                root[top(3 * i + p)] = top(3 * j[0] + j[1])
                root[top(3 * i + q)] = top(3 * j[0] + j[2])
    _, first, new = np.unique([top(i) for i in range(len(root))], return_index=True, return_inverse=True)
    return P[F.ravel()[first]], new.reshape(-1, 3)


def dress(P, lock):
    """给插件转出来的顶点补上沿长度的位置、走向和横向位置，出图和 UV 要用。"""
    e = lock.knots()
    g = np.linspace(0, 1, 240)
    u = g * (len(e['A']) - 1)
    a, b, t = (sample(e[r], u) for r in 'ABT')
    mid = (a + b + t) / 3
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]
    i = np.argmin(((P[:, None] - mid[None]) ** 2).sum(-1), 1)
    span = b - a
    x = ((P - a[i]) * span[i]).sum(1) / np.maximum((span[i] ** 2).sum(1), 1e-6)
    v = s[i] / s[-1]
    return np.stack([np.clip(x, 0, 1), v], 1), unit(np.gradient(mid, axis=0))[i], v


NAMES = ('P', 'F', 'UV', 'T', 'V')


def keep(path, built, version, lost):
    """把转好的发片存进临时文件夹，同一份线换角度看时不用再转。"""
    path.parent.mkdir(exist_ok=True)
    for old in sorted(path.parent.glob('*.npz'), key=lambda p: p.stat().st_mtime)[:-5]:
        old.unlink(missing_ok=True)
    np.savez(path, **{n: np.concatenate([b[i] for b in built]) for i, n in enumerate(NAMES)}, size=[(len(b[0]), len(b[1]), b[6] or 0) for b in built], note=[version, *lost])


def recall(path):
    """读回 keep 存的发片。"""
    with np.load(path) as z:
        d, size, note = {n: z[n] for n in NAMES}, z['size'], z['note'].tolist()
    v, f = (np.r_[0, np.cumsum(size[:, i])] for i in (0, 1))
    cut = lambda n, i: d[n][slice(*(f if n == 'F' else v)[i:i + 2])]
    return [(*(cut(n, i) for n in NAMES), np.zeros(size[i, 0], int), int(size[i, 2]) or None) for i in range(len(size))], note[0], note[1:]


def convert(head, hair, where, path=None, color='#4a4260', step=3.):
    """用插件转整头头发。

    Args:
        where: find() 找到的插件。
        path: 要存的 .hairmesh，不给就不存。
        step: 个别束插件转不出来时，用自带转法的格长。
    Returns:
        (Mesh, 插件版本, 插件没转出来的束名)。
    """
    data = project_data(head, hair, color.split(',')[0].strip())
    key = hashlib.sha1(json.dumps([str(where), where.stat().st_mtime, data, Path(__file__).stat().st_mtime]).encode()).hexdigest()[:20]
    cache = Path(tempfile.gettempdir(), 'three-line-hair', f'{key}.npz')
    if cache.exists() and not path:
        built, version, lost = recall(cache)
        return Mesh(hair, step, built), version, lost
    (IO, SC, RW, CV), version = core(where)
    P = IO.project_from_dict(data, name=hair.title)
    if path:
        IO.write_project(str(path), P)
    SC.settle(P)
    table = RW.buildRowTables(P).T
    made = {g[0].name.split(' ')[0]: g for g in CV.lockGroups(P, list(P.surfaces()))}
    built, lost = [], []
    for i, l in enumerate(hair.layers, 1):
        for j, k in enumerate(l.locks, 1):
            code = f'{i:02}.{j:02}'
            try:
                d = CV.buildGroupMesh(P, made[code], table)
                q = np.array([p if isinstance(p, (list, tuple)) else p.toArray() for p in d.pos], float) * 1000 - head.center
                f = np.array([(f[0], f[n], f[n + 1]) for f in d.faces for n in range(1, len(f) - 1)])
                if not np.isfinite(q).all():
                    raise ValueError('坐标不对')
                if np.einsum('ij,ij->', q[f[:, 0]] - q.mean(0), np.cross(q[f[:, 1]] - q.mean(0), q[f[:, 2]] - q.mean(0))) < 0:
                    f = f[:, ::-1]
                q, f = crease(q, f)
                uv, flow, v = dress(q, k)
                built.append((q, f, uv, flow, v, np.zeros(len(q), int), len(d.faces)))
            except (KeyError, IndexError, ValueError) as e:
                lost.append(f'{code} {k.name}（{e}）')
                built.append((*tube(k.knots(), k.thick, l.role, step), None))
    keep(cache, built, version, lost)
    return Mesh(hair, step, built), version, lost
