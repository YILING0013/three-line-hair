# -*- coding: utf-8 -*-
"""导出：带头模的画布工程 .nib3d，和任何三维软件都能打开的 .glb。"""
import base64
import json
import struct
from pathlib import Path

import numpy as np


def nib3d(hair, doc, path):
    """把曲线和头模存进一个画布工程，双击画布后用 Ctrl+O 打开。"""
    raw = hair.head.path.read_bytes()
    doc = dict(doc, model=dict(name=hair.head.path.name, dataUrl='data:model/gltf-binary;base64,' + base64.b64encode(raw).decode()))
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, separators=(',', ':')), 'utf8')


def glb(head, mesh, path, color='#4a4260'):
    """把面片写成 GLB，一个图层一个物体，坐标和头模一致，带 UV 和法线。

    Args:
        head: Head，用来还原世界坐标。
        mesh: Mesh。
        path: 输出文件。
        color: 发色。几个颜色时写成顶点色。
    """
    from .look import tones
    fade = ',' in color
    blob, views, accs, meshes, nodes = bytearray(), [], [], [], []

    def put(a, kind, comp, target, bounds=False):
        while len(blob) % 4:
            blob.append(0)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=target))
        blob.extend(a.tobytes())
        acc = dict(bufferView=len(views) - 1, componentType=comp, count=a.size if kind == 'SCALAR' else len(a), type=kind)
        if bounds:
            acc.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        accs.append(acc)
        return len(accs) - 1

    for i, name in enumerate(mesh.layer_names):
        f = mesh.F[mesh.L[mesh.F[:, 0]] == i]
        if not len(f):
            continue
        ids, inv = np.unique(f, return_inverse=True)
        at = dict(POSITION=put(((mesh.P[ids] + head.center) / 1000).astype('<f4'), 'VEC3', 5126, 34962, True),
                  NORMAL=put(mesh.N[ids].astype('<f4'), 'VEC3', 5126, 34962),
                  TEXCOORD_0=put(mesh.UV[ids].astype('<f4'), 'VEC2', 5126, 34962))
        if fade:
            at['COLOR_0'] = put((tones(color, mesh.V[ids]) ** 2.2).astype('<f4'), 'VEC3', 5126, 34962)
        meshes.append(dict(name=name, primitives=[dict(attributes=at, indices=put(inv.reshape(-1).astype('<u4'), 'SCALAR', 5125, 34963), material=0)]))
        nodes.append(dict(name=name, mesh=len(meshes) - 1))
    rgb = [1, 1, 1] if fade else (tones(color, np.zeros(1))[0] ** 2.2).tolist()
    js = dict(asset=dict(version='2.0', generator='three-line-hair'), scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=meshes,
              materials=[dict(name='头发', pbrMetallicRoughness=dict(baseColorFactor=[*rgb, 1], metallicFactor=0, roughnessFactor=.5), doubleSided=False)],
              buffers=[dict(byteLength=len(blob))], bufferViews=views, accessors=accs)
    head_ = json.dumps(js, ensure_ascii=False, separators=(',', ':')).encode()
    head_ += b' ' * (-len(head_) % 4)
    blob += b'\0' * (-len(blob) % 4)
    Path(path).write_bytes(struct.pack('<III', 0x46546C67, 2, 28 + len(head_) + len(blob)) + struct.pack('<II', len(head_), 0x4E4F534A) + head_ + struct.pack('<II', len(blob), 0x004E4942) + blob)
