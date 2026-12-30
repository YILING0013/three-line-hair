import { createEdge } from './engine.js';

const format = 'nibelle-space-1';
const colors = ['#beabff', '#7ed9c9', '#ffc188', '#9bcaff', '#f99eb8', '#e6dc94'];
export const names = { A: '边线 A', B: '边线 B', T: '厚度边' };

/**
 * 建立一片，空边在下笔时创建。
 * Args: index 是显示序号。
 * Returns: 可编辑的空片。
 */
export function newPiece(index) {
  return { id: crypto.randomUUID(), name: '片 ' + String(index).padStart(2, '0'), edges: [] };
}

/**
 * 建立有一个待绘片的图层。
 * Args: index 是显示序号。
 * Returns: 新图层。
 */
export function newLayer(index) {
  return {
    id: crypto.randomUUID(), name: '图层 ' + index, visible: true, locked: false,
    color: colors[(index - 1) % colors.length], pieces: [newPiece(1)]
  };
}

/**
 * 新建独立的空间工程。
 * Args: 无。
 * Returns: 无参考模型、包含空图层的工程。
 */
export function blank() {
  return { format, title: '未命名工程', model: null, layers: [newLayer(1)] };
}

/**
 * 检查工程及曲线坐标，在替换画布前排除错误数据。
 * Args: source 是解析后的工程或曲线数据，append 标记是否追加到现有图层。
 * Returns: 与来源对象相互独立的工程。
 */
export function readProject(source, append = false) {
  if (source?.format !== format || !Array.isArray(source.layers) || typeof source.title !== 'string') {
    throw new Error('请选择 Nibelle 空间工程或导出的曲线文件');
  }
  const model = source.model;
  if (model !== null && (typeof model?.name !== 'string' || typeof model?.dataUrl !== 'string')) {
    throw new Error('工程中的模型数据不完整');
  }
  const ids = new Set();
  /**
   * 保持层级标识唯一，合并图层时重建标识以允许重复导入。
   * Args: id 是文件中的原始标识。
   * Returns: 有效标识。
   */
  function key(id) {
    if (append) return crypto.randomUUID();
    if (typeof id !== 'string' || !id || ids.has(id)) throw new Error('工程内有缺失或重复的标识');
    ids.add(id);
    return id;
  }
  const layers = source.layers.map(layer => {
    if (!Array.isArray(layer?.pieces) || typeof layer.name !== 'string' || !/^#[0-9a-f]{6}$/i.test(layer.color)) {
      throw new Error('图层名称、颜色或分片数据无效');
    }
    const pieces = layer.pieces.map(piece => {
      if (!Array.isArray(piece?.edges) || typeof piece.name !== 'string') throw new Error('分片数据不完整');
      if (new Set(piece.edges.map(e => e.role)).size !== piece.edges.length) throw new Error(piece.name + ' 含有重复的边线角色');
      const edges = piece.edges.map(e => createEdge(e.role, structuredClone(e.knots), key(e.id)));
      return { id: key(piece.id), name: piece.name, visible: piece.visible !== false, locked: !!piece.locked, edges };
    });
    return { id: key(layer.id), name: layer.name, color: layer.color, visible: layer.visible !== false, locked: !!layer.locked, pieces };
  });
  return { format, title: source.title, model, layers };
}

/**
 * 将网格文件编码到工程内，重开工程无需原文件。
 * Args: file 是用户本地选择或拖放的文件。
 * Returns: 文件名和数据地址。
 */
export async function readModel(file) {
  if (!/\.(obj|glb)$/i.test(file.name)) throw new Error('请选择 GLB 或 OBJ 文件');
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
  return { name: file.name, dataUrl };
}

/**
 * 下载独立工程，或去除参考网格与相机后下载纯曲线。
 * Args: state 为工作区，camera 为当前相机，curves 为是否只导出曲线。
 * Returns: 下载文件名。
 */
export function download(state, camera, curves) {
  const data = curves ? { ...state.project, model: null } : { ...state.project, camera, width: state.width, grid: state.grid };
  const file = document.createElement('a');
  file.download = data.title.replace(/[\\/:*?"<>|]/g, '_') + (curves ? '.curves.json' : '.nib3d');
  file.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }));
  file.click();
  setTimeout(() => URL.revokeObjectURL(file.href), 30000);
  return file.download;
}
