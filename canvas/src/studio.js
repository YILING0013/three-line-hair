import { Vector3 } from 'three';
import { createEngine, defaultWidth } from './engine.js';
import { icon } from './icons.js';
import { names, blank, newLayer, newPiece, readProject, readModel, download } from './project.js';

const $ = id => document.getElementById(id);
const all = selector => document.querySelectorAll(selector);
for (const node of all('[data-icon]')) node.outerHTML = icon(node.dataset.icon);
for (const button of all('button[title]')) button.setAttribute('aria-label', button.title.split(' (')[0]);

const state = {
  project: blank(), layerId: null, pieceId: null, edgeId: null, role: 'A', selection: 'piece',
  mode: 'draw', surface: 'plane', width: defaultWidth, smoothing: 50, offset: .25, depth: 0,
  xray: false, grid: true, modelVisible: true, wireframe: false, thickness: true
};
let revision = 0, saved = 0, sequence = 0;
let triangleCount = 0, timer, busy = false, welcome = true;
let placeholderId = null;
const undo = [], redo = [], expanded = new Set();
const compact = matchMedia('(max-width: 740px)');

/**
 * 给出不遮挡画笔的短时反馈。
 * Args: message 是消息内容。
 * Returns: 无。
 */
function notify(message) {
  clearTimeout(timer);
  $('notice').textContent = message;
  $('notice').hidden = false;
  timer = setTimeout(() => $('notice').hidden = true, 3100);
}

/**
 * 投影相机方向到角落坐标轴，按深度绘制以保持正负方向可分辨。
 * Args: view 为引擎发出的相机参数。
 * Returns: 无。
 */
function onView(view) {
  $('zoom').textContent = Math.round(view.zoom * 100) + '%';
  const forward = new Vector3().fromArray(view.position).sub(new Vector3().fromArray(view.target)).normalize();
  const right = new Vector3().fromArray(view.up).cross(forward).normalize();
  const up = forward.clone().cross(right);
  const axes = [
    ['x','X','#fa9b9e','right','left'], ['y','Y','#a3dbab','top','bottom'], ['z','Z','#96baff','front','back']
  ];
  const points = [];
  let viewName = '自由视角';
  for (const [axis, label, color, pos, neg] of axes) {
    for (const sign of [-1, 1]) {
      const x = right[axis] * sign * 31, y = -up[axis] * sign * 31, z = forward[axis] * sign;
      const direction = sign > 0 ? pos : neg;
      const name = document.querySelector('#angles [data-view="' + direction + '"]').textContent.slice(0, 3);
      if (z > .99999) viewName = name;
      const dot = sign > 0 ? `<circle r="9.5" fill="${color}"/><text y="3.7">${label}</text>` :
        `<circle r="5" fill="#393942" stroke="${color}" stroke-width="1.5"/>`;
      points.push({z, line: `<path d="M0 0L${x} ${y}" stroke="${color}" stroke-opacity="${sign > 0 ? .82 : .4}" stroke-width="1.8"/>`,
        mark: `<g data-view="${direction}" transform="translate(${x} ${y})"><title>${name}</title>${dot}</g>`});
    }
  }
  points.sort((a,b) => a.z - b.z);
  $('compass').innerHTML = points.map(p => p.line).join('') + points.map(p => p.mark).join('');
  $('views').querySelector('span').textContent = viewName;
}

/**
 * 找到当前层级及所选边的实体，删除时使用 selection 区分层级。
 * Args: 无。
 * Returns: 当前图层、片和边。
 */
function current() {
  const layer = state.project.layers.find(l => l.id === state.layerId);
  const piece = layer?.pieces.find(p => p.id === state.pieceId);
  return { layer, piece, edge: piece?.edges.find(e => e.id === state.edgeId) };
}

/**
 * 设置选中项，优先选择尚未画过的角色。
 * Args: layer、piece 为图层和片，role 指定边，selection 为当前层级。
 * Returns: 无。
 */
function choose(layer, piece = layer?.pieces[0], role, selection = 'piece') {
  state.layerId = layer?.id;
  state.pieceId = piece?.id;
  const next = Object.keys(names).find(r => !piece?.edges.some(e => e.role === r));
  state.role = role ?? next ?? 'A';
  if (role === 'T') state.thickness = true;
  state.edgeId = role ? piece?.edges.find(e => e.role === role)?.id : null;
  state.selection = piece ? selection : 'layer';
  if (role || state.mode !== 'orbit') state.mode = state.edgeId || !next ? 'edit' : 'draw';
}

/**
 * 记录编辑前的图层和选区，历史共用只读的模型原始文件。
 * Args: 无。
 * Returns: 可还原的工程状态。
 */
function snapshot() {
  const { project, layerId, pieceId, edgeId, role, selection, mode, surface, modelVisible } = state;
  const copy = { ...project, layers: structuredClone(project.layers) };
  return { revision, state: { project: copy, layerId, pieceId, edgeId, role, selection, mode, surface, modelVisible } };
}

/**
 * 在一次可撤销修改前保留工程，清空失效的重做记录。
 * Args: layerChange 表示这次编辑是否会改动图层。
 * Returns: 无。
 */
function remember(layerChange = true) {
  if (layerChange) placeholderId = null;
  undo.push(snapshot());
  if (undo.length > 60) undo.shift();
  redo.length = 0;
  revision = ++sequence;
}

/**
 * 重建图层树的行。用户输入的名称只写入文本节点。
 * Args: kind 为行类型，layer、piece、role 描述对象，label、count 为显示文字。
 * Returns: 可插入图层树的元素。
 */
function makeRow(kind, layer, piece, role, label, count) {
  const row = document.createElement('div');
  const entity = piece ?? layer;
  const isEdge = kind === 'edge';
  row.className = 'row ' + kind;
  row.dataset.layer = layer.id;
  if (piece) row.dataset.piece = piece.id;
  if (role) row.dataset.edge = role;
  row.style.setProperty('--ink', layer.color);
  const active = layer.id === state.layerId && state.selection === kind &&
    (!piece || state.pieceId === piece.id) && (!role || role === state.role);
  row.classList.toggle('active', active);
  row.classList.toggle('dim', !layer.visible || piece?.visible === false || (role === 'T' && !state.thickness));
  row.classList.toggle('empty', isEdge && !count);
  row.classList.toggle('last', role === 'T');
  const toggle = expanded.has(entity.id) ? 'down' : 'right';
  const visible = entity.visible !== false;
  const lock = entity.locked ? 'lock' : 'unlock';
  const lockText = entity.locked ? '解锁' : '锁定';
  const eyeText = visible ? '隐藏' : '显示';
  row.innerHTML = (isEdge ? icon('curve') :
    `<button class="toggle" data-act="toggle" title="展开或收起">${icon(toggle)}</button>` +
    (piece ? icon('piece') : '<span class="swatch"></span>')) +
    '<span class="name"></span><span class="counter"></span>' +
    (isEdge ? '' : `<button data-act="${lock}" title="${lockText}" aria-label="${lockText}">${icon(lock)}</button>
     <button data-act="eye" title="${eyeText}" aria-label="${eyeText}">${icon(visible ? 'eye' : 'hidden')}</button>`);
  row.querySelector('.name').textContent = label;
  row.querySelector('.counter').textContent = isEdge ? (count ? count + ' 点' : '待绘') : count;
  row.title = label;
  return row;
}

/**
 * 同步图层树、工具和状态栏，必要时滚动到选中项。
 * Args: reveal 表示展开并显示当前选择。
 * Returns: 无。
 */
function render(reveal = false) {
  const { layer, piece, edge } = current();
  const dense = state.project.layers.length >= 8;
  $('panel').classList.toggle('dense', dense);
  if (reveal) {
    // 大工程切换选区时收起上一个分支。仍可以通过展开按钮并排检查多层。
    if (dense) expanded.clear();
    expanded.add(state.layerId);
    if (state.selection !== 'layer') expanded.add(state.pieceId);
    if (state.mode === 'edit' && edge?.role === 'T') state.thickness = true;
  }
  const rows = document.createDocumentFragment();
  let pieces = 0, complete = 0, lines = 0;
  for (const l of state.project.layers) {
    rows.append(makeRow('layer', l, null, null, l.name, l.pieces.length));
    for (const p of l.pieces) {
      pieces++;
      lines += p.edges.length;
      if (p.edges.length === 3) complete++;
      if (!expanded.has(l.id)) continue;
      rows.append(makeRow('piece', l, p, null, p.name, p.edges.length + '/3'));
      if (!expanded.has(p.id)) continue;
      for (const [role, label] of Object.entries(names)) {
        rows.append(makeRow('edge', l, p, role, label, p.edges.find(e => e.role === role)?.knots.length));
      }
    }
  }
  $('tree').replaceChildren(rows);
  if (reveal) $('tree').querySelector('.active')?.scrollIntoView({block: 'nearest'});
  $('layerCount').textContent = state.project.layers.length;
  $('totals').textContent = `${pieces} 片　${lines} 条边`;
  $('totals').title = `${complete} 片已画齐三条边`;
  $('projectName').querySelector('span').textContent = state.project.title;
  $('projectName').querySelector('b').hidden = revision === saved;
  document.title = state.project.title + ' · Nibelle 空间画布';
  $('undo').disabled = !undo.length;
  $('redo').disabled = !redo.length;
  $('welcome').hidden = !welcome || !!state.project.model || lines > 0;
  $('removeModel').disabled = !state.project.model;
  $('modelLabel').querySelector('span').textContent = state.project.model?.name ?? '导入模型';
  $('modelLabel').title = state.project.model ? state.project.model.name + ' · ' + triangleCount.toLocaleString() + ' 个三角面，点击更换' : '导入参考模型';
  $('addPiece').disabled = !layer || layer.locked;
  $('layerColor').disabled = !layer || layer.locked;
  $('layerColor').value = layer?.color ?? '#ffffff';
  $('colorLabel').querySelector('span').textContent = layer?.color.toUpperCase() ?? '';
  $('colorLabel').classList.toggle('disabled', $('layerColor').disabled);
  const isLayer = state.selection === 'layer';
  const blocked = !layer || layer.locked || (!isLayer && (!piece || piece.locked));
  $('rename').disabled = !!blocked;
  $('remove').disabled = !!blocked || (state.selection === 'edge' && !edge);
  $('remove').title = '删除' + (isLayer ? '图层' : state.selection === 'piece' ? '片' : names[state.role]) + ' (Delete)';
  for (const button of all('[data-mode]')) button.setAttribute('aria-pressed', button.dataset.mode === state.mode);
  for (const button of all('[data-switch]')) {
    const key = button.dataset.switch;
    button.setAttribute('aria-pressed', state[key]);
    button.disabled = !state.project.model && ['modelVisible', 'wireframe'].includes(key);
  }
  for (const button of all('[data-role]')) {
    const role = button.dataset.role;
    button.disabled = !piece;
    const exists = piece?.edges.some(e => e.role === role);
    button.classList.toggle('completed', !!exists);
    button.setAttribute('aria-pressed', role === state.role && !!piece);
    button.title = (exists ? '编辑' : '绘制') + names[role] + ' (' + role + ')';
  }
  for (const button of all('[data-surface]')) {
    button.disabled = button.dataset.surface !== 'plane' && !state.project.model;
    button.setAttribute('aria-pressed', state.surface === button.dataset.surface);
  }
  $('depthRow').hidden = state.surface !== 'plane';
  $('offsetRow').hidden = state.surface === 'plane';
  syncNumbers();
  const editing = state.mode === 'edit';
  $('context').textContent = state.mode === 'orbit' ? '旋转视角' :
    (editing ? '编辑' : '矢量笔') + (piece ? '　' + piece.name + (edge || !editing ? ' / ' + names[state.role] : '') : '');
  $('hint').textContent = state.mode === 'orbit' ? '拖动旋转视角' :
    editing ? (edge ? '拖动锚点或手柄 · Ctrl 吸附网格' : '点选曲线进行编辑') :
    !piece ? '请先新建片' : '从根部向末端拖动绘制';
  engine.refresh();
}

/**
 * 同步数字框及滑杆数值和填充长度。
 * Args: 无。
 * Returns: 无。
 */
function syncNumbers() {
  for (const input of all('[data-value]')) {
    if (input.type === 'number' && document.activeElement === input) continue;
    input.value = state[input.dataset.value];
    input.style.setProperty('--fill', (input.value - input.min) * 100 / (input.max - input.min) + '%');
  }
}

/**
 * 接收引擎选中的曲线，同时展开图层树。
 * Args: selection 包含图层、片、边的标识和边线角色。
 * Returns: 无。
 */
function select(selection) {
  Object.assign(state, selection, { selection: 'edge', mode: 'edit' });
  render(true);
}

/**
 * 提交新笔画或节点调整，画完最后一条边后进入编辑模式。
 * Args: change 为笔画所在位置、边线和操作类型。
 * Returns: 无。
 */
function commit({ type, layerId, pieceId, edge }) {
  const layer = state.project.layers.find(l => l.id === layerId);
  const piece = layer?.pieces.find(p => p.id === pieceId);
  if (!piece || layer.locked || piece.locked || !layer.visible || piece.visible === false) return;
  const index = piece.edges.findIndex(e => e.role === edge.role);
  if (type === 'draw' ? index !== -1 : piece.edges[index]?.id !== edge.id) return;
  remember();
  if (type === 'draw') piece.edges.push(edge);
  else piece.edges[index] = edge;
  const next = type === 'draw' && Object.keys(names).find(r => !piece.edges.some(e => e.role === r));
  choose(layer, piece, next || edge.role, 'edge');
  if (type === 'draw' && !next) notify('三条边已完成　按 N 新建下一片');
  render(true);
}

let engine;
try {
  engine = createEngine($('stage'), { getState: () => state, select, commit, notify, onView });
} catch (error) {
  $('loading').textContent = '无法初始化 3D 画布，请开启浏览器硬件加速并检查 WebGL 2。';
  $('loading').hidden = false;
  throw error;
}

/**
 * 使用同一对话框确认替换工程或输入名称。
 * Args: title 为标题，message 为说明，initial 是可选的原名。
 * Returns: 确认时返回新名称或 true，取消时返回 false。
 */
function ask(title, message, initial) {
  const dialog = $('change'), input = $('newName');
  dialog.querySelector('h2').textContent = title;
  dialog.querySelector('p').textContent = message;
  dialog.querySelector('p').hidden = !message;
  dialog.returnValue = '';
  input.value = initial ?? '';
  input.hidden = initial === undefined;
  input.required = !input.hidden;
  input.pattern = '.*\\S.*';
  dialog.showModal();
  if (!input.hidden) input.select();
  return new Promise(resolve => {
    dialog.onclose = () => resolve(dialog.returnValue === 'ok' && (input.hidden || input.value.trim()));
  });
}

/**
 * 串行处理文件，在解码期间暂停绘制，出错时提示原因。
 * Args: action 是即将执行的文件或历史操作。
 * Returns: 操作完成的 Promise。
 */
async function run(action) {
  if (busy) return;
  busy = true;
  $('loading').hidden = false;
  try {
    await action();
  } catch (error) {
    notify(error instanceof SyntaxError ? '文件格式有误，请选择 Nibelle 空间工程或曲线文件' : error.message);
  } finally {
    $('loading').hidden = true;
    busy = false;
  }
}

/**
 * 撤销或重做。仅网格变更时重载几何，其他调整保持当前视角。
 * Args: from、to 分别为来源栈和目标栈。
 * Returns: 还原完成的 Promise。
 */
async function restore(from, to) {
  const entry = from.at(-1);
  if (!entry) return;
  const changed = state.project.model !== entry.state.project.model;
  if (changed) triangleCount = (await engine.loadModel(entry.state.project.model)).triangles;
  to.push(snapshot());
  from.pop();
  Object.assign(state, entry.state);
  revision = entry.revision;
  render(true);
  if (changed) engine.fit();
}

/**
 * 替换整份工程，解析成功后再清理原工程的历史记录。
 * Args: source 是已有工程或新建的空白工程，fresh 标记全新画布的初始占位层。
 * Returns: 加载完成的 Promise。
 */
async function open(source, fresh = false) {
  const project = readProject(source);
  if (revision !== saved && !await ask('打开另一份工程？', '当前修改尚未保存，继续将丢失这些修改。')) return;
  const result = await engine.loadModel(project.model);
  triangleCount = result.triangles;
  state.project = project;
  placeholderId = fresh ? project.layers[0].id : null;
  state.surface = project.model ? 'auto' : 'plane';
  state.modelVisible = true;
  state.wireframe = state.xray = false;
  state.grid = source.grid !== false;
  state.width = Number.isFinite(source.width) ? Math.min(8, Math.max(.5, source.width)) : defaultWidth;
  state.thickness = true;
  welcome = true;
  undo.length = redo.length = 0;
  revision = saved = ++sequence;
  expanded.clear();
  choose(project.layers[0]);
  state.mode = project.layers.some(l => l.pieces.some(p => p.edges.length)) ? 'edit' : 'draw';
  engine.setView(project.model ? 'three' : 'front');
  engine.fit();
  if (source.camera) {
    try { engine.setCamera(source.camera); }
    catch { notify('工程视角无效，已自动适配画面'); }
  }
  render(true);
}

/**
 * 保留层级和曲线，替换或移除参考网格。
 * Args: model 是模型记录，null 用于移除。
 * Returns: 网格加载完成的 Promise。
 */
async function setModel(model) {
  const result = await engine.loadModel(model);
  remember(false);
  triangleCount = result.triangles;
  state.project.model = model;
  state.modelVisible = true;
  state.surface = model ? 'auto' : 'plane';
  state.wireframe = false;
  welcome = false;
  if (model && state.project.title === '未命名工程') state.project.title = model.name.replace(/\.[^.]+$/, '');
  engine.fit();
  render();
}

/**
 * 根据入口和文件类型决定替换模型、打开工程或追加曲线。
 * Args: file 是用户选择的文件，action 是入口标记。
 * Returns: 载入完成的 Promise。
 */
async function receive(file, action) {
  if (action === 'modelFile' || (action === 'drop' && /\.(obj|glb)$/i.test(file.name))) {
    return setModel(await readModel(file));
  }
  const source = JSON.parse(await file.text());
  if (action !== 'curvesFile' && !(action === 'drop' && source.model === null)) return open(source);
  const { layers } = readProject(source, true);
  if (!layers.length) throw new Error('文件中没有可导入的图层');
  const existing = state.project.layers;
  // 首次导入仅替换新画布自带、从没动过的空层。已打开工程的同名图层一律保留。
  const replace = existing.length === 1 && existing[0].id === placeholderId;
  remember();
  if (replace) existing.pop();
  existing.push(...layers);
  expanded.clear();
  choose(layers[0]);
  state.mode = 'edit';
  render(true);
  engine.fit();
  notify('已导入 ' + layers.length + ' 个曲线图层');
}

/**
 * 保存工程或单独导出曲线图层。
 * Args: curves 表示是否只导出曲线。
 * Returns: 无。
 */
function save(curves) {
  const name = download(state, engine.getView(), curves);
  if (!curves) {
    saved = revision;
    $('projectName').querySelector('b').hidden = true;
  }
  notify('已请求下载 ' + name);
}

for (const [button, input] of Object.entries({importModel: 'modelFile', openProject: 'projectFile', importCurves: 'curvesFile'})) {
  $(button).onclick = () => $(input).click();
  $(input).onchange = event => {
    const file = event.target.files[0];
    event.target.value = '';
    if (file) run(() => receive(file, input));
  };
}
$('modelLabel').onclick = $('browse').onclick = () => $('modelFile').click();
$('removeModel').onclick = () => run(() => setModel(null));
$('newProject').onclick = () => run(() => open(blank(), true));
$('openDemo').disabled = !window.NIBELLE_DEMO;
$('openDemo').onclick = () => run(() => open(window.NIBELLE_DEMO));
$('saveProject').onclick = () => save(false);
$('exportCurves').onclick = () => save(true);
$('undo').onclick = () => run(() => restore(undo, redo));
$('redo').onclick = () => run(() => restore(redo, undo));
$('projectName').onclick = $('renameProject').onclick = async () => {
  const name = await ask('重命名工程', '', state.project.title);
  if (!name || name === state.project.title) return;
  remember(false);
  state.project.title = name;
  render();
};
window.addEventListener('dragover', event => {
  event.preventDefault();
  $('drop').hidden = false;
});
window.addEventListener('dragleave', event => {
  if (!event.relatedTarget) $('drop').hidden = true;
});
window.addEventListener('drop', event => {
  event.preventDefault();
  $('drop').hidden = true;
  const file = event.dataTransfer.files[0];
  if (file && !document.querySelector('dialog[open]')) run(() => receive(file, 'drop'));
});
window.addEventListener('beforeunload', event => {
  if (revision !== saved) {
    event.preventDefault();
    event.returnValue = true;
  }
});

$('addLayer').onclick = () => {
  remember();
  const layer = newLayer(state.project.layers.length + 1);
  state.project.layers.push(layer);
  choose(layer);
  state.mode = 'draw';
  render(true);
};
$('addPiece').onclick = () => {
  const { layer } = current();
  remember();
  const piece = newPiece(layer.pieces.length + 1);
  layer.pieces.push(piece);
  choose(layer, piece);
  state.mode = 'draw';
  render(true);
};
$('tree').onclick = event => {
  const row = event.target.closest('.row');
  if (!row) return;
  const layer = state.project.layers.find(l => l.id === row.dataset.layer);
  const piece = layer.pieces.find(p => p.id === row.dataset.piece);
  const item = piece ?? layer;
  const action = event.target.closest('button')?.dataset.act;
  if (action === 'toggle') {
    if (expanded.has(item.id)) expanded.delete(item.id);
    else expanded.add(item.id);
  } else if (action) {
    remember();
    if (action === 'eye') item.visible = item.visible === false;
    else item.locked = !item.locked;
  } else {
    const role = row.dataset.edge;
    choose(layer, piece, role, role ? 'edge' : piece ? 'piece' : 'layer');
    if (event.detail === 2 && !role) $('rename').click();
  }
  render(!action);
};
$('rename').onclick = async () => {
  const { layer, piece } = current();
  const item = state.selection === 'layer' ? layer : piece;
  const value = await ask(item === layer ? '重命名图层' : '重命名片', '', item.name);
  if (!value || value === item.name) return;
  remember();
  item.name = value;
  render();
};
$('remove').onclick = async () => {
  const { layer, piece, edge } = current();
  const isLayer = state.selection === 'layer';
  const list = isLayer ? state.project.layers : edge ? piece.edges : layer.pieces;
  const item = isLayer ? layer : edge ?? piece;
  const index = list.indexOf(item);
  const hasContent = isLayer ? layer.pieces.some(p => p.edges.length) : !edge && piece.edges.length;
  if (hasContent && !await ask('删除“' + item.name + '”？', '其中的所有曲线也会删除，可通过撤销恢复。')) return;
  remember();
  list.splice(index, 1);
  if (isLayer) {
    if (!list.length) list.push(newLayer(1));
    choose(list[index] ?? list.at(-1));
  } else if (edge) choose(layer, piece, edge.role, 'edge');
  else choose(layer, list[index] ?? list.at(-1));
  render(true);
};
$('layerColor').onchange = event => {
  const { layer } = current();
  if (event.target.value === layer.color) return;
  remember();
  layer.color = event.target.value;
  render();
};

for (const button of all('[data-mode]')) button.onclick = () => {
  state.mode = button.dataset.mode;
  const { layer, piece } = current();
  if (state.mode === 'draw') {
    welcome = false;
    if (!layer) return $('addLayer').click();
    if (layer.locked) { state.mode = 'edit'; notify('当前图层已锁定'); }
    else if (!piece || piece.edges.length === 3) return $('addPiece').click();
    else if (state.edgeId) choose(layer, piece);
  }
  render(true);
};
for (const button of all('[data-role]')) button.onclick = () => {
  const { layer, piece } = current();
  welcome = false;
  choose(layer, piece, button.dataset.role, 'edge');
  render(true);
};
for (const button of all('[data-surface]')) button.onclick = () => {
  state.surface = button.dataset.surface;
  render();
};
for (const button of all('[data-switch]')) button.onclick = () => {
  const key = button.dataset.switch;
  state[key] = !state[key];
  if (key === 'wireframe' && state[key]) state.modelVisible = true;
  if (key === 'thickness' && !state.thickness && state.role === 'T' && state.edgeId) {
    const { layer, piece } = current();
    choose(layer, piece);
  }
  render();
};
for (const input of all('[data-value]')) {
  input.oninput = () => {
    if (!input.validity.valid || input.value === '') return;
    state[input.dataset.value] = Number(input.value);
    syncNumbers();
    engine.refresh();
  };
  input.onblur = () => input.value = state[input.dataset.value];
}
$('freeDraw').onclick = () => document.querySelector('[data-mode=draw]').click();
$('fit').onclick = () => engine.fit();
$('help').onclick = $('instructions').onclick = () => $('guide').showModal();
$('brushHeading').onclick = () => {
  $('settings').hidden = !$('settings').hidden;
  $('brushHeading').setAttribute('aria-expanded', !$('settings').hidden);
};
$('hidePanel').onclick = () => {
  $('panel').hidden = true;
  $('showPanel').hidden = false;
};
$('showPanel').onclick = () => {
  $('panel').hidden = false;
  $('showPanel').hidden = true;
};
compact.onchange = () => $(compact.matches ? 'hidePanel' : 'showPanel').click();
compact.onchange();
for (const id of ['projectMenu', 'views']) {
  const menu = $($(id).getAttribute('aria-controls'));
  document.addEventListener('click', event => {
    menu.hidden = !($(id).contains(event.target) && menu.hidden);
    $(id).setAttribute('aria-expanded', !menu.hidden);
  });
}
document.addEventListener('click', event => {
  const view = event.target.closest('[data-view]')?.dataset.view;
  if (view) engine.setView(view);
  if (compact.matches && $('stage').contains(event.target)) $('hidePanel').click();
});
document.addEventListener('keydown', event => {
  if (busy || document.querySelector('dialog[open]')) return;
  // 只有编辑文本或数值时才让出全局快捷键，滑杆仍由浏览器处理方向键。
  if (event.target.matches('input[type=text], input[type=number], textarea') || event.target.isContentEditable) {
    if (event.key === 'Enter' || event.key === 'Escape') event.target.blur();
    return;
  }
  const key = event.key.toLowerCase();
  if (key === 'escape') {
    for (const menu of all('nav.menu')) menu.hidden = true;
    for (const toggle of all('[aria-expanded][aria-controls]:not(#brushHeading)')) toggle.setAttribute('aria-expanded', 'false');
    return;
  }
  const shortcut = event.metaKey || event.ctrlKey;
  const actions = shortcut ? {z: event.shiftKey ? 'redo' : 'undo', y: 'redo', o: 'openProject', s: 'saveProject'} :
    {f: 'fit', n: 'addPiece', delete: 'remove', f2: 'rename', '?': 'help', tab: $('panel').hidden ? 'showPanel' : 'hidePanel'};
  const targets = { v: 'mode=edit', p: 'mode=draw', h: 'mode=orbit', g: 'switch=grid', m: 'switch=modelVisible',
    w: 'switch=wireframe', x: 'switch=xray', d: 'switch=thickness', a: 'role=A', b: 'role=B', t: 'role=T',
    1: 'view=front', 3: 'view=right', 7: 'view=top', 0: 'view=three' };
  if (event.altKey) return;
  const button = actions[key] ? $(actions[key]) :
    !shortcut && targets[key] ? document.querySelector('[data-' + targets[key] + ']') : null;
  if (button) {
    event.preventDefault();
    if (!event.repeat) button.click();
  }
});

const demo = !new URLSearchParams(location.search).has('blank') && window.NIBELLE_DEMO;
choose(state.project.layers[0]);
render();
run(() => open(demo || blank(), !demo));

