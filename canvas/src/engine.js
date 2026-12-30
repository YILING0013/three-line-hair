import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';

const V = THREE.Vector3;
export const defaultWidth = 1.6;
const clamp = THREE.MathUtils.clamp;
const views = {
  front: [0, 0, 1], back: [0, 0, -1], left: [-1, 0, 0], right: [1, 0, 0],
  top: [0, 1, 0], bottom: [0, -1, 0], three: [0.68, 0.18, 1],
};

/**
 * 校验开放三次贝塞尔曲线，三个三元组依次是锚点、入手柄和出手柄的世界坐标。
 * Args: knots 为导入或手绘得到的节点数组。
 * Returns: 校验通过的节点数组，错误会注明所在节点。
 */
export function validateKnots(knots) {
  if (!Array.isArray(knots) || knots.length < 2) throw new Error('每条边线至少需要两个节点');
  for (const [i, point] of knots.entries()) {
    if (!Array.isArray(point) || point.length !== 9 || !point.every(Number.isFinite)) {
      throw new Error(`第 ${i + 1} 个节点需要 9 个有限数值（锚点、入手柄、出手柄）`);
    }
  }
  if (knots[0].slice(0, 3).every((v, i) => v === knots.at(-1)[i])) {
    throw new Error('边线需要从根端画向梢端，两端不能重合');
  }
  return knots;
}

/**
 * 给手绘和显式输入的路径建立同一格式的边线记录。
 * Args: role 为 A、B 或 T，knots 为绝对坐标，id 是已有线的标识。
 * Returns: 一条可以存入片组的矢量边线。
 */
export function createEdge(role, knots, id = crypto.randomUUID()) {
  if (!['A', 'B', 'T'].includes(role)) throw new Error('边线类型只能是 A、B 或 T');
  return { id, role, knots: validateKnots(knots) };
}

/**
 * 按画面中的笔路弧长逐渐降至零深度变化率，让笔迹在轮廓变陡之前抬起。
 * Args: points 是本次新笔的空间采样，departure 为最后命中下标，axis 指向相机，size 为模型最长边。
 * Returns: 过渡起止位置及各点的深度变化率，采样仅沿观察方向移动。
 */
function liftStroke(points, departure, axis, size) {
  const arc = [0];
  const heights = points.map(p => p.dot(axis));
  const support = size * 0.02;
  const delta = new V();
  for (let i = 1; i < points.length; i++) {
    const step = delta.subVectors(points[i], points[i - 1]).projectOnPlane(axis).length();
    arc.push(arc[i - 1] + step);
    // 已在退远的表面突然跳到前景时，接触止于跳变前。陡坡上的连续上升仍可贴面。
    if (i >= 2 && i <= departure && heights[i - 1] <= heights[i - 2] &&
        heights[i] - heights[i - 1] > Math.max(support, 2 * step)) departure = i - 1;
  }
  let start = departure, stop = departure;
  while (start > 0 && arc[departure] - arc[start] < size * 0.055) start--;
  while (stop < points.length - 1 && arc[stop] - arc[departure] < size * 0.085) stop++;
  const span = arc[stop] - arc[start];
  const depth = heights[start];
  // 从已画出的贴面段估计抬起时的视深斜率，短笔改用起笔后最初一小段。
  let from = start, to = start;
  while (from > 0 && arc[start] - arc[from] < support) from--;
  if (from === start) while (to < departure && arc[to] - arc[start] < support) to++;
  let slope = (heights[to] - heights[from]) / Math.max(support, arc[to] - arc[from]);
  // 对平滑降速函数 1−3t²+2t³ 积分。过渡两端斜率平缓，越过终点后深度保持不变。
  const t = arc.map(s => clamp((s - arc[start]) / span, 0, 1));
  const distance = t.map(u => span * (u - u ** 3 + u ** 4 / 2));
  // 退远的表面可以逐渐放平，但局部凸起只能补足实际高度，不能反向加速并放大到整段梢部。
  let rise = 0;
  for (let i = start + 1; i <= departure; i++) {
    const h = heights[i] - depth;
    if (slope < 0 && h > slope * distance[i]) slope = Math.min(0, h / distance[i]);
    rise = Math.max(rise, h - slope * distance[i]);
  }
  for (let i = from + 1; i < points.length; i++) {
    const u = clamp((arc[i] - arc[from]) / (arc[to] - arc[from]), 0, 1);
    const base = i < start ? heights[i] : depth + slope * distance[i];
    points[i].addScaledVector(axis, base + rise * u * u * (3 - 2 * u) - heights[i]);
  }
  return { start, stop, axis, rates: t.map(u => slope * (1 - 3 * u ** 2 + 2 * u ** 3)) };
}

/**
 * 从空间采样中去除抖动并按三维偏差保留转弯，沿自然切线生成共线的两侧手柄。
 * Args: samples 是从根到梢的 Vector3，pixel 为每像素世界尺寸，strength 是 0 到 100 的平滑量，
 *   lift 是自动离开网格时的深度过渡信息。
 * Returns: 保留原始两端的开放贝塞尔节点。
 */
function fitKnots(samples, pixel, strength, lift) {
  const smooth = strength / 100;
  let points = samples;
  for (let pass = 0; pass < Math.round(smooth * 5); pass++) {
    points = points.map((p, i) => i === 0 || i === points.length - 1 || i === lift?.start || i === lift?.stop ? p :
      p.clone().multiplyScalar(0.5).addScaledVector(points[i - 1], 0.25).addScaledVector(points[i + 1], 0.25));
  }
  const end = points.length - 1;
  const keep = lift ? [...new Set([0, lift.start, lift.stop, end])] : [0, end];
  const spans = keep.slice(1).map((b, i) => [keep[i], b]);
  const nearest = new V();
  while (spans.length) {
    const [a, b] = spans.pop();
    const line = new THREE.Line3(points[a], points[b]);
    let error = pixel * (0.65 + smooth * 4.5), split = 0;
    for (let i = a + 1; i < b; i++) {
      line.closestPointToPoint(points[i], true, nearest);
      const distance = nearest.distanceTo(points[i]);
      if (distance > error) { error = distance; split = i; }
    }
    if (split) {
      keep.push(split);
      spans.push([a, split], [split, b]);
    }
  }
  keep.sort((a, b) => a - b);
  return keep.map((idx, i) => {
    const p = points[idx];
    const prev = points[keep[Math.max(i - 1, 0)]], next = points[keep[Math.min(i + 1, keep.length - 1)]];
    // 以两侧单位方向的角平分线为切线，短段不会被长段拉出回钩。
    const tangent = p.clone().sub(prev).normalize().add(next.clone().sub(p).normalize()).normalize();
    if (i === 0 && keep.length > 2) tangent.lerp(points[1].clone().sub(p).normalize(), 0.75).normalize();
    if (idx === end && keep.length > 2) tangent.lerp(p.clone().sub(points[end - 1]).normalize(), 0.75).normalize();
    if (lift && idx >= lift.start) {
      // 用同一条深度函数的导数控制两侧手柄，等深段不会因邻近贴面点而反向弯折。
      tangent.projectOnPlane(lift.axis).normalize().addScaledVector(lift.axis, lift.rates[idx]).normalize();
    }
    return [...p, ...p.clone().addScaledVector(tangent, -p.distanceTo(prev) / 3),
      ...p.clone().addScaledVector(tangent, p.distanceTo(next) / 3)];
  });
}

/**
 * 释放已替换模型占用的几何、材质与内嵌贴图。
 * Args: root 是模型根对象。
 * Returns: 无。
 */
function release(root) {
  const resources = new Set();
  root.traverse(obj => {
    if (obj.geometry) resources.add(obj.geometry);
    for (const material of [obj.material].flat()) {
      if (!material) continue;
      resources.add(material);
      for (const value of Object.values(material)) if (value?.isTexture) resources.add(value);
    }
    if (obj.skeleton) resources.add(obj.skeleton);
  });
  for (const item of resources) {
    if (item.isTexture) item.image?.close?.();
    item.dispose();
  }
}

/**
 * 在浏览器本地解码参考模型。保留节点、坐标系和变换，拒绝任何外部文件依赖。
 * Args: model 为带文件名和 data URL 的工程记录。
 * Returns: 模型根对象、世界包围盒与三角面数。
 */
async function parseModel(model) {
  const { name, dataUrl } = model;
  if (!/^data:[^,]*;base64,/i.test(dataUrl)) throw new Error('参考网格需要内嵌的本地文件');
  const binary = atob(dataUrl.slice(dataUrl.indexOf(',') + 1));
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  let root;
  if (/\.obj$/i.test(name)) {
    root = new OBJLoader().parse(new TextDecoder().decode(bytes));
  } else if (/\.glb$/i.test(name)) {
    if (new DataView(bytes.buffer).getUint32(0, true) !== 0x46546c67) throw new Error('文件缺少 GLB 标识');
    const manager = new THREE.LoadingManager();
    manager.setURLModifier(url => {
      if (/^(data:|blob:)/i.test(url)) return url;
      throw new Error('只支持资源已嵌入文件的 GLB 模型');
    });
    root = (await new GLTFLoader(manager).parseAsync(bytes.buffer, '')).scene;
  } else throw new Error('请导入 GLB 或 OBJ 网格文件');

  root.updateMatrixWorld(true);
  const bounds = new THREE.Box3();
  let triangles = 0;
  const objFile = /\.obj$/i.test(name);
  root.traverse(obj => {
    if (!obj.isMesh) {
      if (obj.isLine || obj.isPoints || obj.isLight) obj.visible = false;
      return;
    }
    const geometry = obj.geometry;
    if (!geometry.attributes.normal) geometry.computeVertexNormals();
    triangles += Math.floor((geometry.index || geometry.attributes.position).count / 3) * (obj.count ?? 1);
    if (obj.isSkinnedMesh) obj.skeleton.update();
    bounds.expandByObject(obj, true);
    // GLB 保留原材质、UV、透明蒙版和共用贴图。单独导入的 OBJ 没有 MTL，才使用暖灰色。
    if (objFile) for (const material of [obj.material].flat()) {
      if (!material.vertexColors && !material.map) material.color.setHex(0xd8cec5);
      material.side = THREE.DoubleSide;
    }
  });
  if (!triangles || bounds.isEmpty() || !Number.isFinite(bounds.getSize(new V()).length())) {
    release(root);
    throw new Error('文件中找不到有效的三角网格');
  }
  return { root, bounds, triangles };
}

/**
 * 在容器内创建正交三维画布，模型和曲线始终共享同一套世界坐标。
 * Args: container 为容器，回调分别负责读状态、选中、提交、提示和同步视角。
 * Returns: 加载参考网格、刷新画面、适配视角、截图与释放资源的方法。
 */
export function createEngine(container, { getState, select, commit, notify, onView }) {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'display:block;width:100%;height:100%;touch-action:none;user-select:none;outline:none';
  canvas.setAttribute('aria-label', '三维矢量画布');
  canvas.tabIndex = 0;
  container.append(canvas);
  const ctx = canvas.getContext('2d', { alpha: false });
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, preserveDrawingBuffer: true });
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 24);
  const target = new V(), center = new V();
  camera.position.set(0, 0, 8);
  const fill = new THREE.HemisphereLight(0xfffcfa, 0xe5dfea, 1.87);
  const key = new THREE.DirectionalLight(0xfffaf7, 1.55), rim = new THREE.DirectionalLight(0xe1efff, 1.12);
  scene.add(fill, key, rim);
  const depthTarget = new THREE.WebGLRenderTarget(1, 1);
  const depthMaterials = new Map(), meshPasses = [];
  const wireMaterial = new THREE.MeshBasicMaterial({ color: 0x312d39, wireframe: true, transparent: true, opacity: 0.29 });
  let model = null, modelBounds = new THREE.Box3(), size = 2, viewSize = 2.5;
  let width = 1, height = 1, dpr = 1, pixel = 1, depth = null;
  let frame = 0, dirty = true, lastMeshStyle = '', drag = null, activeKnot = 0;
  let strokes = [], grips = [], selectedId = null;

  /**
   * 将世界坐标投影为画布 CSS 像素与正交深度。
   * Args: point 为世界空间三维点。
   * Returns: x、y 是鼠标所在坐标系，z 为从近到远的 0 到 1 深度。
   */
  function screen(point) {
    const q = point.clone().project(camera);
    return new V((q.x + 1) * width / 2, (1 - q.y) * height / 2, (q.z + 1) / 2);
  }

  /**
   * 沿观察方向将像素落到给定深度的视平面。
   * Args: x、y 为 CSS 像素，z 为正交深度。
   * Returns: 世界空间三维点。
   */
  function world(x, y, z) {
    return new V(x * 2 / width - 1, 1 - y * 2 / height, z * 2 - 1).unproject(camera);
  }

  /**
   * 读取最近网格表面，使用和 WebGL 一致的 RGB 深度打包顺序。
   * Args: x、y 为画布 CSS 像素。
   * Returns: 正交深度，无模型覆盖时为 1。
   */
  function depthAt(x, y) {
    if (!depth || x < 0 || x >= width || y < 0 || y >= height) return 1;
    const i = 4 * ((height - 1 - Math.floor(y)) * width + Math.floor(x));
    return depth[i] / 256 + depth[i + 1] / 65536 + depth[i + 2] / 16711680;
  }

  /**
   * 用最近表面深度判断线和控制点的可见性。给贴面的线预留一像素误差。
   * Args: p 是投影到画布的点。
   * Returns: 该点是否处于模型前方或表面。
   */
  function visible(p) {
    return !depth || p.z <= depthAt(p.x, p.y) + pixel * 1.65 / (camera.far - camera.near);
  }

  /**
   * 从深度图局部切平面求鼠标对应的位置和法线，取深度差更小的一侧防止跨轮廓。
   * Args: x、y 是画布像素，offset 为沿外法线的模型尺寸百分比。
   * Returns: 带偏移的世界坐标，未命中时返回 null。
   */
  function surfacePoint(x, y, offset) {
    const z = depthAt(x, y);
    if (z >= 1) return null;
    const sx = Math.floor(x) + 0.5, sy = Math.floor(y) + 0.5;
    const left = z - depthAt(sx - 1, sy), right = depthAt(sx + 1, sy) - z;
    const top = z - depthAt(sx, sy - 1), bottom = depthAt(sx, sy + 1) - z;
    const tolerance = 12 * pixel / (camera.far - camera.near);
    const dx = clamp(Math.abs(left) < Math.abs(right) ? left : right, -tolerance, tolerance);
    const dy = clamp(Math.abs(top) < Math.abs(bottom) ? top : bottom, -tolerance, tolerance);
    const p = world(x, y, z + dx * (x - sx) + dy * (y - sy));
    const normal = world(x, y + 1, z + dy).sub(world(x, y, z))
      .cross(world(x + 1, y, z + dx).sub(world(x, y, z))).normalize();
    return p.addScaledVector(normal, size * offset / 100);
  }

  /**
   * 仅参考网格经过 WebGL 渲染。相机或模型变化时更新一次深度，笔路一直保存在矢量层。
   * Args: state 提供网格显隐与线框选择。
   * Returns: 无。
   */
  function renderModel(state) {
    if (!model || state.modelVisible === false) { depth = null; return; }
    key.position.set(-0.6, 0.95, 0.9).applyQuaternion(camera.quaternion);
    rim.position.set(0.9, 0.5, -0.85).applyQuaternion(camera.quaternion);
    renderer.setRenderTarget(depthTarget);
    renderer.setClearColor(0xffffff, 1);
    // 深度和颜色共用贴图裁切区域，半透明投影不参与锚点拾取和笔路遮挡。
    for (const pass of meshPasses) pass.mesh.material = pass.depth;
    renderer.render(scene, camera);
    for (const pass of meshPasses) pass.mesh.material = pass.color;
    if (depth?.length !== width * height * 4) depth = new Uint8Array(width * height * 4);
    renderer.readRenderTargetPixels(depthTarget, 0, 0, width, height, depth);
    renderer.setRenderTarget(null);
    renderer.setClearColor(0, 0);
    renderer.render(scene, camera);
    if (state.wireframe) {
      renderer.autoClear = false;
      scene.overrideMaterial = wireMaterial;
      renderer.render(scene, camera);
      scene.overrideMaterial = null;
      renderer.autoClear = true;
    }
  }

  /**
   * 在屏幕空间按投影长度细分三次曲线，深度和二维位置使用同一个贝塞尔参数。
   * Args: knots 为绝对坐标的三维贝塞尔节点。
   * Returns: 投影采样点，仅用于遮挡、画线和拾取。
   */
  function projectCurve(knots) {
    let a = screen(new V().fromArray(knots[0]));
    const points = [a];
    for (let i = 1; i < knots.length; i++) {
      const b = screen(new V().fromArray(knots[i - 1], 6));
      const c = screen(new V().fromArray(knots[i], 3)), d = screen(new V().fromArray(knots[i]));
      const count = clamp(Math.ceil((a.distanceTo(b) + b.distanceTo(c) + c.distanceTo(d)) / 1.5), 2, 4096);
      const curve = new THREE.CubicBezierCurve3(a, b, c, d);
      for (let j = 1; j <= count; j++) points.push(curve.getPoint(j / count));
      a = d;
    }
    return points;
  }

  /**
   * 以固定像素半径标出根端、锚点或手柄。
   * Args: p 为投影点，radius、fill、outline 控制半径、填充色、边框色。
   * Returns: 无。
   */
  function dot(p, radius, fill, outline) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = outline;
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }

  /**
   * 将曲线按深度拆成可见线和背侧虚线，未开启透视时背侧点不能被拾取。
   * Args: points 为投影点，color 为图层色，weight 为线宽，xray 控制背侧显示。
   * Returns: 可以被交互选中的投影采样点。
   */
  function paint(points, color, weight, xray) {
    const front = new Path2D(), back = new Path2D(), hits = [];
    let prior;
    for (const p of points) {
      const shown = visible(p);
      const path = shown ? front : back;
      if (prior === path) path.lineTo(p.x, p.y);
      else path.moveTo(p.x, p.y);
      if (shown || xray) hits.push(p);
      prior = path;
    }
    ctx.lineJoin = ctx.lineCap = 'round';
    if (xray) {
      ctx.setLineDash([4, 5]);
      ctx.globalAlpha = 0.64;
      ctx.strokeStyle = color;
      ctx.lineWidth = weight;
      ctx.stroke(back);
      ctx.globalAlpha = 1;
      ctx.setLineDash([]);
    }
    ctx.strokeStyle = 'rgba(13,15,24,0.62)';
    ctx.lineWidth = weight + Math.min(1.6, weight * .75);
    ctx.stroke(front);
    ctx.strokeStyle = color;
    ctx.lineWidth = weight;
    ctx.stroke(front);
    return hits;
  }

  /**
   * 显示选中曲线的锚点以及当前节点的入、出手柄。
   * Args: edge 为边线，xray 表示是否可编辑被模型遮挡的节点。
   * Returns: 无。
   */
  function controls(edge, xray) {
    const knots = edge.knots;
    const k = knots[activeKnot];
    const anchor = screen(new V().fromArray(k));
    if (xray || visible(anchor)) {
      for (const index of [3, 6]) {
        if ((index === 3 && activeKnot === 0) || (index === 6 && activeKnot === knots.length - 1)) continue;
        const end = screen(new V().fromArray(k, index));
        if (!xray && !visible(end)) continue;
        ctx.beginPath();
        ctx.moveTo(anchor.x, anchor.y);
        ctx.lineTo(end.x, end.y);
        ctx.strokeStyle = '#645f79';
        ctx.lineWidth = 2.6;
        ctx.stroke();
        ctx.strokeStyle = '#f1e3ff';
        ctx.lineWidth = 1.1;
        ctx.stroke();
        dot(end, 3.6, '#dac8ff', '#403858');
        grips.push({ point: end, knot: activeKnot, index });
      }
    }
    for (const [i, knot] of knots.entries()) {
      const p = screen(new V().fromArray(knot));
      if (!xray && !visible(p)) continue;
      dot(p, i === activeKnot ? 5 : 3.5, i === activeKnot || i === 0 ? '#c6a7ff' : '#fffaff', '#3e3251');
      grips.push({ point: p, knot: i, index: 0 });
    }
  }

  /**
   * 重画可见层和当前笔迹。编辑预览替换当前线的显示，松开鼠标才提交工程状态。
   * Args: 无。
   * Returns: 无。
   */
  function draw() {
    frame = 0;
    const state = getState();
    const style = [state.modelVisible, state.wireframe].join('/');
    if (dirty || style !== lastMeshStyle) {
      renderModel(state);
      lastMeshStyle = style;
      dirty = false;
    }
    const gradient = ctx.createRadialGradient(width * 0.49, height * 0.4, 0, width / 2, height / 2, Math.max(width, height) * 0.7);
    gradient.addColorStop(0, '#393b47');
    gradient.addColorStop(1, '#22242c');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, width, height);
    if (state.grid !== false) {
      const spacing = Math.pow(2, Math.ceil(Math.log2(36 * pixel / size))) * size / pixel;
      const origin = screen(center);
      ctx.strokeStyle = '#d3d8ff0d';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = origin.x % spacing; x < width; x += spacing) { ctx.moveTo(x, 0); ctx.lineTo(x, height); }
      for (let y = origin.y % spacing; y < height; y += spacing) { ctx.moveTo(0, y); ctx.lineTo(width, y); }
      ctx.stroke();
    }
    if (depth) {
      ctx.shadowColor = '#09091360';
      ctx.shadowBlur = 17 * dpr;
      ctx.shadowOffsetY = 6 * dpr;
      ctx.drawImage(renderer.domElement, 0, 0, width, height);
      ctx.shadowColor = 'transparent';
      ctx.shadowBlur = ctx.shadowOffsetY = 0;
    }
    strokes = [];
    grips = [];
    let selected;
    const weight = state.width ?? defaultWidth;
    const thicknessWidth = weight * .76;
    for (const layer of state.project.layers) {
      if (!layer.visible) continue;
      for (const piece of layer.pieces) {
        if (piece.visible === false) continue;
        for (const edge of piece.edges) {
          // 隐藏厚度时同时跳过拾取。视角模式下不强调上次编辑的曲线。
          if (edge.role === 'T' && state.thickness === false) continue;
          const current = state.mode === 'edit' && edge.id === state.edgeId;
          const shown = drag?.kind === 'edit' && drag.edge.id === edge.id ? drag.edge : edge;
          const lineWidth = edge.role === 'T' ? thicknessWidth : weight;
          const points = paint(projectCurve(shown.knots), layer.color, lineWidth + (current ? .35 : 0), state.xray);
          if (!layer.locked && !piece.locked) {
            strokes.push({ layerId: layer.id, pieceId: piece.id, edge: shown, points });
            if (current) selected = shown;
          }
        }
      }
    }
    if (drag?.kind === 'draw') {
      const points = drag.samples.map(screen);
      const lineWidth = drag.role === 'T' ? thicknessWidth : weight;
      paint(points, drag.color, lineWidth, state.xray);
      if (state.xray || visible(points[0])) dot(points[0], lineWidth / 2 + 1.4, drag.color, '#26232e');
    }
    if (state.mode === 'edit' && selected) {
      if (selected.id !== selectedId || activeKnot >= selected.knots.length) activeKnot = 0;
      controls(selected, state.xray);
    }
    selectedId = selected?.id;
    canvas.style.cursor = drag?.kind === 'orbit' || drag?.kind === 'pan' ? 'grabbing' :
      state.mode === 'orbit' ? 'grab' : state.mode === 'edit' ? 'default' : 'crosshair';
  }

  /**
   * 合并连续编辑事件，只在下一帧重绘一次。
   * Args: 无。
   * Returns: 无。
   */
  function refresh() {
    if (!frame) frame = requestAnimationFrame(draw);
  }

  /**
   * 序列化当前正交相机，包含平移、观察方向和缩放基准。
   * Args: 无。
   * Returns: 可由 setCamera 恢复的视角对象。
   */
  function getView() {
    return { zoom: camera.zoom, position: camera.position.toArray(), target: target.toArray(), up: camera.up.toArray(), size: viewSize };
  }

  /**
   * 同步视锥、相机与投影尺寸，在同一帧更新模型和线稿。
   * Args: 无。
   * Returns: 无。
   */
  function updateCamera() {
    camera.top = viewSize / 2;
    camera.bottom = -camera.top;
    camera.right = camera.top * width / height;
    camera.left = -camera.right;
    const distance = camera.position.distanceTo(target);
    camera.near = distance / 1000;
    camera.far = distance * 3;
    camera.lookAt(target);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    pixel = viewSize / height / camera.zoom;
    dirty = true;
    refresh();
    onView?.(getView());
  }

  /**
   * 保留目标点和缩放，切换到指定的标准方向。
   * Args: name 是 front、back、left、right、top、bottom 或 three。
   * Returns: 无。
   */
  function setView(name) {
    const direction = new V().fromArray(views[name]).normalize();
    direction.multiplyScalar(camera.position.distanceTo(target));
    camera.position.copy(target).add(direction);
    camera.up.set(0, 1, 0);
    if (name === 'top' || name === 'bottom') camera.up.set(0, 0, name === 'top' ? -1 : 1);
    updateCamera();
  }

  /**
   * 从工程或视角控件恢复相机。
   * Args: view 是 getView 返回的视角。
   * Returns: 无。
   */
  function setCamera(view) {
    if (!(view.size > 0 && view.zoom > 0) || ![view.position, view.target, view.up].every(
      a => Array.isArray(a) && a.length === 3 && a.every(Number.isFinite))) throw new Error('相机参数无效');
    target.fromArray(view.target);
    camera.position.fromArray(view.position);
    camera.up.fromArray(view.up);
    camera.zoom = view.zoom;
    viewSize = view.size;
    updateCamera();
  }

  /**
   * 按当前观察方向适配正交视窗，只更新取景中心与缩放。
   * Args: 无。
   * Returns: 无。
   */
  function fit() {
    const state = getState();
    const bounds = new THREE.Box3();
    const view = camera.matrixWorldInverse;
    const point = new V();
    // 直接投影网格顶点。旋转世界包围盒会放大斜放的细长物体所需的视窗。
    if (model && state.modelVisible !== false) model.traverseVisible(mesh => {
      if (!mesh.isMesh) return;
      const localToView = new THREE.Matrix4().multiplyMatrices(view, mesh.matrixWorld);
      const transform = new THREE.Matrix4();
      const instances = mesh.isInstancedMesh ? mesh.count : 1;
      for (let j = 0; j < instances; j++) {
        if (mesh.isInstancedMesh) {
          mesh.getMatrixAt(j, transform);
          transform.premultiply(localToView);
        } else transform.copy(localToView);
        for (let i = 0; i < mesh.geometry.attributes.position.count; i++) {
          mesh.getVertexPosition(i, point);
          bounds.expandByPoint(point.applyMatrix4(transform));
        }
      }
    });
    for (const layer of state.project.layers) if (layer.visible) {
      for (const piece of layer.pieces) if (piece.visible !== false) {
        for (const edge of piece.edges) {
          if (edge.role === 'T' && state.thickness === false) continue;
          let start = new V().fromArray(edge.knots[0]).applyMatrix4(view);
          bounds.expandByPoint(start);
          for (let i = 1; i < edge.knots.length; i++) {
            const out = new V().fromArray(edge.knots[i - 1], 6).applyMatrix4(view);
            const incoming = new V().fromArray(edge.knots[i], 3).applyMatrix4(view);
            const end = new V().fromArray(edge.knots[i]).applyMatrix4(view);
            bounds.expandByPoint(end);
            const curve = new THREE.CubicBezierCurve3(start, out, incoming, end);
            // 三次贝塞尔在各轴的极值出现在端点或导数为零处，手柄本身不占取景范围。
            for (const axis of ['x', 'y', 'z']) {
              const a = end[axis] - start[axis] + 3 * (out[axis] - incoming[axis]);
              const b = 2 * (start[axis] - 2 * out[axis] + incoming[axis]);
              const c = out[axis] - start[axis];
              const delta = b * b - 4 * a * c;
              if (delta < 0 || (!a && !b)) continue;
              const roots = a ? [(-b - Math.sqrt(delta)) / (2 * a), (-b + Math.sqrt(delta)) / (2 * a)] : [-c / b];
              for (const t of roots) if (t > 0 && t < 1) bounds.expandByPoint(curve.getPoint(t, point));
            }
            start = end;
          }
        }
      }
    }
    const direction = camera.position.clone().sub(target).normalize();
    const extent = bounds.getSize(new V());
    if (bounds.isEmpty()) {
      target.copy(center);
      viewSize = size * 1.18 * Math.max(1, height / width);
    } else {
      bounds.getCenter(target).applyMatrix4(camera.matrixWorld);
      viewSize = 1.18 * Math.max(extent.y, extent.x * height / width, size / 1000);
    }
    camera.position.copy(target).addScaledVector(direction, Math.max(size, viewSize, extent.z) * 4);
    camera.zoom = 1;
    updateCamera();
  }

  /**
   * 更换参考模型，解析成功后才替换正在使用的网格。
   * Args: record 是 {name, dataUrl} 或清空模型用的 null。
   * Returns: 三角面数、世界包围盒中心及最长边。
   */
  async function loadModel(record) {
    const loaded = record ? await parseModel(record) : null;
    drag = null;
    if (model) { scene.remove(model); release(model); }
    for (const material of depthMaterials.values()) material.dispose();
    depthMaterials.clear();
    meshPasses.length = 0;
    model = loaded?.root ?? null;
    modelBounds = loaded?.bounds ?? new THREE.Box3();
    if (model) {
      scene.add(model);
      model.traverse(mesh => {
        if (!mesh.isMesh) return;
        const color = mesh.material;
        const materials = [color].flat().map(source => {
          if (!depthMaterials.has(source)) {
            depthMaterials.set(source, new THREE.MeshDepthMaterial({
              depthPacking: THREE.RGBDepthPacking, side: source.side,
              visible: source.visible && source.depthWrite,
              map: source.alphaTest > 0 ? source.map : null,
              alphaMap: source.alphaMap ?? null, alphaTest: source.alphaTest,
            }));
          }
          return depthMaterials.get(source);
        });
        meshPasses.push({ mesh, color, depth: Array.isArray(color) ? materials : materials[0] });
      });
    }
    modelBounds.getCenter(center);
    const extent = modelBounds.getSize(new V());
    size = Math.max(extent.x, extent.y, extent.z) || 2;
    dirty = true;
    fit();
    return { triangles: loaded?.triangles ?? 0, center: center.toArray(), size };
  }

  /**
   * 在容器变化时保持画面比例及高分屏线宽。
   * Args: 无。
   * Returns: 无。
   */
  function resize() {
    width = Math.max(1, container.clientWidth);
    height = Math.max(1, container.clientHeight);
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    renderer.setPixelRatio(dpr);
    renderer.setSize(width, height, false);
    depthTarget.setSize(width, height);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    updateCamera();
  }

  /**
   * 读取相对画布的鼠标或压感笔位置。
   * Args: event 为指针或滚轮事件。
   * Returns: CSS 像素坐标。
   */
  function cursor(event) {
    const rect = canvas.getBoundingClientRect();
    return new THREE.Vector2(event.clientX - rect.left, event.clientY - rect.top);
  }

  /**
   * 补齐稀疏事件间的表面采样。自动模式遇到轮廓时继续在最后深度绘制，贴面模式停笔。
   * Args: point 为最新的鼠标位置，final 表示松笔时补齐末端。
   * Returns: 无。
   */
  function sample(point, final) {
    if (drag.ended) return;
    const start = drag.last;
    const distance = point.distanceTo(start);
    if (distance < (final ? 0.15 : 2)) return;
    const steps = Math.ceil(distance / 3);
    for (let i = 1; i <= steps; i++) {
      const p = start.clone().lerp(point, i / steps);
      const previous = drag.samples.at(-1);
      let hit = drag.onSurface ? surfacePoint(p.x, p.y, drag.offset) : null;
      // 不跨越耳朵和颈部之间等前后错开的表面，避免出现从前景贯穿到背面的折返线。
      if (drag.onSurface && (!hit || hit.distanceTo(previous) > Math.max(size * 0.055, pixel * 14))) {
        if (drag.surface === 'surface') { drag.ended = true; break; }
        drag.onSurface = false;
        drag.departure = drag.samples.length - 1;
        drag.z = screen(previous).z;
        drag.shift.set(screen(previous).x - drag.last.x, screen(previous).y - drag.last.y);
        hit = null;
      }
      drag.samples.push(hit ?? world(p.x + drag.shift.x, p.y + drag.shift.y, drag.z));
      drag.last = p;
    }
    refresh();
  }

  /**
   * 优先拾取当前节点，再拾取可见且未锁定的边线。
   * Args: point 是画布像素坐标，state 是当前选择和画笔参数。
   * Returns: 开始拖动时返回独立的编辑副本，只选中线时返回 null。
   */
  function pick(point, state) {
    const distance = p => Math.hypot(point.x - p.x, point.y - p.y);
    const grip = grips.filter(g => distance(g.point) <= 8).sort((a, b) => distance(a.point) - distance(b.point))[0];
    if (grip) {
      const stroke = strokes.find(s => s.edge.id === state.edgeId);
      activeKnot = grip.knot;
      refresh();
      return { kind: 'edit', grip, start: point, layerId: stroke.layerId, pieceId: stroke.pieceId,
        original: stroke.edge.knots[grip.knot], edge: structuredClone(stroke.edge), offset: state.offset ?? 0 };
    }
    let best = 7, nearest;
    for (const stroke of strokes) {
      for (const p of stroke.points) {
        const d = distance(p);
        if (d <= best) { nearest = stroke; best = d; }
      }
    }
    if (nearest) {
      const { layerId, pieceId, edge } = nearest;
      select({ layerId, pieceId, edgeId: edge.id, role: edge.role });
    }
    return null;
  }

  canvas.addEventListener('contextmenu', event => event.preventDefault());
  canvas.addEventListener('pointerdown', event => {
    if (drag || !event.isPrimary) return;
    event.preventDefault();
    canvas.focus({ preventScroll: true });
    if (frame) { cancelAnimationFrame(frame); draw(); }
    const state = getState(), point = cursor(event);
    if (event.button === 1 || (event.shiftKey && event.button === 2)) {
      drag = { kind: 'pan' };
    } else if (event.button === 2 || event.altKey || state.mode === 'orbit') {
      drag = { kind: 'orbit' };
    } else if (state.mode === 'edit') {
      drag = pick(point, state);
    } else {
      const layer = state.project.layers.find(l => l.id === state.layerId);
      const piece = layer?.pieces.find(p => p.id === state.pieceId);
      if (!piece) return notify('请先选中或新建一个片组');
      if (!layer.visible || piece.visible === false) return notify('请先显示当前图层和片组');
      if (layer.locked || piece.locked) return notify('请先解锁当前图层和片组');
      if (piece.edges.some(e => e.role === state.role)) return notify('这条边线已存在，请切换边线类型或新建片组');
      const surface = state.surface ?? 'auto', offset = state.offset ?? 0;
      const hit = surface === 'plane' ? null : surfacePoint(point.x, point.y, offset);
      if (!hit && surface === 'surface') return notify('贴面模式请从可见的参考网格上起笔');
      const z = screen(center).z - (state.depth ?? 0) * size / 100 / (camera.far - camera.near);
      drag = { kind: 'draw', role: state.role, layerId: layer.id, pieceId: piece.id, color: layer.color,
        samples: [hit ?? world(point.x, point.y, z)], surface, onSurface: !!hit, offset, z,
        smoothing: state.smoothing ?? 50, shift: new THREE.Vector2() };
    }
    if (!drag) return;
    drag.pointerId = event.pointerId;
    drag.last = point;
    canvas.setPointerCapture(event.pointerId);
    refresh();
  });

  /**
   * 在原来的视深拖动锚点或手柄。锚点平移时带动两柄，拖柄时保持另一侧共线。
   * Args: point 为本次鼠标位置，snap 表示按住 Ctrl 重新吸附网格。
   * Returns: 无。
   */
  function editPoint(point, snap) {
    const { grip, start, original, edge, offset } = drag;
    const { index, knot } = grip;
    const from = new V().fromArray(original, index);
    const delta = point.clone().sub(start);
    const x = grip.point.x + delta.x, y = grip.point.y + delta.y;
    let moved = snap && !index ? surfacePoint(x, y, offset) : null;
    moved ??= world(x, y, grip.point.z);
    const k = edge.knots[knot];
    if (index === 0) {
      const shift = moved.sub(from);
      for (const j of [0, 3, 6]) new V().fromArray(original, j).add(shift).toArray(k, j);
    } else {
      moved.toArray(k, index);
      const anchor = new V().fromArray(k);
      const other = index === 3 ? 6 : 3;
      const length = new V().fromArray(original, other).distanceTo(anchor);
      const axis = moved.clone().sub(anchor);
      if (axis.lengthSq() > 0) anchor.addScaledVector(axis.normalize(), -length).toArray(k, other);
    }
    drag.changed = delta.length() >= 0.5;
    refresh();
  }

  canvas.addEventListener('pointermove', event => {
    if (!drag || event.pointerId !== drag.pointerId) return;
    const point = cursor(event);
    if (drag.kind === 'draw') {
      const events = event.getCoalescedEvents?.();
      if (events?.length) for (const e of events) sample(cursor(e), false);
      else sample(point, false);
      return;
    }
    if (drag.kind === 'edit') return editPoint(point, event.ctrlKey);
    const { x, y } = point.clone().sub(drag.last);
    if (drag.kind === 'pan') {
      const shift = new V(-x * pixel, y * pixel, 0).applyQuaternion(camera.quaternion);
      camera.position.add(shift);
      target.add(shift);
    } else {
      // 在相机局部轴绕转，俯视起步也可自由越过极点。
      const q = camera.quaternion.clone().multiply(new THREE.Quaternion().setFromEuler(
        new THREE.Euler(-y * 0.007, -x * 0.007, 0, 'YXZ')));
      const distance = camera.position.distanceTo(target);
      camera.position.set(0, 0, distance).applyQuaternion(q).add(target);
      camera.up.set(0, 1, 0).applyQuaternion(q);
    }
    drag.last = point;
    updateCamera();
  });

  canvas.addEventListener('pointerup', event => {
    if (!drag || event.pointerId !== drag.pointerId) return;
    if (drag.kind === 'draw') sample(cursor(event), true);
    if (drag.kind === 'edit') editPoint(cursor(event), event.ctrlKey);
    const done = drag;
    drag = null;
    refresh();
    const { layerId, pieceId } = done;
    if (done.kind === 'draw' && done.samples.length >= 2) {
      const lift = done.departure > 0
        ? liftStroke(done.samples, done.departure, new V(0, 0, 1).applyQuaternion(camera.quaternion), size)
        : null;
      const knots = fitKnots(done.samples, pixel, done.smoothing, lift);
      if (done.samples[0].distanceTo(done.samples.at(-1)) < pixel * 0.5) return notify('请从根端画向不同的梢端');
      commit({ type: 'draw', layerId, pieceId, edge: createEdge(done.role, knots) });
      if (done.ended) notify('笔迹已停在网格轮廓，切换自动模式可延伸到空间');
    } else if (done.kind === 'edit' && done.changed) {
      try { validateKnots(done.edge.knots); }
      catch (error) { return notify(error.message); }
      commit({ type: 'update', layerId, pieceId, edge: done.edge });
    }
  });

  /**
   * 丢弃当前手势的未提交预览。
   * Args: 无。
   * Returns: 无。
   */
  function cancel() {
    if (drag && canvas.hasPointerCapture(drag.pointerId)) canvas.releasePointerCapture(drag.pointerId);
    drag = null;
    refresh();
  }
  canvas.addEventListener('pointercancel', cancel);
  canvas.addEventListener('lostpointercapture', () => { if (drag) cancel(); });
  canvas.addEventListener('keydown', event => {
    if (event.key === 'Escape') cancel();
    if (event.key.toLowerCase() === 'f' && !event.ctrlKey && !event.metaKey && !drag) {
      event.preventDefault();
      event.stopPropagation();
      fit();
    }
  });
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    if (drag) return;
    const point = cursor(event);
    const before = pixel;
    camera.zoom = clamp(camera.zoom * Math.exp(-event.deltaY * (event.deltaMode === 1 ? 0.045 : 0.0015)), 0.04, 160);
    const after = viewSize / height / camera.zoom;
    const shift = new V(point.x - width / 2, height / 2 - point.y, 0)
      .multiplyScalar(before - after).applyQuaternion(camera.quaternion);
    target.add(shift);
    camera.position.add(shift);
    updateCamera();
  }, { passive: false });

  /**
   * 导出与当前可见画面一致的 PNG 预览。
   * Args: 无。
   * Returns: PNG data URL。
   */
  function capture() {
    if (frame) { cancelAnimationFrame(frame); draw(); }
    return canvas.toDataURL('image/png');
  }

  /**
   * 结束画布的帧请求、尺寸监听和 GPU 资源占用。
   * Args: 无。
   * Returns: 无。
   */
  function dispose() {
    observer.disconnect();
    cancelAnimationFrame(frame);
    if (model) release(model);
    for (const material of depthMaterials.values()) material.dispose();
    wireMaterial.dispose();
    depthTarget.dispose();
    renderer.dispose();
    canvas.remove();
  }

  const observer = new ResizeObserver(resize);
  resize();
  observer.observe(container);
  return { loadModel, refresh, setView, fit, dispose, getView, setCamera, capture };
}
