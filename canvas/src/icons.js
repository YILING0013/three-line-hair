// 延续原工作台的 24 单位描边图标，工程名、图层名不进入 SVG。
const paths = {
  check: "M5 12l5 5L19 7",
  down: "M6 9l6 6 6-6", right: "M9 6l6 6-6 6", close: "M6 6l12 12M18 6 6 18",
  external: "M6 18 18 6 M6 6h12v12",
  folder: "M3 8V5h6l3 3h8v3 M2 10h20l-3 10H4Z",
  save: "M4 3h13l4 4v14H3V3Z M7 3v6h9V3 M7 21v-8h10v8",
  export: "M12 3v12m-4-4 4 4 4-4 M4 16v4h16v-4",
  sidebar: "M3 4h18v16H3Z M15 4v16", plus: "M5 12h14M12 5v14",
  fit: "M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5",
  pointer: "M5.5 2.7v16l4.8-4.5 3 7 3-1.3-3-6.9 6.3-.3Z",
  pen: "M3 21l3.2-13.1L14 5l5 5-2.9 7.8Z M13.3 5.7 16 3l5 5-2.7 2.7 M3 21l6.4-6.4 M13 13a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  orbit: "M16.8 12c0 5.4-2.2 10-4.8 10s-4.8-4.6-4.8-10S9.4 2 12 2s4.8 4.6 4.8 10Z M19 8.5c2 .9 3 2.1 3 3.5 0 2.6-4.6 4.8-10 4.8S2 14.6 2 12c0-2.5 4.6-4.8 10-4.8h1 M10 5l3 2.2-3 2",
  grid: "M6 5h12l4 14H2Z M10 5 9 19 M14 5l1 14 M5 9h14 M4 13h16",
  xray: "M4 3h16v18H4z M4 17l4-3M10.5 12l3.5-2.5 M16.5 8l3.5-2 M1 19l3-2 M20 6l3-2",
  rename: "M4 16 16 4q1-1 2 0l2 2q1 1 0 2L8 20l-5 1z M14 6l4 4 M13 20h8",
  new: "M5 2h9l5 5v15H5Z M14 2v6h5 M9 14h6 M12 11v6",
  classic: "M3 4h18v16H3Z M6 16q4-9 6-5t6-3",
  spark: "M10 5Q9 13 2 14q7 1 8 8 1-7 8-8-7-1-8-9Z M18 2v7 M14.5 5.5h7",
  undo: "M9 5 3 11l6 6 M4 11h10q7 0 7 8",
  redo: "M15 5l6 6-6 6 M20 11H10q-7 0-7 8",
  box: "M3 7l9-5 9 5v10l-9 5-9-5Z M3 7l9 5 9-5 M12 12v10",
  boxIn: "M3 7l9-5 9 5v6 M3 7v10l9 5V12L3 7 M12 12l9-5 M18 14v8 M14.5 17.5 18 14l3.5 3.5",
  mesh: "M3 7l9-5 9 5v10l-9 5-9-5Z M3 7l9 5 9-5 M12 12v10 M3 7l9 15 9-15H3",
  eye: "M2 12s3.7-7 10-7 10 7 10 7-3.7 7-10 7-10-7-10-7Z M15 12a3 3 0 1 0-6 0 3 3 0 1 0 6 0",
  hidden: "M2 12s3.7-7 10-7q2 0 4 .9M20 9l2 3s-3.7 7-10 7q-2 0-4-.9M4 15l-2-3M3 21 21 3",
  lock: "M5 10h14v11H5Z M8 10V7a4 4 0 1 1 8 0v3 M12 14v3",
  unlock: "M5 10h14v11H5Z M8 10V7a4 4 0 1 1 8 0 M12 14v3",
  layers: "M2 7l10-5 10 5-10 5Z M2 12l10 5 10-5 M2 17l10 5 10-5",
  layerPlus: "M2 7l10-5 10 5-10 5Z M2 12l10 5 M2 17l10 5 M18 13v9 M13.5 17.5h9",
  piece: "M3 21Q4 8 21 3 15 18 3 21Z",
  curve: "M2 17h4v4H2Z M18 3h4v4h-4Z M4 17C4 4 20 18 20 7",
  trash: "M3 6h18 M6 6l1 15h10l1-15 M9 6V3h6v3 M10 10v7 M14 10v7",
  keyboard: "M2 5h20v14H2Z M6 9h.5 M10 9h.5 M14 9h.5 M18 9h.5 M6 12h.5 M10 12h.5 M14 12h.5 M18 12h.5 M8 15h8",
  blank: "M3 7l9-5 9 5v10l-9 5-9-5Z M3 7l9 5 9-5 M12 12v10 M3 17l9-5 9 5 M12 2v10"
};

/**
 * 按名称生成工作台的线条图标。
 * Args: name 为内部图标名。
 * Returns: 可插入按钮的 SVG 字符串。
 */
export function icon(name) {
  return '<svg class="glyph" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="' + paths[name] + '"/></svg>';
}
