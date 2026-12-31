使用前必读：
- HairMesh插件自带曲线网格数量调整，如果面数太多你让AI使用低面数曲线转网格；
- 针对内部头发层，刚开始用发片制作是最快的，后续你可以让AI重拓扑一遍做成单面片，既能保形也能节省资源消耗；
- 拓扑很简单，做好内层后，告诉AI在整体内层按法线方向采样点并将一个面片套上去，顶点对齐法线方向即可；
- 本skill只针对初期快速产出可用且相对质量较高的动漫角色发片，后续优化调整请自行处理；

# 三条线画头发

让 AI 照着一张参考图，用三维曲线给角色画头发，再转成面片。

一束头发只有三条线：两条轮廓，一条厚度。AI 把线画好，HairMesh 插件把线转成发片。哪里不满意就改那几条线，重新转一次，不用碰网格。

![同一头高马尾：参考图、画的线、转出的面片](images/overview.jpg)

## 它怎么工作

三个角色，各管一件事：

1. **画的**：看参考图，在空间里画线。
2. **主会话**：把线转成 HairMesh 工程，出图。
3. **审的**：看图挑毛病，说清楚是哪几束、怎么改，意见转回给画的。

来回两三轮。审的那份资料里写了第一稿通常坏在哪：露头皮、像布片、里层像泳帽、发根像贴上去的，还有对应的改法。这些都是做上面那头高马尾时，一轮一轮改出来的。

## 里面有什么

- **`SKILL.md`** 给主会话看的：怎么准备，怎么派人，怎么转。
- **`references/画线.md`** 给画的看：三条线怎么画，用什么工具。
- **`references/审稿.md`** 给审的看：看哪里，坏在哪，怎么改。
- **`hair.py` 和 `hairkit/`** 画线工具包：画曲线、转面片、出图、和参考图并排对照。
- **`canvas/`** 浏览器里的三维画布，打开 AI 画的线，拖一拖就能微调。
- **`examples/`** 一头画好的高马尾和一个头模。

## 怎么用

1. 把整个文件夹放进 AI 工具的技能目录，保持文件夹名 `three-line-hair`：
   - Claude Code：`~/.claude/skills/three-line-hair`
   - Codex：`~/.codex/skills/three-line-hair`
2. 安装依赖：`pip install -r requirements.txt`（Python 3.9 以上，不需要显卡）
3. 下载 [HairMesh 1.2.0](https://github.com/riel-gab/hairmesh/releases/tag/v1.2.0) 的 zip，放进 `plugin/`，不用解压。转换不需要装 Blender。
4. 准备一个头模（GLB，脸朝 +Z）和一张参考图，有正面、侧面、背面最好。
5. 跟 AI 说：

   > 用 three-line-hair，照着这张参考图给这个头模画头发。

不支持技能的 AI 也能用，让它先读 `SKILL.md`。

看完成品哪里不对直接说，比如「侧面露头皮了」「刘海太整齐，像布片」。它会找到那几束去改。

## 拿到什么

- `.hairmesh` 插件工程，带着头模。在装了 HairMesh 的 Blender 里导入，改线网格就跟着变。
- `.glb` 面片，一个图层一个物体，带 UV，直接导进三维软件或游戏引擎。
- `.nib3d` 用 `canvas/index.html` 打开，手动调线。
- `.curves.json` 纯曲线，改完可以重新转。
- 素模、拆层、三渲二三张预览图。

## 来源

- 发片由 [HairMesh](https://github.com/riel-gab/hairmesh) 转换（GPL-3.0，作者 Riel，移植自 catarackta 的 Stylized HairMesh Creator）。插件不附带在这里，需要自己下载。
- 三维画布改自 [Nibelle Studio](https://github.com/luern0313/Nibelle-Studio)（MIT，luern0313），三维显示用 [three.js](https://github.com/mrdoob/three.js)（MIT）。许可原文在 `canvas/licenses/`。

## 许可

本项目用 [MIT 许可证](LICENSE)。`canvas/` 里的第三方代码按各自的许可。
