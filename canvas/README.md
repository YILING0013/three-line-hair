# 三维画布

用浏览器打开 `index.html` 就能用，不用安装，也不用联网。需要支持 WebGL 2。

- **打开画好的头发：** Ctrl+O，选 `hair.py make` 导出的 `.nib3d`。也可以先拖入头模 `.glb`，再从左上角菜单导入 `.curves.json`。
- **改：** 按 `V` 点选曲线，拖锚点改位置，拖手柄改弯度。按住 Ctrl 拖会吸附到头上。
- **画新的一束：** 按 `N` 新建一片，再按 `P`，从发根往发梢依次拖出边线 A、边线 B、厚度边。
- **看：** 右键旋转，中键平移，滚轮缩放。`1` 正面、`3` 右视、`7` 顶视、`0` 斜视，`F` 适应视窗，`D` 显隐厚度边，`X` 看被挡住的线。
- **拿回去转：** 点「导出曲线」，再运行 `python hair.py make 导出的.curves.json --head 头.glb`。

改源码：装好 Node.js，在 `src` 里运行 `npm install` 和 `npm run build`。

画布改自 [Nibelle Studio](https://github.com/luern0313/Nibelle-Studio)（MIT，luern0313），三维显示用 three.js（MIT）。许可原文在 `licenses/`。
