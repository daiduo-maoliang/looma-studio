# 从环拍照片导出可离线环视的全景

这是**源码 CLI** 功能，不是旧版桌面发布包的按钮。使用项目 Python 环境（NumPy、OpenCV、SciPy）。运行与查看均不需要联网。拍摄时固定光心，沿同一方向转动相机；留出可辨认的纹理重叠，最后一帧也要与第一帧重叠。使用针孔图像，鱼眼/明显畸变的原片应先标定去畸变。

### 1. 拼接并导出

以下 PowerShell 命令从项目根目录执行。假设输入在 `ring/`，文件名按拍摄顺序补零，如 `001.jpg`、`002.jpg`。指定一个新的输出目录；默认从匹配中估计焦距，已知**水平**视场角时可加 `--fov-deg`（度）。

```powershell
$photos = @(Get-ChildItem ./ring -Filter '*.jpg' -File | Sort-Object Name | ForEach-Object FullName)
python -m xiyuan_mvp.cli @photos --spherical-360 --output-dir outputs/my-ring `
  --pano-width 2048 --export-viewer-html outputs/my-ring/view.html `
  --export-tiny-planet outputs/my-ring/planet.png
```

| 输出 | 用途 |
|---|---|
| `equirectangular.png` | 整个 360° × 180° 经纬度画布，保留未覆盖区域 |
| `coverage.png` | 白色为有来源像素，黑色为未观测；请用它区分黑色物体与缺失数据 |
| `spherical.json` | 全局旋转、像素焦距以及匹配、平差、闭合、边界与耗时指标 |
| `view.html`、`planet.png` | 指定两个导出选项时产生的交互查看器和立体投影图 |

只拍一排不会覆盖天顶和地底；只拍半圈也不会凭空得到另一侧。支持部分覆盖不等于检测到真实环回，缺少有效首尾观测时不能把闭合误差解释为零。近景视差、移动人物、低纹理和重复纹理都会影响旋转估计。本模式不执行生成式补边，不混用旧版 `--projection`、`--outpaint` 或 AI 修缝参数。

全图配对开销随帧数近似平方增长；融合会为每张输入保存投影图和掩膜。内存不足时先调低
`--pano-width`：在帧数不变时，宽度减半约可将球面图层的像素数降为四分之一。

### 2. 双击 HTML 查看

HTML 内嵌高质量 JPEG、样式与着色器，只发送这一份文件即可。默认是透视环视：拖动或用方向键改变方向，滚轮、双指或键盘 ± 缩放。选择「小行星」或「展开图」切换投影，「巡航」开关慢速水平旋转，「复位」或双击恢复初始视角。「信息」显示元数据；HUD 显示当前渲染器、角度与 FOV。WebGL 不可用时自动切到较低分辨率的 Canvas 2D，仍可切换三种投影。

如已有等距柱状图，可跳过重算；查看器仅嵌入传入的像素和元数据，不拷贝原始 EXIF：

```python
from xiyuan_mvp.image_io import read_image
from xiyuan_mvp.pano_viewer_export import export_spherical_viewer_html

img = read_image("outputs/my-ring/equirectangular.png")
export_spherical_viewer_html(img, "outputs/my-ring/offline.html", title="环拍全景")
```

安装了 PySide6 QtWebEngine 的开发环境可运行 `python scripts/check_order16_viewer.py`（`PYTHONPATH` 指向项目根）。该检查分别读取 WebGL 和禁用 WebGL 后的真实浏览器帧缓冲像素，验证模式切换和离线请求；不以合成色卡衡量拼接质量。

### 3. 复现与判读基准

在工作树根目录执行 `python scripts/run_order16_spherical360.py --source-root <素材仓库根>`。
脚本不下载数据，也不改动素材仓库。需有 Order 7 的 `scenes/{garden,building}/final.png`
高清底图，以及 `data/gpt-fusion-library/originals/ges/Dataset/` 下 SantaMaria-all 和
Building-4 的实拍原片。源文件清单、SHA-256、虚拟相机位姿、扰动种子和解算结果均归档在
[实验报告](../outputs/order16-spherical-360-20261128/spherical_360_report.json)。
全周重采样不是现场全周拍摄；实拍的两组图只按观测范围评分。

- **配准：** 基线只匹配相邻帧；BA 用所有通过验证的重叠边。两者均可独立估计焦距、
  执行同一地平线校正。报告在相同的特征点集合上计算双向像素 RMSE，另外用未参与匹配的规则网格和已知虚拟相机真值评价。
- **闭合：** 比较估计与观测的首尾相对旋转，不要求两台相机朝向相同。`loop_error_px` 是角差 × 焦距，
  不是把首尾画幅的像素直接相减。实拍组即便有首尾重叠，也未必覆盖完整一圈。
- **拼缝：** 固定 BA 姿态比较平面羽化与环形拼缝；亮度跳变保留真实纹理的对比度。
  `relocated_cut_mae_dn` 把同一经线移到画布内部后再次渲染，比较切线附近相同方向的像素，
  用来区分边界算法引入的变化与场景自身的明暗变化。
- **地平线：** `horizon_roll_deg` 是拟合参考平面对输出坐标的残余倾角。
  对这个参考归零不等于知道真实重力；只有合成环的 `gravity_tilt_deg` 有独立真值。

在 Python 中，`stitch_spherical_360(images, focal_px=...)` 接受 BGR 数组和可选的标量或
逐帧像素焦距。输出矩阵 `R_i` 把相机坐标（右、下、前）映到世界坐标。对第 i 帧的匹配点
`(u,v)`，以图像中心为主点，单位视线为 `b_i = normalize([u-cx, v-cy, f_i])`。
平差固定第一帧，优化其余帧的李代数增量；每对匹配的三维残差为
`sqrt(f_i*f_j) * (R_i b_i - R_j b_j)`，使用 Soft-L1 鲁棒核。自由焦距采用共享的对数比例，
与解析的稀疏姿态雅可比联立求解。平差目标是球面方向差，报告中的 RMSE 则在原始传感器像素上双向重投影计算。

渲染使用像素**中心**对应的球面方向：第一列与最后一列是相邻方向，而不是同一条经线。
拼缝在缩小的周期图上逐对做颜色／梯度最小割；多频段金字塔在每层按掩膜归一化并沿经度环绕。
不会把边缘强行复制为相同像素，也不会跨极点混合。

[量化 CSV](../outputs/order16-spherical-360-20261128/spherical_360_metrics.csv) ·
[全景、极投影及接缝放大图](../outputs/order16-spherical-360-20261128/spherical_360_overview.png) ·
[实拍离线查看器](../outputs/order16-spherical-360-20261128/viewer_demo.html)（下载 HTML 后本地打开）。
