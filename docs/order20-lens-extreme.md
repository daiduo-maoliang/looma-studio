# Order 20：双图镜头矫正与极端匹配

要在现有双图拼接流程中启用，保存以下 YAML 覆盖配置，传给 CLI 的 `--config`。两个开关互不依赖。镜头标定需要 SciPy（源码安装可用 `pip install ".[lens]"`）；极端匹配只需要 OpenCV 和 NumPy。两者均不需要模型权重或云服务。

```yaml
registration:
  auto_lens_undistort: true
  extreme_matching: true
```

也可直接运行 `python -m xiyuan_mvp.cli a.jpg b.jpg --auto-lens-undistort --extreme-matching --output-dir outputs/pair20`；输出目录需为空。

### 使用哪种标定？

- **建筑单张**：`estimate_radial_distortion_single(img)` 从 Canny 边缘和 LSD 切线追踪长线，以去畸变后各点到拟合直线的正交距离估计参数。留出整条边缘验证；穿过光心的线不能约束径向模型。
- **双张重叠照片**：`estimate_radial_distortion_pair(a, b)` 同时估计两张图共享的径向参数和 B→A 的单应性，不依赖建筑直线。训练与留出的匹配点分离，比较的是同一组留出点在传感器上的像素误差。不同镜头可显式指定 `shared=False`，分别取 `(k1, k2)` 和 `(k1_b, k2_b)`。开关接入的是共享参数双图策略，而非两次独立的单图估计。
- **证据不足**：检验空间覆盖、独立观测、模型可逆性和误差改善。若解压在优化区间的边界上，即使误差下降也不采用：区间只是搜索限制，不是传感器测量值。拒绝时返回精确零系数。`accepted`、`reason`、`support` 以及 `before_rmse/after_rmse` 用于解释决策；拒绝时后一个数是候选解的误差，不是已应用的改善。

```python
from xiyuan_mvp.lens_undistort import estimate_radial_distortion_pair, undistort_image_radial
from xiyuan_mvp.extreme_matching import match_extreme_pair

fit = estimate_radial_distortion_pair(a, b)  # a、b 是 uint8 图像
ua = undistort_image_radial(a, fit.k1, fit.k2)
ub = undistort_image_radial(b, fit.k1_b, fit.k2_b)
match = match_extreme_pair(ua, ub)
if match.success:
    H = match.homography_b_to_a         # 从矫正后的 ub 到 ua
    inliers_a = match.pts_a[match.inlier_mask]
```

**坐标与视野。** 模型为前向 Brown 径向模型，负 `k1` 表示桶形；以图像中心为光心，以像素中心间对角线的 0.75 倍为归一化长度。系数不能直接当成某一设备以焦距归一化的 OpenCV 标定值。输出尺寸不变：`keep_fov=True` 容纳原视野，可出现无效边缘；`False` 放大裁切到全有效矩形；`None` 保持原像素尺度，与 `undistort_points_radial` 的坐标直接对应。配准适配器同步变换有效掩膜，不把夜景中的黑色像素当成无效。自动矫正后的 `RegistrationResult.image_a/b`、内点、H 以及可选的外部对照 H 均在**矫正图**坐标系中。`estimate_registration` 的证据用 `warp_registration` 重放时应传**原图**，不要传已矫正的图。

### 匹配与可观测性

`match_extreme_pair` 先尝试 RootSIFT、双向近邻比值检验及 MAGSAC；弱光或支持不足时再以 CLAHE、Gamma 和局部照度归一化提取候选；仍不足或检测到各向异性/大比例变化时启用有限的仿射视图。重复方向和视图的重合观测只投一票。未通过几何检验时返回 `success=False, homography_b_to_a=None`，而不是单位矩阵。`diagnostics["stages"]` 是实际尝试记录，`stage` 是选中的结果；内点 RMSE 在原输入分辨率，不能替代独立角点真值误差。配置中的 `extreme_matching` 替换 SIFT 路径，不覆盖显式 LoFTR。

共心径向镜头加单应性不是鱼眼、偏心切向畸变、非刚性运动或大视差的通用模型。相同机位没有足够标定约束；极暗区域丢失了光子信息时，提高对比度也不能恢复真实结构。分级可以省去不必要的仿射模拟，不保证任意高清图像的固定处理时延。本开关针对双图，不改变多相机全景求解器。

### 基准复现

从仓库根目录、已激活的项目 Python 环境中执行：

```powershell
$env:PYTHONPATH = (Get-Location).Path
python scripts/run_order20_lens_extreme.py --fetch
```

首次运行按 `data/research-cases.json` 中的固定版本获取图像并校验 SHA-256。已备齐缓存可省略 `--fetch`，离线重跑。以[逐组 JSON](../outputs/order20-lens-extreme-20261128/lens_extreme_report.json) 和 [CSV](../outputs/order20-lens-extreme-20261128/lens_extreme_metrics.csv) 为准；成对比较时区分真实照片派生的**受控视图**与**独立拍摄的原生双帧**。前者有已知的附加畸变或视角真值，后者没有原生镜头参数真值，不能混算误触发率或角点误差。

报告中 `cap1`、`cap2` 是截断升级路径后的实跑结果，不是根据完整引擎倒推的数字。`truth_inliers` 还要通过独立几何真值检验和像素位置去重，与描述子匹配数不同。角点误差为空表示没有可用 H；比较误差时应在同一批返回 H 的图对上配对，并另列全样本成功率。重叠区域的指标口径和渲染细节见[实验说明](../scripts/order20/README.md)。

B 的对比对象是**整套策略**，不是固定特征预算只替换描述子的实验：标准 SIFT 使用项目的 8000 特征上限、0.75 比值阈值和 4 px RANSAC；增强引擎使用独立接口的默认预算、0.80 双向比值和 3 px MAGSAC。各增强截断组使用相同设置。接入 CLI 时引擎会尊重 YAML 里的 `ratio_test` 和 `ransac_threshold`，需要复现表格请用基准脚本。

若只检验单图法能否区分长直线与无结构纹理，运行 `python scripts/check_order20_plumb.py`。它遍历仓库自带的 CC0 砖墙、草和碎石照片，结果单独保存为 [plumb_texture_check.json](../outputs/order20-lens-extreme-20261128/plumb_texture_check.json)，不加入主基准的成功率。

**已知反例。** 受控 Building 视图的单图直线法虽通过残差守卫，但高估了注入的枕形畸变。曲线变直不足以证明镜头参数正确；有重叠帧时优先用双图策略。另一个原生铁路双拍样例曾出现留出点误差下降、参数触及边界、重新拼接误差反而增加的情况：[修正前诊断](../outputs/order20-lens-extreme-20261128/pre_guard_audit.json) 单独保留，未计入最终指标。当前版本会拒绝这类边界解，但仍不能把强视差下的 H 残差当作相机标定真值。
