# Order 17：8K 拼接计算与变形区细节补偿

在配置中打开所需功能；省略本节等同于三个开关均关闭。

```yaml
perf_engine:
  fast_hierarchical_seam: true
  tiled_multiband: true
  detail_enhance_warped: true
```

前两项任意一项为真，双图管线即选择最优切缝 + 多频段融合。仅开第一项会替换寻缝器，仅开第二项会保留原 GraphCut。多图序列在每次合并时使用相同开关。细节补偿可单独启用；有所有权图时锁定归属 A 的像素，没有所有权图时保守地锁定 A 的整个有效支撑。已保存的底图不能在变更开关后静默重用，以免重复锐化或套用旧蒙版。

## 直接调用

```python
from xiyuan_mvp.perf_engine import (
    StageProfiler, fast_hierarchical_optimal_seam, tiled_multiband_blend,
)
from xiyuan_mvp.seam_detail_enhancer import enhance_warped_overlap_detail

# a、b：已配准的 uint8 BGR 画布；ma、mb：同尺寸二维有效像素蒙版。
p = StageProfiler()
with p.stage("seam"):
    oa, ob, seam = fast_hierarchical_optimal_seam(a, b, ma, mb, band=24)
with p.stage("blend"):
    base = tiled_multiband_blend(a, b, ma, mb, oa, levels=5, tile_size=512)
out, audit = enhance_warped_overlap_detail(
    base, oa, ob, (ma != 0) & (mb != 0), return_info=True)
```

- **寻缝。** 用色差及梯度差对齐代价，在重叠支撑内做跨行 DP。粗尺度求解使用面积抗混叠，再在原尺度走廊求解。它不是对任意画面的全局最优保证：对称障碍物可能产生两条同样合理的绕行路线。复杂支撑上，窄带不连通时尝试原分辨率求解；仍无贯穿路径则退回二维 GraphCut。
- **融合。** `levels` 包含原始频带，范围 4–6。tile 原点对齐最粗金字塔格点；正常画布的 halo 为 `2**(levels+1)`。只有输出按整张画布分配，浮点金字塔和临时标签均以 tile 为单位。输入和输出本身仍随画布增大。桌面完整流程另保留羽化与 Poisson 对照，不应将内核内存报告解释成整个 GUI 的内存上限。
- **锐化。** 支撑区域内的 Tenengrad / Laplacian 统计量只是模糊失配线索，不是同场景真值。区域差异可能来自景物而非重采样；两类证据不足时不增强。增强量从羽化边界渐入，每个通道都约束在原始局部极值内。该约束不能证明所有观看条件下都无感知伪影。
- **线程和内存。** `parallel_extract_features` 返回与输入同序的关键点和描述符；外层线程池与 OpenCV 内部线程可能争用。库不更改应用全局线程数。Windows 读取真实工作集与内核进程峰值；Linux 使用 procfs 和 `resource`。阶段峰值结合定期采样与新增内核高水位，低于此前高水位的极短尖峰可能漏采。

## 重现实验

在工作树根目录使用共享 venv：

```powershell
$env:PYTHONPATH = (Get-Location).Path
$py = (Resolve-Path '..\..\.venv\Scripts\python.exe').Path
& $py scripts/run_order17_perf_superres.py --repeats 3
$env:QT_QPA_PLATFORM = 'offscreen'
& $py -m pytest -q
```

库中缺失的公开照片按仓库清单的固定 revision 与 SHA-256 下载到当前工作树；原图不随提交分发。实验 A 每一档均从同一真实全景裁剪缩放、构建有亚像素错位及曝光差的两张输入。两个内核单独进程运行，**不含配准、解码、写盘及质量计算**。对比基线是同一代价函数的全分辨率 DP 与同一融合核的单块整画布金字塔，并非旧版默认算法。SSIM 采用全幅灰度 7×7 有效窗口，MAE/PSNR 采用 BGR 像素；另有固定所有权的对照以分离分块误差。实验 B 固定 OpenCV 内部线程并校验有序关键点及描述符；实验 C 明确区分有真值的受控重投影与无真值的独立拍摄图对。

原始试次、汇总值和图表均在 [交付目录](../outputs/order17-perf-superres-20261128/)。
