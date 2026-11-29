# 给单张全景做质量体检（Order 25）

在已安装 Looma Studio 源码环境的项目根目录运行以下命令。单图体检只在本机读取像素，不需要模型、GPU、原始相机照片或参考图；请使用**新的或空的**输出目录。

```powershell
python -m looma audit outputs/order10-outpaint-20261128/results/garden_full_outpainted.png --output-dir outputs/audit-garden
```

双击 `outputs/audit-garden/quality_certificate.html`。先看总分徽章，再展开低分维度，按报告中的原图坐标放大复核。暖色叠加表示局部响应；框和编号对应最强的几处候选区域，**不是像素级分割**。证书不加载外部资源，可按 Ctrl+P 打印。若在非 Windows 系统生成中文 PNG，请先安装 Noto Sans CJK 等中文字体。另有方便发送的 `quality_audit_card.png` 和保留原始观测的 `quality_audit.json`。分享前检查画面内容：证书和体检卡均含成片预览，不做匿名化。

## 分项与修复顺序

各轴范围均为 0–100，越高越好。综合为响应分的固定加权平均，不是“合格概率”。处理顺序应以用途为准：例如全景测量优先复核歪斜；保留画幅优先处理边界。修复一个维度不保证其他维度一起上升。

| 维度（JSON 键） | 低分时先检查 | 可尝试 |
|---|---|---|
| `structural_continuity` | 缝两侧的硬边或轮廓错台 | 检查局部对齐，再用避障切缝和多频段融合 |
| `ghost_free` | 同一台沿、行人或树枝是否出现双轮廓 | APAP、改走避开运动物体的缝 |
| `photometric_uniformity` | 跨条带的亮度、色温阶跃或四角共同变暗 | 匹配曝光和白平衡，再复核自然光照 |
| `sharpness_consistency` | 左右同类纹理是否一侧虚焦 | 选择清晰源片，减少重复重采样 |
| `geometric_uprightness` | 建筑竖线是否真应竖直，画幅边沿是否波动 | 对照现场，尝试波浪拉直或水平校正 |
| `border_integrity` | 边缘空洞、背景黑色与有效区域掩膜 | 保留有效像素补边，或明确接受裁剪损失 |

高对比建筑边缘可能像接缝，周期性纹理可能像重影；天空、雾景或缺乏竖线也会减少证据。大图的非边界特征在缩小后的分析画布上测量，原生像素级缺陷可能漏检。没有标注的场景不要用总分冒充独立真值排名。

上述六项的固定权重依次为 20%、20%、16%、14%、12%、18%。总分从高到低按 92 / 85 / 75 / 60 分划为 S / A / B / C / D；阈值是工程约定，不是以历史 LPIPS 拟合的。读分前先看 `limited_dimensions` 和 `details[维度].status`：没有可用高频结构或清晰度纹理时给中性占位分 50；缺竖线时几何项以 50 为基准，再扣画幅波浪分。**证据不足不等于发现了缺陷。** 全无有效支持时不作内容判断，成片整体记为 D。

## 正确使用掩膜和前后对比

- `--valid-mask` 接受与**当前成片**同尺寸的黑白图，非零为有效，优先于推断。缺省只将从画布外框可连通的近黑像素视为缺失；夜景或黑色前景接触画边时应提供掩膜。
- `--seam-mask` 用同尺寸黑白图指出本次要检查的拼缝区域，主要影响结构连续性。不能用真值误差图充当接缝掩膜。
- 补边前后可以分别提供掩膜。不要把补边前的旧有效掩膜直接套在补边后，否则新增像素仍会算作无效。没有可信的有效掩膜时，保留默认推断并记录此限制。
- 不要把裁剪、换视野带来的高分解读为同一内容得到改善。做排序时应优先在同场景、同画幅、同取样尺度下比较。

```python
from xiyuan_mvp.image_io import read_image
from xiyuan_mvp.pano_quality_audit import audit_panorama_pair

# before.png 和 after.png 为同一次修复的成片，不需要也不接受真值图。
pair = audit_panorama_pair(read_image("before.png"), read_image("after.png"))
print(pair["overall_delta"], pair["deltas"])  # 正数 = 此项改善
```

## 复核实验，而不把历史指标喂给体检器

复核需要项目开发环境中的 SciPy 和 scikit-image。PowerShell 中在项目根目录运行：

```powershell
$env:PYTHONPATH = (Get-Location).Path
python scripts/run_order25_quality_audit.py
```

对照[量化记录](../outputs/order25-quality-audit-20261128/quality_audit_report.json)、[逐成片 CSV](../outputs/order25-quality-audit-20261128/quality_audit_metrics.csv)、[双卡与方法分布](../outputs/order25-quality-audit-20261128/quality_audit_showcase.png)和[离线样例证书](../outputs/order25-quality-audit-20261128/sample_quality_certificate.html)。真实实拍、受控有真值的拼接结果、从历史展板提取的预览不能视为同一类证据。解读 Spearman 或成对一致率时，同时查看所配对的样本、质量方向、并列和可比对数。相同场景的多个方法不是独立场景样本。

### 冻结证据说明

以下读数取自上述 JSON 的 `rankings`。每个场景分别计算分数与**负损失**的 Spearman ρ，再平均；一致分子、分母只统计同场景可分出胜负的成对比较。两组 T4 数据部分重叠，不合并样本数。

| 比较对象 | 体检项 / 对照 | 场景内平均 ρ | 成对一致 |
|---|---|---:|---:|
| Order 8，8 个受控场景 × 3 种传统融合，原生整图 | 总分 / T4 接缝 LPIPS | 0.000 | 11 / 24 |
| 同一批原生整图 | 结构连续性 / T4 接缝 LPIPS | 0.512 | 16 / 21（另有 3 对并列） |
| Order 8，4 个受控场景 × 5 种传统及 AI 方法，等尺度局部裁窗 | 总分 / 对应原图 T4 接缝 LPIPS | 0.500 | 29 / 40 |
| Order 1，5 组实拍 × 3 种融合，等尺度局部裁窗 | 抗重影 / 全重叠区梯度残差代理 | 0.000 | 7 / 14（另有 1 对并列） |

**结论：可作定位和复核依据，不能代替真值排序。** 五组实拍内容分别注入双曝光、旋转后，相应维度均在 5/5 组下降并给出建议；亮度阶跃虽然均触发了曝光建议，但仅 1/5 组较原图降分，说明天然光照和场景边缘会掩盖新增缺陷。未把受控注入计为真实算法故障。

完整实拍 railtracks 做本地补边后，边界 26.77 → 100，总分 45.27 → 66.13；抗重影反而下降 0.93。Order 10 五组原生补边前图未随仓库分发；报告另列同尺度、同标线的展板前后对照和无标线条带，不能将这些行解读为原生整图重测。
