# Order 27 · 原题重放，而非新一轮盲测

先看 [五题总览](blind_5_failures_fixed_overview.png)，再在 [detail/](detail/) 查整窗 4× 原像素图。每张详图从左到右：原题基线、原题 AI、新版、实际位移模长（全题同一 0–24 px 色标）。[native/](native/) 是未加标记、未缩放的新版原题窗；[ablations/](ablations/) 是单图、不同几何底图及匹配器的消融，不参与择优。时间和所有数值见 [JSON](local_flow_report.json) 和 [CSV](local_flow_metrics.csv)。

## 两条输入路径

- **双图实拍**：配置顶层 `local_flow_align: true`；配合 `registration.warp_mode: apap`。顺序是配准、锚定 A 的光流检查、最优缝和多频段融合。开关默认关，仅支持双图。开启或关闭后必须重建底图再复用蒙版。流程不给非重叠区重新采样。
- **单张已有硬缝**：`snap_seam_corridor(image_bgr, seam_x)`。有可验证的重复内容才估计二维偏移，仅有唯一延续证据时只估计纵向偏移。证据不足返回原图。若原始左右照片仍在，使用 `align_hard_seam_halves(left, right, seam_x, overlap_px=..., symmetric=True)`；两边分摊位移。注意：此路径允许在**声明的缝走廊内**变形，不等同于双图通用路径的严格重叠区限制。
- 两个 API 均可从 `xiyuan_mvp.local_flow_align` 导入，不读取文件名、参考图、位移配方或题号。雅可比检查针对双线性采样网格的每个单元，而非只抽样节点。

## 测量口径与限制

- **q05–q07**：沿用 Order 2 的采集脚本，从库内素材重建观测并隔离参考图；合成底图、泊松、GT 的 PNG 均核对 Order 8 哈希。泊松裁剪和盲测 PNG 逐像素相同。原题 AI 中只有 q05、q07 是 GPT，q06 是 SD1.5+Canny+LCM8。另附 q06 旧 GPT 原生图集与原题的交集评分；没有补画图集外的行。整窗 SSIM/PSNR/MAE 不等于历史窄带分数，导数误差越低越好。**三题的可见改善来自原始双观测重拼，不是把老合成图的丢失纹理找回了。**
- **q09、q12**：两个主结果都使用与原档相同的本地 LoFTR 权重从原始照片重新匹配，核对估计出的全局 H；SIFT 两题均跑，未按题选最优。用锚图 A 的整数画布平移找回原题视窗，并校验窗内 A 像素；冻结 H 的重渲染必须逐像素等于旧盲测结果。几何指标只在新旧都有双观测的共同部分计算，黑边不算改善。对只有融合 RGB 的旧 GPT 图没有两套独立观测可算这两个指标，故留空。运行时间是单次 CPU 配准＋光流＋融合，不含素材下载、出图或消融。
- **q09**：可直接检查中央站台金属边缘的台阶；另有历史固定剖面的中位边缘差（像素）。**q12 是室外校园，不是室内走廊**；暗部树叶的观感变化远小于站台。保留原黑边；历史 H 加光流的结构 NCC 与 APAP 加光流相近，不能据此断言 APAP 对所有场景必要。
- **实验 B**：用 Order 8 的草地、砾石、铁轨、花园底材制成已知零几何位移的对照。两路曝光不同，另加固定种子读出噪声；与不启用光流的同一次切缝融合逐像素比较。它们是已对齐负对照，不是四组新的独立相机拍摄。

## 复跑

在本 worktree 根目录，使用项目共享 Python，设 `PYTHONPATH` 为根目录。纯 OpenCV 流程不需要模型；只有**重放历史 LoFTR 匹配器**才需要本地 PyTorch、Kornia 和已校验权重。

```powershell
$env:PYTHONPATH = (Get-Location).Path
# 仅首次准备公开实拍原图和历史匹配权重需要联网（可提前在本目录就位）：
python -m scripts.order27_real_pairs --fetch-public
# 以下推理、计分、出图均可断网运行，不调用 AI 图像服务：
python -m scripts.run_order27_local_flow_snap
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q
```

盲测原目录只读。发布文件不含模型、原始实拍照片、EXIF、绝对本机路径或用户投票记录。Jacobian 合格表示网格没有翻折，不保证所有直线仍为直线；局部可自洽的运动物体也并非都能通过前后向检查识别。
