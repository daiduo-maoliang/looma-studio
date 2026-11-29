# 曦源全景工作室 · v2.4.0（Windows x64 免安装版）

[离线交互展厅：57 组滑块 + 11 大引擎](deliverables/final-showcase/interactive_showcase.html) · [环视 360° 样片](deliverables/final-showcase/viewer_360.html) · [查看六维质量证书](deliverables/final-showcase/quality_certificate.html)

双图拼接仍是默认入口：默认用全局单应配准，可改用 APAP 或启用最优切缝融合；需要时再启用自动路由、多帧全景或保留原像素的补边。v2.4 将下面十一组引擎接在同一条工作流上，从拍摄输入到成片体检。表中是**指定样例或测试集**的冻结实验结果，不是对任意照片的保证。

| 工单 / 模块 | 实测亮点与范围 |
|---|---|
| [#12 离线 SDXL Pro / 云端 GPT-2.6](outputs/order12-offline-sdxl-pro-20261128/summary.json) | 8 例硬断缝平均 LPIPS：旧离线 0.5096、双程 0.4986、云端 0.3981（越低越好）。54 次 T4 推理，生成峰值 < 8 GiB。 |
| [#13 动态分身消除与分层视差](outputs/order13-dynamic-parallax-20261128/summary.csv) | 杯子场景，特征留点联合 RMSE 从 102.6 降至 2.07 px；两个手动消除案例保护区均为 0 像素改动。 |
| [#14 视频扫拍全景](outputs/order14-video-pano-20261128/summary.csv) | 4 段受控视频，240/240 个注入模糊帧被剔除。 |
| [#15 HDR 曝光与色温融合](outputs/order15-hdr-exposure-20261128/summary.json) | 红砖样例重叠区白平衡对齐前后，中位 ΔE76 从 60.97 降至 0.73。 |
| [#16 真 360° 球面与 WebGL](outputs/order16-spherical-360-20261128/spherical_360_report.json) | 环拍闭环，输出 2:1 球面、离线环视查看器和小行星图。 |
| [#17 8K 分块与变形区细节增强](outputs/order17-perf-superres-20261128/perf_superres_metrics.csv) | 8192×4096 的切缝与融合合计加速 3.24×，峰值 RSS 降 78.5%；细节增强锚区改动 0 px。 |
| [#18 交互画笔、工程文件与 Web Studio](outputs/order18-interactive-web-studio-20261128/web_studio_report.json) | 已配准画布重切约 24 ms，样例笔画约束满足率 100%；可保存为 `.xiyuan`。 |
| [#20 广角矫正与极端匹配](outputs/order20-lens-extreme-20261128/lens_extreme_report.json) | 无标定板估计 k1，受控非零畸变 MAE 0.0004；极暗、雾景或大倾角样例匹配成功数 2/7 → 7/7。 |
| [#22 无序二维网格拼图](outputs/order22-mosaic-2d-20261128/mosaic_2d_metrics.csv) | 支持 2×2、2×3、3×3；红砖 2×2 相对树形基线 PSNR +9.88 dB。 |
| [#23 建筑扶正与成片后期](outputs/order23-postprocess-upright-20261128/postprocess_report.json) | 三场景竖线平均偏差 9.32° → 0.70°；提供双模式路人消除、GPano 导出与五款胶片预设。 |
| [#25 六维无参考体检](docs/order25_quality_audit.md) | 输出六维评分、热点、雷达图与离线证书；实拍 railtracks 补边前后边界分 26.77 → 100，抗重影分反降 0.93。体检用于定位问题，不替代真值。 |

**启动与下载**：如已发布，在 [GitHub Releases](https://github.com/patimaheira283-hash/xiyuan-stitch/releases) 的 v2.4.0 附件中选择 `XiyuanStudio-v2.4.0-win64.zip`；本地构建的同名 ZIP 位于 `deliverables/v2.4.0/`，不会随 Git 克隆。先核对 [SHA-256](outputs/v24-grand-release-20261128/SHA256SUMS.txt)，再解压整个文件夹。在 EXE 目录运行：

```powershell
.\XiyuanStudio.exe                              # 桌面工作室
.\XiyuanStudio.exe --cli left.jpg right.jpg --output-dir out
.\XiyuanStudio.exe audit out/06_traditional.png --output-dir quality
.\XiyuanStudio.exe serve --host 127.0.0.1 --port 8765
```

在已装好项目依赖的源码环境中，桌面入口为 `python -m xiyuan_mvp.gui`；CLI、体检及 Web Studio 共用 `python -m xiyuan_mvp` 入口。Web 健康检查探测模块能否载入，不表示已安装可选 GPU 权重或配置云端账号。

### 双图一键 Pro 智能模式（Order 29，源码版）

[决策阈值、账单字段及基准复跑说明](docs/smart_auto_pro.md) · [10 场景实测总览](outputs/order29-smart-auto-pro-20261129/smart_auto_pro_overview.png)

在桌面「单对精修」工作区拖入**两张有重叠的本地照片**（也可分别导入 A / B），点击顶部「一键 Pro 智能模式」。点击即在后台运行：状态栏列出自动启用的引擎，运行日志逐项说明启用或跳过的原因。此快捷操作只在本地处理，不沿用手动设置里的云端授权。再次点击开关即可返回手动模式，已交付的图不变。

Pro 成片可直接导出、补边或显式去除分身；后期改图保留修改前的体检作为来源记录。若要使用手动画笔修缝或导出 GPU 接缝任务，请先关闭 Pro 开关并重新点击「开始配准」，以免用手动配置重算另一套底图。

```console
python -m xiyuan_mvp left.jpg right.jpg --auto-pro --output-dir out
```

使用新的或空的输出目录。成功时 `out/panorama.png` 是成片，`out/auto_pro_report.json` 含诊断依据、执行清单、耗时与六维体检；拼缝疑点以成片坐标给出。只有**显式**追加 `--allow-cloud` 才允许本次任务把符合门槛的局部裁窗发给云端精修，可能产生费用。此模式只接受双图，不混用手动引擎参数、YAML 配置或多图/视频模式。省略 `--auto-pro` 仍走原来的流程；既有 v2.4.0 二进制包不会自动获得此源码功能。

同一入口按输入选择流程，默认仍是双图拼接。以下均为本地操作示例（输出目录需为空）：

```console
python -m xiyuan_mvp left.png right.png --auto-lens-undistort --extreme-matching --hdr-color-harmony --fast-hierarchical-seam --tiled-multiband --detail-enhance-warped --output-dir outputs/pair-hdr
python -m xiyuan_mvp ring/01.jpg ring/02.jpg ring/03.jpg ring/04.jpg ring/05.jpg ring/06.jpg --spherical-360 --export-gpano-jpeg outputs/ring/sphere.jpg --export-viewer-html outputs/ring/viewer.html --export-tiny-planet outputs/ring/planet.png --output-dir outputs/ring
python -m xiyuan_mvp --video sweep.mp4 --hdr-color-harmony --output-dir outputs/video
python -m xiyuan_mvp serve --host 127.0.0.1 --port 8765
```

球面模式按输入顺序求解旋转；画笔和 `.xiyuan` 工程编辑的是一对图像，而不是球面相机图。细节增强锁定的是**增强前**底图的锚区；HDR 本身会调整曝光，不能用原片色值来衡量锐化漂移。

v2.1 支持在双图、多图和视频扫拍中启用 `--hdr-color-harmony`。双图可叠加 `--warp-mode layered_parallax --motion-aware-seam --optimal-seam`：先完成分层配准，再让切缝避开运动区域，最后融合曝光；检测到运动不会自动移除物体。要消除分身，需在桌面端导入蒙版或用 `--clone-mask` 显式提供同一画布上的黑白蒙版。HDR、分层配准和运动感知均默认关闭。

**免安装使用：** 解压 `deliverables/v2.4.0/XiyuanStudio-v2.4.0-win64.zip`，双击 `XiyuanStudio/XiyuanStudio.exe`，保留同级 `_internal`。不需要安装 Python 或激活虚拟环境。在 EXE 所在目录打开 PowerShell，可运行：

```powershell
.\XiyuanStudio.exe --version
.\XiyuanStudio.exe --self-check
.\XiyuanStudio.exe --cli --mosaic-2d D:\photos\tiles --output-dir mosaic
.\XiyuanStudio.exe serve --host 127.0.0.1 --port 8765
```

下文示例中的 `python -m xiyuan_mvp` 可替换为 `.\XiyuanStudio.exe --cli`。ZIP 在本地构建，不入 Git；[独立验收回执](outputs/v24-grand-release-20261128/release_verification.json)与 [SHA-256](outputs/v24-grand-release-20261128/SHA256SUMS.txt) 随代码保存。上一版的 [v2.3 验收回执](outputs/v23-ultimate-release-20261128/release_verification.json)与 [SHA-256](outputs/v23-ultimate-release-20261128/SHA256SUMS.txt) 留作对照。

**浏览器工作台 v3.0**：运行 `python -m xiyuan_mvp serve --port 8765`，访问 <http://127.0.0.1:8765/>。四个标签页分别用于双图画笔与调色、多图与 360° 环视、视频扫拍、网格拼图与六维体检。每页有离线示例，无需账号；任一成片都能送检并导出独立 HTML 证书。[操作与 REST API](docs/web-studio.md) · [四页 Chromium 实机拼板](outputs/order30-web-studio-v3-20261129/web_studio_v3_4tabs_showcase.png)。

免安装包不含模型权重，配准、避障切缝、多频段融合与极速去黑边均可离线运行。

- **单对精修**：导入 A/B 后配准。用滑块或同步四宫格对照羽化、泊松、避障底图和成品。热力图与切缝线只改变预览，不写入导出的 PNG；画笔、融合切换、修缝和去黑边可用 Ctrl+Z / Ctrl+Y 回退或重做。
- **多图宽幅全景**：导入同一场景 3–8 张有重叠的图片，不必预先排序。需要保留完整视野时可启用波浪拉直和极速去黑边。
- **CLI 球面全景**：沿同一光心环拍一周，将按拍摄顺序编号的照片放入 `ring/`。可[拼接为 2:1 球面并导出单文件离线查看器](docs/spherical-360.md)，不改变原有桌面或 CLI 流程。
- **文件夹批量队列**：每个子文件夹放一个场景，选择输入、输出目录后启动。坏图会单独报错；双击输出中的 `batch_report.html` 查看各场景成品，或用 `batch_summary.csv` 统计结果。

从源码构建：`.venv/Scripts/python.exe scripts/build_v2_release.py`。**历史 v2.0.0** 发布包的验收记录位于 `outputs/order11-v2-release/release_verification.json`；桌面命令行支持 `--version` 与 `--self-check`。CLI 与历史运行记录保留原默认行为。

**维护者复核**：在装好发布依赖的 Windows x64 环境、仓库根目录执行下列命令。打包器对候选 ZIP 做资源逐字节核验，再用空用户目录、仅系统 PATH 脱离源码启动 EXE；全部通过才交付 ZIP。全量测试和深度隐私扫描独立于打包器执行。

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:QT_QPA_PLATFORM = "offscreen"
python -m scripts.verify_v24_merge
python -m pytest -v
python scripts/check_v24_showcase.py
python scripts/build_v2_release.py
python scripts/audit_v23_release.py --zip deliverables/v2.4.0/XiyuanStudio-v2.4.0-win64.zip
```

**可选的本地 SDXL**：在有 CUDA 的电脑上准备好同版本曦源的 Python 环境（安装项目 `.[ai]` 及本地模型），将用户环境变量 `XIYUAN_SDXL_PYTHON` 设为该环境的 `python.exe` 绝对路径，重启工作室后选「本地 SDXL」。整个修缝 / 去边任务使用一个离线 GPU 子进程；没有这个环境也不影响 CPU 批处理。云端操作须另行配置并逐次确认。

## 无序二维平面拼图（Order 22，CLI）

不要预排顺序，也不用指定行列数。输入一个目录（非递归），或直接给出同一平面的多张重叠照片；输出目录须为空：

```powershell
python -m xiyuan_mvp.cli --mosaic-2d tiles/ --output-dir outputs/map
python -m xiyuan_mvp.cli --mosaic-2d a.jpg c.jpg d.jpg b.jpg --mosaic-model affine --output-dir outputs/map-affine
python -m scripts.run_order22_mosaic2d
```

输出为 `mosaic.png`、几何覆盖掩膜 `valid_mask.png`、以及记录输入序号、边、变换与误差的 `mosaic.json`。Python 入口 `xiyuan_mvp.mosaic_2d.stitch_mosaic_2d` 接受 uint8 BGR 图像序列；节点的 `transform` 把原图像素中心直接映射到成图，边的 `H_ij` 从 i 映射到 j。设置 `baseline=True` 可独立运行「最大权重树 + 原始像素平均」。[实测总览](outputs/order22-mosaic-2d-20261128/mosaic_2d_overview.png) · [逐场景真值与评测协议](outputs/order22-mosaic-2d-20261128/mosaic_2d_report.json)。

自动模式在相似、仿射、单应之间选择；保留有图像证据的对角重叠，不强迫拓扑成为棋盘。无足够纹理或图不连通会报错，不会静默丢图。全对匹配的图对数随输入数平方增长；融合分块执行，默认画布上限 6400 万像素，不是磁盘流式无限画布。适用于近似平面或小视差拼图，不代替含地形高差的航空正射校正，也不承诺消除运动物体重影。离线运行，不调用生成模型。

## 拼接完成后的精修（Order 23）

建筑扶正、遮罩消除和摄影预设可以独立使用，不更改既有拼接流程。操作示例、实验复跑方法及诊断口径见 [全景后期指南](docs/order23-postprocess.md)。桌面导出框另提供 **Photo Sphere JPEG**：只对用户明确选定的、已经是完整等距柱状球面的图像注入 GPano；普通 JPEG 不会被擅自标成 360°。

可在双图工作区勾选「自动广角矫正」「极端夜景/大视角匹配」后重新配准。建筑扶正和色彩预设只作用于成片导出，不会改变配准坐标、画笔蒙版或诊断原图。免安装版也可直接精修二维拼图：

```console
XiyuanStudio.exe --cli postprocess mosaic/mosaic.png --upright-mode auto_full --erase-mask target.png --color-preset classic_chrome --output-dir finished
```

白色移除区按**原输入图**坐标给出；扶正与裁剪时蒙版跟随同一变换。生成 `finished.png` 和 `postprocess.json`，不覆盖原图。擦除默认离线；显式选择 `--eraser-backend cloud_gpt26 --allow-cloud` 才允许发送目标裁窗。擦除的掩膜外零漂移在后续调色前测量。建筑扶正只适用于平面透视图，不要用在整张球面图上。

## 全景成片质量体检（Order 25）

`python -m xiyuan_mvp audit 成片.png --output-dir outputs/audit` 会生成六维体检卡、可离线打印的 HTML 证书与 JSON 记录。体检不修改成片，也不自动调用修复服务。参见[用法、掩膜约定与实测报告](docs/order25_quality_audit.md)。

## 答辩与验收

- [8K 拼接与变形区细节补偿（Order 17）](docs/order17-perf-superres.md)：源码配置开关、按阶段测量工作集的 CPU 基准、清晰度及锚区零漂移审计。三个开关默认关闭。
- [双图广角标定与极端匹配（Order 20）](docs/order20-lens-extreme.md)：可独立开启的 CPU 配准选项、坐标约定、误触发守卫与实拍基准复现方法。两个开关默认均为关闭。

- [离线滑块展板](deliverables/final-showcase/interactive_showcase.html)：保留同目录 `assets/`；可在同一裁窗拖动滑块，查看接缝纹理、实拍台沿与 APAP 配准结果。
- [匿名盲评](deliverables/final-blind-eval/index.html)：给评审只发页面和 `images/`；主持人用 [统计脚本](scripts/summarize_blind_eval.py) 配合私留的 `answer_key.json` 揭盲。
- [两分钟录屏清单](docs/软件演示录屏脚本.md)：从导入、对比、导出到播放实测结果。
- 8 GiB 验收：先运行 `.venv/Scripts/python.exe scripts/run_8gb_acceptance.py --dry-run`。按报告补齐离线模型缓存后，在 CUDA 主机去掉 `--dry-run` 实跑；`--controlnet canny` 可切换默认 Tile 分支。结果保存在 `outputs/order4-8gb-acceptance/`，预检不产生 GPU 测量值。

验收机需安装 CUDA 版 PyTorch 及项目的 `[ai,loftr]` 依赖。若尚无扩散权重，在备料机用 `python -m xiyuan_mvp.model_setup --config outputs/order4-8gb-acceptance/profile.yaml` 准备当前分支的缓存；拷贝缓存与 LoFTR outdoor 检查点。验收时可用 `--cache-dir`、`--loftr-weights` 指定其位置。正式运行导出 `panorama.png` 与 `acceptance.json`：后者分别记录全程 PyTorch 峰值、可用时的整卡显存采样峰值及各阶段耗时。

## 手机摇拍视频转全景（Order 14）

在工具栏点「视频抽帧全景」，导入一次连续横扫的 MP4、MOV 或 AVI。默认按约 57% 的相邻覆盖率选取清晰帧、拉直并在本地补边；工作台会逐张显示选中的帧，再显示可缩放的全景。也可以运行：

```powershell
.venv/Scripts/python.exe -m xiyuan_mvp.cli --video sweep.mp4 --target-overlap 0.57 --hdr-color-harmony --outpaint fast_local --output-dir outputs/my-sweep
```

输出目录中，`panorama.png` 是原像素尺度成品；`keyframes_strip.png` 标注从 0 起的帧号，`keyframe_selection_chart.png` 展示锐度、位移与重叠率，`video_run.json` 保存逐帧读数、剔除记录及融合参数。选择 `--outpaint off` 则仅导出有实拍像素的内接矩形。无需模型或网络。

视频使用同一多图引擎的画布预算，每段拼接 2–8 张关键帧。无法保持重叠、纹理不足或超出原尺寸预算时会报错，而不会跳过中段或把缩略图当作高清结果。[四组实景模拟摇拍对照](outputs/order14-video-pano-20261128/video_pano_4_overview.png)及[测量口径与逐组结果](outputs/order14-video-pano-20261128/summary.json)。

## 保留全景边缘，不做矩形裁剪（Order 10）

在工作台先选「一键去黑边」模式，再生成全景。默认关闭，沿用原裁剪；`fast_local` 可在 CPU 上预览，`local_sdxl` 使用已备好的本地 SDXL 权重，`cloud_gpt26` 按正方形窗口发送原图上下文和透明补边蒙版。CLI 示例：

```powershell
.venv/Scripts/python.exe -m xiyuan_mvp.cli left.jpg middle.jpg right.jpg --straighten --outpaint fast_local --output-dir outputs/full-preview
.venv/Scripts/python.exe -m xiyuan_mvp.cli left.jpg middle.jpg right.jpg --outpaint cloud_gpt26 --allow-cloud --output-dir outputs/full-cloud
```

可选的 `--straighten` 在融合前按列平移像素，校正多图全景的轻微倾斜或拱弯。补边依据相机投影的有效掩膜，而不是像素亮度：黑色衣服和深色建筑属于实拍区域，不会当作黑边覆盖。运行记录中，`traditional_crop_loss_pct` 的分母是**实际有效像素数**，`outpainted_area_pct` 的分母是**完整画布像素数**。`core_valid_changed_pixels` 比较的是同一画布上补边前后的核心有效区域，不是未经配准的相机原片。

若需断点续跑，在 YAML 中设置 `outpainting.checkpoint_dir` 为本机目录。中断后使用相同的照片、配置和缓存目录重跑；CLI 的 `--output-dir` 需改用一个新的空目录。成功返回的相同分块会从缓存读取。

[五组实拍总览](outputs/order10-outpaint-20261128/outpaint_5_overview.png)与[逐组审计](outputs/order10-outpaint-20261128/summary.json)使用同一未裁全景比较三种方法。重跑脚本为同目录的 `run_outpaint_5.py`：`--prepare` 从本机 Order 5A / 7 实拍档案恢复输入；默认只跑首组；检视首组后再用 `--approve-first --remaining` 运行其余四组。`--recompose` 只从已有分块重组，不调用云端。

## 自动接缝检查与分级修复（Order 9）

桌面端勾选「全自动智能路由（推荐）」后先配准，再点「运行修复」；「缺陷热力图叠加」显示扫描结果，不会改动成图。CLI 可分开做检查和修复：

```powershell
.venv/Scripts/python.exe -m xiyuan_mvp.cli a.png b.png --defect-overlay --output-dir outputs/scan
.venv/Scripts/python.exe -m xiyuan_mvp.cli a.png b.png --auto-router --router-policy local_only --output-dir outputs/repair
```

自动模式以避障切缝为底图，只在检出的局部蒙版内修复；色块、边界突变或纹理劣化会触发回退。端云策略 `hybrid_auto` 仅在严重缺陷、凭据可用且**本次已授权**时发送局部裁窗（CLI：`--allow-cloud`），否则走本地分支。默认配置不启用自动修复。

扫描器只在有双侧有效上下文的窗口计分，并把相邻异常窗口连成段。报告中的 `confirmed_fraction` 是经相邻窗口佐证的异常窗占比；`longest_run_px` 是最长异常段的空间跨度。前者不是修补面积，后者也不是画布尺寸。预览和生成共用同一分级规则。

[20 组离线回放](outputs/order9-auto-router-20261128/summary.json)先从原始观测重建并逐像素核验底图，再独立扫描、冻结两种策略的决定，最后关联 Order 8 的 T4 评分。该结果衡量固定回归集上的方法选择，不是新局部蒙版或质检后成图的全参考分数。可对照[首轮冻结结果](outputs/order9-auto-router-20261128/round1/summary.json)。

## 本地 SDXL 局部精修（Order 5B）

在装有 CUDA PyTorch 和项目 `[ai]` 依赖的备料机执行：

```powershell
.venv/Scripts/python.exe -m xiyuan_mvp.model_setup --config configs/sdxl-inpaint.yaml --output-config configs/sdxl.lock.yaml
```

之后在桌面选择「本地高精扩散 (SDXL Inpainting 1024px · 8GB Offload)」，无需云端凭据。要用 LCM，备料前将配置的 `inpainting.sdxl.use_lcm` 改为 `true` 下载对应 LoRA。标准臂为 25 步 / CFG 7.5，LCM 为 8 步 / CFG 1.8；去噪强度会影响实际迭代次数。两者均只读取底图与接缝掩膜，生成后按原生分辨率锁住保护区。

### 切换离线修缝预设（Order 12）

已有上面准备的默认缓存时，可直接使用 [双程精修配置](configs/sdxl-inpaint-pro.yaml)。在 [8 组冻结硬断缝实测](outputs/order12-offline-sdxl-pro-20261128/summary.json) 上，它将平均 LPIPS 从旧 SDXL-25 的 0.5096 降至 0.4986；平均耗时从 29.0 增至 50.0 秒，SSIM、PSNR 和 MAE 未同步改善。标准配置仍为 SDXL-25。自定义缓存路径的用户也可在自己的锁定配置中改 `inpainting.sdxl.preset` 并保持 `use_lcm: false`。在工作室导入配置并选择本地 SDXL，或离线运行（将照片路径替换为自己的两张重叠实拍）：

```powershell
$env:HF_HUB_OFFLINE = '1'
.venv/Scripts/python.exe -m xiyuan_mvp.cli .\left.jpg .\right.jpg --config configs/sdxl-inpaint-pro.yaml --ai --output-dir outputs/local-seam
```

| 预设 | 同一修缝窗口上的操作 |
| --- | --- |
| `baseline`（默认） | 旧 SDXL-25，保持原结果可复现。 |
| `sdxl_diff_soft` | 高斯软掩膜、抗模糊负提示词、DPM++ 2M Karras 30 步、强度 0.99。 |
| `sdxl_twopass_refine` | 高强度重建，再用第一程结果做 15 步、强度 0.35 的细化；不是 15 次实际去噪。 |
| `sdxl_multiseed_select` | 用软掩膜分别生成 3 个固定种子；对每张完成贴回的候选，按 Order 9 缺陷、清晰度下降与掩膜边界跳变择优。 |

三个进阶预设共用 SDXL 权重，使用 fp16、CPU offload 和 32 像素局部裁剪上下文。均不更改自动路由或 `--outpaint local_sdxl` 的默认算法。推理和种子选择只用输入底图、掩膜及可选场景提示；参考图和评分掩膜只在结果冻结后计算 LPIPS、SSIM、PSNR、MAE，不参与生成。诊断中 `inference_seconds` 为各程 GPU 推理耗时之和（不含选图/贴回），`peak_vram_mb` 为各程最高已分配显存 MiB，不是整卡占用。

评测重建入口：`scripts/prepare_order5b_fixtures.py` → `scripts/build_order5b_kaggle.py` → 私有 T4 Notebook。下载结果后运行 `scripts/build_order5b_report.py`、`scripts/build_final_showcase.py --require-order5b` 和 `scripts/check_order4_pages.py`。本地脚本不重算 GPU 分数。只刷新 v2.4 展厅可运行 `python scripts/showcase_flagship.py`；它复用已封存的 57 组对比，不需要原始推理输入。

## 历史冻结版本（0.5.1）

**0.5.1** 是上一版已发布的软件交付基线，Git 标签为 `v0.5.1`。当前源码的唯一版本定义在 `xiyuan_mvp/__init__.py`，wheel、窗口和命令行读取同一版本。

[GitHub Releases](https://github.com/patimaheira283-hash/xiyuan-stitch/releases) 提供源码 ZIP、wheel、Windows CPU AI 免安装包、验收记录和 SHA256 校验清单。该仓库为私有仓库，需要相应账号权限。

本次冻结统一已有实现和发布证据；历史 0.3 / 0.4 / 0.5 实验成绩仍属于原快照，不作为 0.5.1 的新质量评估。真人外机验收、人工盲评和原生 8 GB 显卡验证仍待完成。

## 使用历史免安装版（0.5.1）

解压 `xiyuan-windows-ai-0.5.1.zip`，双击 `XiyuanAI/XiyuanAI.exe`，保留整个文件夹。包内含 LoFTR / RAFT CPU 运行依赖和权重。

导入相邻重叠图片 → 自动配准与清晰融合 → 编辑接缝区域 → 选择本机结构修复 → 对比 → 导出 PNG。两图本机结构修复不需要 NVIDIA 显卡。

## 从源码运行

需要 Windows x64、Python 3.12：

```powershell
./scripts/Setup.ps1 -Neural
.venv/Scripts/python.exe -m xiyuan_mvp.gui
```

只运行 SIFT 和传统融合时执行 `./scripts/Setup.ps1`。源码环境的首次依赖安装、模型下载需要网络；离线使用请提前准备模型或使用免安装包。

```powershell
.venv/Scripts/python.exe -m xiyuan_mvp.cli --version
.venv/Scripts/python.exe -m xiyuan_mvp.cli data/demo_a.png data/demo_b.png --output-dir outputs/demo
```

每次使用新的输出目录。运行记录保存输入、参数、Mask、配准矩阵、模型信息、耗时与图像 SHA256。

**大视差配准（可选）**：在桌面端将「全局单应性」切换为「APAP 局部网格自适应」，再点「开始配准」。它调整几何对齐，不改变融合方式；建议用同一避障切缝比较前后结果。CLI 可在 YAML 的 `registration:` 下设置 `warp_mode: apap`；默认仍为 `homography`。网格及平滑参数见 [default.yaml](xiyuan_mvp/default.yaml) 的 `registration.apap`。

在 `run.json` 的 `metrics.warp_mode_applied` 查看实际采用的变形；回退时 `apap_fallback_reason` 解释原因。成功的局部变形会附带小网格，不能仅靠全局 H 还原。实拍验收见[八组同窗三联图](outputs/order5a-apap-20261128/apap_parallax_overview.png)与[逐例指标](outputs/order5a-apap-20261128/summary.csv)。

## 复现测试

```powershell
./scripts/Setup.ps1 -Test
$env:QT_QPA_PLATFORM = 'offscreen'
.venv/Scripts/python.exe -m pytest -q
```

GitHub Actions 从干净检出安装测试依赖，运行同一套测试和 wheel 独立安装检查。单元测试中的模型替身只验证逻辑；真实 LoFTR / RAFT 由发布包离线验收单独检查。

## 文档与范围

- [操作说明](docs/delivery/使用说明.md)
- [复现与验收](docs/delivery/复现与验收.md)
- [0.5.1 发布说明](docs/releases/0.5.1.md)
- [冻结与发布流程](docs/releases/发布流程.md)
- [项目验收追踪](docs/项目交付验收追踪.md)
- [模型和第三方材料](docs/delivery/模型与第三方材料.md)
- [变更记录](CHANGELOG.md)

1.0 桌面 wheel 包含用于云端修缝的 `gpt_fusion_mvp` Python 模块，不附凭据、模型权重或历史运行输出；云端操作需要单次确认。示例出处见 [examples/README.md](examples/README.md)。

真实照片的大视差、运动物体和弱纹理仍可能失败；保护策略会在没有确认收益时保留底图。代码测试通过不等于画质普遍优于传统算法。
