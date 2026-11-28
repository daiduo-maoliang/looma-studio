# 曦源图像拼接 · 1.0.0

Windows 桌面图像拼接工作台。1.0 默认用避障切缝与多频段融合，可用滑块对照羽化 / 泊松，或切回经典 0.5.1。支持 SIFT / LoFTR 配准、独立错配预警、接缝画笔、原尺寸导出，以及本地扩散、云端局部重绘和 RAFT 光流修复。CLI 和历史运行记录保留原默认行为。

## 答辩与验收

- [离线滑块展板](deliverables/final-showcase/interactive_showcase.html)：保留同目录 `assets/`；可在同一裁窗拖动滑块，查看接缝纹理、实拍台沿与 APAP 配准结果。
- [匿名盲评](deliverables/final-blind-eval/index.html)：给评审只发页面和 `images/`；主持人用 [统计脚本](scripts/summarize_blind_eval.py) 配合私留的 `answer_key.json` 揭盲。
- [两分钟录屏清单](docs/软件演示录屏脚本.md)：从导入、对比、导出到播放实测结果。
- 8 GiB 验收：先运行 `.venv/Scripts/python.exe scripts/run_8gb_acceptance.py --dry-run`。按报告补齐离线模型缓存后，在 CUDA 主机去掉 `--dry-run` 实跑；`--controlnet canny` 可切换默认 Tile 分支。结果保存在 `outputs/order4-8gb-acceptance/`，预检不产生 GPU 测量值。

验收机需安装 CUDA 版 PyTorch 及项目的 `[ai,loftr]` 依赖。若尚无扩散权重，在备料机用 `python -m xiyuan_mvp.model_setup --config outputs/order4-8gb-acceptance/profile.yaml` 准备当前分支的缓存；拷贝缓存与 LoFTR outdoor 检查点。验收时可用 `--cache-dir`、`--loftr-weights` 指定其位置。正式运行导出 `panorama.png` 与 `acceptance.json`：后者分别记录全程 PyTorch 峰值、可用时的整卡显存采样峰值及各阶段耗时。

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

评测重建入口：`scripts/prepare_order5b_fixtures.py` → `scripts/build_order5b_kaggle.py` → 私有 T4 Notebook。下载结果后运行 `scripts/build_order5b_report.py`、`scripts/build_final_showcase.py --require-order5b` 和 `scripts/check_order4_pages.py`。本地脚本不重算 GPU 分数。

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
