<div align="center">

<h1>Looma Studio · 织幕</h1>

<p>织幕全景图像拼接软件 V3.0<br><em>Geometry-First + Surgical AI</em></p>

<img src="docs/assets/readme-hero-v3.png" width="100%" alt="Looma Studio v3.0：实拍全景、四页本地工作台与小行星投影">

<p>
<a href="https://patimaheira283-hash.github.io/looma-studio/"><img alt="在线交互展厅" src="https://img.shields.io/badge/Live-Showcase-176966?style=flat-square"></a>
<a href="https://github.com/patimaheira283-hash/looma-studio/releases/tag/v3.0.0"><img alt="v3.0.0 正式版" src="https://img.shields.io/badge/Release-v3.0.0-293b49?style=flat-square"></a>
<a href="https://github.com/patimaheira283-hash/looma-studio/actions/workflows/verify.yml"><img alt="CI：公开仓库快速回归" src="https://github.com/patimaheira283-hash/looma-studio/actions/workflows/verify.yml/badge.svg"></a>
<a href="outputs/order33-looma-rebrand-20261129/pytest.json"><img alt="904 项离屏测试通过，查看回归记录" src="https://img.shields.io/badge/Tests-904_passed-176966?style=flat-square"></a>
<a href="pyproject.toml"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-293b49?style=flat-square"></a>
<a href="outputs/order38-settings-demos-20261129/release_verification.json"><img alt="Windows x64 免安装 · 五场景离线验收" src="https://img.shields.io/badge/Windows-Portable-293b49?style=flat-square"></a>
<a href="outputs/order28-offline-sdxl-outpaint-v2-20261129/summary.json"><img alt="离线 GPU 实测：T4" src="https://img.shields.io/badge/Offline_GPU-T4-293b49?style=flat-square"></a>
</p>

<a href="https://patimaheira283-hash.github.io/looma-studio/"><b>在线交互展厅 ↗</b></a>　·　<a href="https://github.com/patimaheira283-hash/looma-studio/releases/download/v3.0.0/LoomaStudio-v3.0.0-win64.zip"><b>下载 Windows 免安装包</b></a>　·　<a href="#quick-start"><b>5 分钟快速上手</b></a>　·　<a href="#evidence"><b>诚实实测与边界</b></a>
</div>

**先把照片对齐，再决定哪里值得修。** 织幕把有重叠的照片或一次视频扫拍拼成全景。你可以沿着一条砖缝检查配准、用一笔改变接缝走向，也可以让 Smart Auto-Pro 交付成片，并解释哪些处理开启了、哪些没有。几何拼接不需要 GPU；生成式修复是可选项。

**v3.0.0 正式版**同时提供 Windows 免安装包与可复现的[源码](https://github.com/patimaheira283-hash/looma-studio)。[本次展厅](deliverables/final-showcase/interactive_showcase.html)可随仓库下载，双击 HTML 离线浏览。

## 一眼看懂效果

**深色桌面工作室 · 五组照片，一键开拼。** 上图选场景，下图配引擎：桌面和四页 Web Studio 共用示例库和本机设置。不用自己找照片，也不用先注册云服务。[查看 1280×800 双帧原图](outputs/order38-settings-demos-20261129/desktop_settings_and_demos.png)。

![LoomaStudio.exe 实机：五组可选示例与尚未填入密钥的 AI 设置页](docs/assets/showcase-desktop-studio.png)

![12 秒循环：站台接缝从 9 px 到 0 px、庭院球面环视、四页工作台实机切换](docs/assets/looma-demo-loop.webp)

[播放或下载 50 秒答辩演示（MP4）](docs/结题交付大礼包/02-结题答辩材料/LoomaStudio-v3.0-答辩演示视频.mp4) · [查看六张视频抽帧](outputs/order36-demo-video-20261129/video_keyframes_audit.png)

**01　先看接缝，而不是缩略全景。** 放大站台中央的金属沿口：在固定剖面上，两幅观测的垂直边缘差中位数从全局单应的 9 px 降到 APAP 的 2 px；再加入局部光流，降到 0 px。[看原题同位置裁窗 →](outputs/order27-local-flow-snap-20261129/detail/)

![局部光流的五道原题回放：砖墙与木板是受控纹理，站台与校园来自独立拍摄](docs/assets/showcase-blind5-flow.png)

**02　四种输入，同一间工作室。** 在浏览器中改道接缝、拖动球面、检查扫拍关键帧或查看平面拼图的邻接关系。下图来自四次实机操作：[查看 1600×1000 原始截图与请求记录](outputs/order33-looma-rebrand-20261129/) · [试用离线样片 →](docs/web-studio.md)

![Web Studio 四个标签页的实机截屏：双图、多图与球面、视频、网格与体检](docs/assets/showcase-web-studio-v3.png)

**03　不想调参，也能审查决定。** Auto-Pro 的矩阵按场景列出实际启用项；两组干净对照没有额外处理，成片与手动基线逐像素相同。[查决策与逐例分数 →](outputs/order29-smart-auto-pro-20261129/auto_pro_metrics.csv)

![Smart Auto-Pro 在十个冻结场景上的引擎选择与成片对照](docs/assets/showcase-auto-pro.png)

**04　几何没错，只想让缝绕过去？** 用画笔指定保留哪一侧。三组实拍图对各重切五次，缓存重切的中位用时为 23.9–24.6 ms，不含配准、编码、网络往返或界面刷新；建筑扶正和遮罩消除另在成片上进行。[看画笔计时 →](outputs/order18-interactive-web-studio-20261128/web_studio_report.json)

![画笔改道与成片后期：检查建筑竖线和显式遮罩消除的前后差异](docs/assets/showcase-brush-upright.png)

**05　同一组照片不一定适合同一种投影。** 环拍先闭合首尾，航拍式平面图块先解邻接关系；8K 分块实验衡量的是寻缝与融合，不是整机拼接速度。[球面拍摄指南 →](docs/spherical-360.md)

![球面与小行星、乱序平面拼图和 8K 分块实验](docs/assets/showcase-360-mosaic-8k.png)

另看：[补边与曝光融合对照图](docs/assets/showcase-outpaint-hdr.png) · [离线 360° 环视器](deliverables/final-showcase/viewer_360.html) · [一张成片的六维体检证书](deliverables/final-showcase/quality_certificate.html)

<a id="quick-start"></a>

## 三大入口 · 30 秒选好工作方式

| ① Windows 桌面 | ② Web Studio v3 | ③ Smart Auto-Pro CLI |
|---|---|---|
| [下载 v3.0.0 ZIP](https://github.com/patimaheira283-hash/looma-studio/releases/download/v3.0.0/LoomaStudio-v3.0.0-win64.zip)，[五示例新版校验码](outputs/order38-settings-demos-20261129/SHA256SUMS.txt)（[历史包校验码](outputs/order33-looma-rebrand-20261129/SHA256SUMS.txt)），完整解压后双击 `LoomaStudio/LoomaStudio.exe`。不装 Python，不移动单个 EXE。 | 在解压后的 `LoomaStudio/` 打开终端，运行 `.\LoomaStudio.exe serve --port 8765`，在浏览器打开下方地址，任选一页点「试用示例」。不需账号、Node.js 或外部 CDN。 | 给两张有重叠的照片和一个新目录，同时得到 `panorama.png` 和解释判断依据的 `auto_pro_report.json`。不必填写 YAML。 |

### 如何配置云端 GPT-2.6 与本地 8 GB PyTorch GPU

1. **只想试玩？直接离线。** 完整解压，双击 `LoomaStudio.exe` →「试用示例库」，任选一组就会开始拼接。庭院看建筑衔接，砖墙看错位砖缝，明暗差看曝光与色温，路人看接缝避让，广角山景看径向校正。拖动分界线，再点「保存拼接成品」。示例基于[包内 CC0 照片](xiyuan_mvp/web_demo/SOURCES.md)构造；行人位移和镜头畸变是受控演示，不是五组独立外拍。用自己的素材可直接拖入两张照片、3–8 张照片或一个 MP4；「网页工作台」可继续用画笔或体验 360°。
2. **想调用云端？在自己的电脑上配置一次。** 右上角「设置与 AI 配置」→「云端 AI」，填写服务商给你的 **HTTPS Base URL、模型名和自己的 API Key**。兼容服务常用 `gpt-image-2.6-sunburst`；若服务商给的是 `gpt-image-2.6` 或 `gpt-image-1`，按实际权限填写。不要把第三方密钥填到其他服务的地址。「测试配置连通性」只查 `/models`，不上传照片、不验证生图额度。保存后回到「03 对比与导出」，选择智能修缝或无损去黑边；确认本次上传与可能的费用后才调用；保存为 PNG 可保留保护区的原始像素。留空保存不替换原密钥，也可单独清空。旧版已绑定的本机服务可沿用；新配置只存于当前 Windows 用户的 `%APPDATA%\LoomaStudio\`，密钥用 Windows DPAPI 保护。**把 ZIP 发给别人不会带走你的账号。**
3. **有 8 GB 以上 NVIDIA 显卡？可选本地精修。** 准备匹配驱动的 CUDA 版 PyTorch 和本地 SDXL 修复权重。在同版**源码根目录**激活该 Python 环境，运行 `pip install -r requirements/windows-gpu.txt` 安装同版推理程序和依赖（不是在解压的 EXE 目录运行）。回到「本地 GPU」页，选择该环境的 `python.exe` 与离线模型目录，点「检测」再保存。检测不会下载权重或执行生图；没有独显也能在 CPU 上使用全部几何、光流、HDR、360° 和视频功能。Web 版右上角「⚙ AI 配置」可改同一套设置，仅对本机回环地址开放。

[本次五示例便携包 SHA-256](outputs/order38-settings-demos-20261129/SHA256SUMS.txt) · [解压独立启动与隐私扫描回执](outputs/order38-settings-demos-20261129/release_verification.json)。同为 v3.0.0 的历史发布包哈希不同；以下载包实际哈希识别版本，不要混用回执。

**第一次运行 v3 源码**：在本仓库根目录打开 PowerShell（Python 3.12；首次安装依赖需联网）。激活环境后，以下 `python` 都指向同一解释器。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[gui]"
python -m looma serve --port 8765
```

打开 **<http://127.0.0.1:8765/>**。Tab 1 可以选择局部光流再用画笔，或单独运行离线 Auto-Pro；其余页依次处理宽幅 / 360°、视频、网格 / 体检。如需从源码启动同版桌面工作室，运行 `python -m xiyuan_mvp.gui`。按 Ctrl+C 停止服务。

**或直接拼第一张图**（自带两张示例；再次运行请换一个空输出目录）：

```console
python -m looma data/demo_a.png data/demo_b.png --auto-pro --output-dir outputs/first-pair
python -m looma audit outputs/first-pair/panorama.png --output-dir outputs/first-audit
```

已安装源码包也可以用 `looma` 或 `looma-studio` 代替 `python -m looma`。`python -m xiyuan_mvp` 和原 CLI 入口完全兼容。Web Studio 默认将工程保存为 `looma-project.looma`；历史 `.xiyuan` 工程可直接打开，无需改名或转换。

换自己的素材？选 [`--spherical-360` 环拍](docs/spherical-360.md)、`--video sweep.mp4` 扫拍或 `--mosaic-2d tiles/` 平面拼图。**有视差、没重叠、对焦糊了不是同一种失败**；Auto-Pro 无可信配准时会报错，不会把两张照片并排当作全景。

## 管线与 14 组能力

```mermaid
flowchart TD
    A["输入感知 · 图对 / 环拍 / 视频 / 平面图块"] --> B["配准 · 镜头校正 / 全局单应 / APAP / 局部光流"]
    B --> C["择缝与融合 · 运动避障 / HDR / 分块多频段"]
    C --> D{"缝或边缘需要修复？"}
    D -->|否| F["成片精修 · 画笔 / 扶正 / 调色"]
    D -->|是且已启用| E["局部修补 · 掩膜内推理 / 原分辨率贴回"]
    E --> F
    F --> G["六维体检 · 热点 / 证书 / 可追溯的结果"]
```

下表按能力族计数，不是十四个模型串行跑在每张图上。

| 环节 | 能力图谱 | 怎样检查 |
|---|---|---|
| 获取输入 | **01** 视频选帧 · **02** 360° 球面 · **03** 无序二维拼图 | 入选帧、球面覆盖掩膜、图块间的匹配边 |
| 建立几何 | **04** 广角校正与极端匹配 · **05** 动态避障与分层视差 · **06** 局部稠密光流 | 留出点误差、网格是否翻折、非重叠区是否被重采样 |
| 合成与修补 | **07** HDR 曝光与色温协调 · **08** 分块融合与变形区增强 · **09** 掩膜限定的 SDXL / 云端修缝补边 | 重叠区色差、内存峰值、相对当前底图的保护区像素 |
| 编辑与诊断 | **10** 画笔与可重开工程 · **11** 成片扶正、遮罩消除与调色 · **12** 六维无参考体检 | 笔画约束、竖线偏角、热点对应的原图位置 |
| 编排与交付 | **13** Smart Auto-Pro · **14** 四页 Web Studio | 启用 / 跳过的理由、可下载 PNG、独立 HTML 查看器或证书 |

<a id="evidence"></a>

## 真实实验与诚实边界 · No Hype Policy

| 证据 | 实际测到了什么 | 不能由此推出什么 |
|---|---|---|
| [用户匿名反馈 → 五题重放](outputs/order27-local-flow-snap-20261129/README.md) | 历史盲测的五个「都不好」定位了失败点。三道受控硬缝题从双观测重拼；两道实拍题回到原照片。站台沿口固定剖面的中位垂直边缘差 **9 → 0 px**，五题网格均无折叠。 | 不是对新版的第二轮盲投，也不是全画面零误差。校园树叶的改善远弱于站台；没有公开的整轮新胜率。 |
| [十场景 Auto-Pro](outputs/order29-smart-auto-pro-20261129/auto_pro_report.json) | 4 组独立曝光对 + 6 组实拍素材受控构造；**10/10** 返回有效配准。按预定义标签算，引擎选择精确率 **57.1%**、召回率 **88.9%**。 | 成功返回不等于几何真值正确。配准成功率不是选引擎的准确率；两帧下遮挡显露与运动仍可能混淆。 |
| [离线 SDXL 消融 · Tesla T4](outputs/order12-offline-sdxl-pro-20261128/summary.json) | 8 个冻结硬缝窗口，平均 LPIPS（低为好）旧版 **0.5096**、双程 **0.4986**、云端 **0.3981**。54 次本地 GPU 推理峰值分配 **5,499.5 MiB**，相对各自底图，保护区内有任一通道变化的像素数为 **0**。 | 峰值分配不是整卡占用，也不是原生 8 GiB 显卡验收。双程更慢，SSIM、PSNR 和 MAE 没有同步提高。 |
| [离线 SDXL v2 补边 · Tesla T4](outputs/order28-offline-sdxl-outpaint-v2-20261129/offline_outpaint_v2_metrics.csv) | 同三幅实拍全景、同一掩膜。原空洞内的近黑率（RGB 最大通道 ≤16）从 v1 到 v2：intersection_apap **83.36% → 0.0001%**；building **78.84% → 0.04%**；santamaria **41.51% → 2.42%**。三图原有效区均为 **0 px** 漂移；v2 峰值已分配显存 **5442.9 MiB < 8 GiB**。 | CPU 纹理先验在扩散前已补亮大部分黑楔，收益不能全归于 SDXL。深角建筑透视仍弱于云端 GPT-2.6；T4 上的峰值分配不等于原生 8 GiB 整卡验收。 |
| [12 个有真值的受控例 · 配对检验](outputs/order8-mega-benchmark-20261128/statistical_tests.csv) | GPT 相对 SDXL-25 在主要指标 LPIPS 上 **12/12** 更低；双侧 Wilcoxon 原始 p=0.000488，组内 15 对 Holm 校正后 **p=0.0073**。 | 指定评分掩膜上的结论，非独立材质的大样本推断。另有 [8 组实拍](outputs/order8-mega-benchmark-20261128/mega_real_8.csv) 没有真值，不混算、不排名。 |
| [8K 内核基准 · CPU](docs/order17-perf-superres.md) | 固定 8192×4096 输入，寻缝与融合合计 **3.24×**；峰值 RSS **2,073 → 445 MiB（−78.5%）**。 | 独立进程的两段内核计时，对照为同代价的全分辨率寻缝与单块融合；不含解码、配准或写盘。 |

**“不改原像素”与“补得像真的”是两种验收。** 生成模块按掩膜贴回，保护的是该步底图而非未配准的相机原片。空白楔形区域没有真值，且上下文有限；单靠保护区锁定不能约束它该是什么颜色。v2 已明显压低黑楔，但 building 屋檐向上翘，santamaria 钟楼仍有折断、重影；云端也不是真值。请保留原覆盖掩膜，把补出的内容当作推测，而不是实拍或测量依据。[看三组固定视窗的非盲检查 →](outputs/order28-offline-sdxl-outpaint-v2-20261129/VISUAL_REVIEW.md)

**数据与授权。** 默认拼接在本机完成；本地 SDXL 需另备权重，云端局部修复需显式授权、可能计费。Web Studio 的示例使用授权实拍素材，但视频是模拟扫拍，球面示例是实拍全景的受控重投影；[拍摄与许可清单](xiyuan_mvp/web_demo/SOURCES.md)列有构造方法。六维体检能圈出疑点，不能代替人工判断。

封面主图取自 `gain2217/Robust_Elastic_Warping` 铁轨图对的[拼接成片](outputs/order1-seam-cut-20261127/cases/rew-apap-railtracks-76259972/08_optimal_multiband.png)。研究照片不统一按 CC0 授权；[逐图来源与摘要](data/research-cases.json)、[图版裁窗与离线排版脚本](scripts/build_readme_plates.py)供溯源。

## 参考与复现

<details>
<summary><b>CLI 参数参考</b> · 按任务找开关、输出和互斥条件</summary>

以下为源码 CLI；`python -m looma --help` 及各子命令的 `--help` 给出取值范围与默认值。以新的输出目录运行，不要把一种模式的参数传给另一种。

| 模式 | 参数与约束 |
|---|---|
| 通用 | `image_a image_b [more_images ...]`、`--output-dir`、`--config`、`--version`、`-h / --help` |
| 一键双图 | `--auto-pro` 只与输出目录及可选的本次 `--allow-cloud` 同用；不接收手动引擎或配置文件。[如何读决策账单](docs/smart_auto_pro.md) |
| 手动双图几何 | `--warp-mode {homography,apap,layered_parallax}`、`--auto-lens-undistort`、`--extreme-matching`。配方中设置顶层 `local_flow_align: true` 开启局部对齐；更改配准后重建工程底图。 |
| 切缝与融合 | `--optimal-seam`、`--[no-]motion-aware-seam`、`--clone-mask`、`--[no-]hdr-color-harmony`、`--[no-]fast-hierarchical-seam`、`--[no-]tiled-multiband`、`--[no-]detail-enhance-warped`；避开人物不等于抹去人物。 |
| 修缝与边缘 | `--ai`、`--mask`、`--seed`、`--auto-router`、`--router-policy {local_only,hybrid_auto}`、`--defect-overlay`、`--allow-cloud`、`--outpaint {off,fast_local,local_sdxl,local_sdxl_v2,cloud_gpt26}`。[离线双程配方](configs/sdxl-inpaint-pro.yaml) |
| 多图与视频 | `--projection {auto,planar,cylindrical}`、`--[no-]straighten`；视频另用 `--video`、`--target-overlap`、`--[no-]reject-blur`（别名 `--[no-]deblur`）。[选帧记录](outputs/order14-video-pano-20261128/summary.csv) |
| 球面与网格 | `--spherical-360` 配 `--fov-deg`、`--pano-width`、`--export-viewer-html`、`--export-tiny-planet`、`--export-gpano-jpeg`；近似平面的打乱图块则用 `--mosaic-2d`、`--mosaic-model {auto,similarity,affine,homography}`。 |
| 成片子命令 | `audit IMAGE`：`--valid-mask`、`--seam-mask`、`--output-dir`。[六维体检](docs/order25_quality_audit.md)；`postprocess IMAGE`：`--output-dir`、`--config`、`--upright-mode`、`--color-preset`、`--erase-mask`、`--eraser-backend`、`--allow-cloud`。[后期指南](docs/order23-postprocess.md) |
| 浏览器服务 | `serve`：`--host`、`--port`、`--config`。默认仅监听本机，非多租户公网服务。[接口与限制](docs/web-studio.md) |

</details>

<details>
<summary><b>仓库导航与复现实验</b> · 从源码定位一次结果</summary>

| 目录 | 先看这里 |
|---|---|
| [looma/](looma/) · [xiyuan_mvp/](xiyuan_mvp/) · [configs/](configs/) | 拼接与交付入口，默认配置、SDXL 配方。 |
| [data/](data/) · [examples/](examples/) | 入门图对、实验素材及来源；大型权重不随 Git 分发。 |
| [scripts/](scripts/) · [tests/](tests/) | 工程与评测脚本、回归测试。[依赖清单](requirements/) |
| [outputs/](outputs/) · [deliverables/](deliverables/) | 冻结数值、原题裁窗与可带走的离线展厅。 |
| [docs/](docs/) | [操作手册](docs/web-studio.md)、[v3.0.0 复现与验收](docs/releases/v3.0.0.md)、[第三方材料](docs/delivery/模型与第三方材料.md)、[变更记录](CHANGELOG.md)。 |

在根目录、用已装好开发 / GUI 与实验依赖的环境执行：

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:QT_QPA_PLATFORM = 'offscreen'
$env:OPENCV_OPENCL_RUNTIME = 'disabled'  # Windows 回归固定使用 CPU OpenCV；不影响独立的 CUDA / SDXL 实验
python -m pytest -q
python -m xiyuan_mvp.studio_self_check
```

| 实验 | 重建入口 | 条件 |
|---|---|---|
| 有真值统计 | [analyze_order8_mega.py](scripts/analyze_order8_mega.py) | 需要冻结评分数据，不在本机重新推理。 |
| 本地 SDXL | [build_order12_kaggle.py](scripts/build_order12_kaggle.py) → [build_order12_report.py](scripts/build_order12_report.py) | 准备对应权重与 GPU 后执行；不是离线 CPU 冒烟。 |
| 离线 SDXL v2 补边 | [三图冻结协议与复跑步骤](scripts/order28/README.md) | 同一原图、掩膜及 v1 / 云端对照；实测路径需要本地权重与 CUDA，CPU 先验不是完整 GPU 推理。 |
| 8K 分块 | [run_order17_perf_superres.py](scripts/run_order17_perf_superres.py) | 对照定义和进程计时见上表链接。 |
| 局部光流 | [run_order27_local_flow_snap.py](scripts/run_order27_local_flow_snap.py) | 首次备好公开照片与历史 LoFTR 权重后可离线复跑。 |
| 自动决策 | [run_order29_smart_auto_pro.py](scripts/run_order29_smart_auto_pro.py) | 缺素材时先 `--fetch`，用 `--output-dir` 指定新目录；`--verify` 同时检查代码摘要。原冻结报告须用 `684e063` 复核。 |
| 四页实机 | [smoke_order30_web_v3.py](scripts/smoke_order30_web_v3.py) | 本机 Qt WebEngine / Chromium；不需要外部 CDN。 |

</details>

<details>
<summary><b>工单档案 #01–#30</b> · 逐项追到冻结产物</summary>

归档实验图保留发表时的页眉和读数；本页展示的 Web Studio 界面则是织幕 v3.0.0 的重新实机录制。

| # | 研究与交付 | # | 研究与交付 |
|---|---|---|---|
| 01 | [避障切缝](outputs/order1-seam-cut-20261127/) | 16 | [球面平差、离线环视](outputs/order16-spherical-360-20261128/) |
| 02 | [局部云端修缝](outputs/order2-gpt26-seam-20261127/) | 17 | [8K 分块与细节增强](outputs/order17-perf-superres-20261128/) |
| 03 | [完整评测与消融](outputs/order3-full-eval-20261128/) | 18 | [交互画笔与工程文件](outputs/order18-interactive-web-studio-20261128/) |
| 04 | [匿名评审工具与样题](deliverables/final-blind-eval/) | 19 | [v2.1 集成](outputs/v21-integration-check-20261128/) |
| 05 | [A · APAP](outputs/order5a-apap-20261128/) / [B · 离线 SDXL](outputs/order5b-sdxl-eval-20261128/) | 20 | [广角与极端匹配](outputs/order20-lens-extreme-20261128/) |
| 06 | [研究与答辩交付](docs/结题交付大礼包/) | 21 | [v2.2 集成](outputs/v22-mega-integration-20261128/) |
| 07 | [多图宽幅全景](outputs/order7-multi-pano-20261128/) | 22 | [无序平面拼图](outputs/order22-mosaic-2d-20261128/) |
| 08 | [20 组冻结基准](outputs/order8-mega-benchmark-20261128/) | 23 | [建筑扶正与成片后期](outputs/order23-postprocess-upright-20261128/) |
| 09 | [缺陷检测与自动路由](outputs/order9-auto-router-20261128/) | 24 | [v2.3 候选集成](outputs/v23-ultimate-release-20261128/) |
| 10 | [保留视野的补边](outputs/order10-outpaint-20261128/) | 25 | [六维无参考体检](outputs/order25-quality-audit-20261128/) |
| 11 | [v2.0 桌面与免安装包](outputs/order11-v2-release/) | 26 | [v2.4 统一交付](outputs/v24-grand-release-20261128/) |
| 12 | [离线 SDXL Pro 消融](outputs/order12-offline-sdxl-pro-20261128/) | 27 | [局部光流与五题回放](outputs/order27-local-flow-snap-20261129/) |
| 13 | [动态消除与分层视差](outputs/order13-dynamic-parallax-20261128/) | 28 | [离线 SDXL v2 补边 · T4 实测与逐图复核](outputs/order28-offline-sdxl-outpaint-v2-20261129/)：三图近黑率由 83.36% / 78.84% / 41.51% 降至 0.0001% / 0.04% / 2.42%。 |
| 14 | [视频扫拍](outputs/order14-video-pano-20261128/) | 29 | [Smart Auto-Pro](outputs/order29-smart-auto-pro-20261129/) |
| 15 | [HDR 曝光融合](outputs/order15-hdr-exposure-20261128/) | 30 | [Web Studio 四页实测](outputs/order30-web-studio-v3-20261129/) |

</details>

---

*本项目同时作为复旦大学「曦源」本科生学术研究资助计划（FDUROP）课题成果参与结项。*
