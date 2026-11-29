# Looma Studio · 织幕全景工作台

在现有项目环境运行 `python -m looma serve --port 8765`，打开 <http://127.0.0.1:8765/>。页面、HTTP 框架和工程封装都不需要额外安装依赖，不需要云服务、API 密钥或 CDN。图像计算仍使用项目已有的 OpenCV、NumPy、Pillow 等库。按 Ctrl+C 关闭，`--port 0` 可自动分配端口。

**没有 Python 的 Windows 用户：** 将 `LoomaStudio-v3.0.0-win64.zip` 完整解压（不能只取出 EXE），在解压后的 `LoomaStudio` 目录运行 `.\LoomaStudio.exe serve --port 8765`，然后用浏览器打开上面的地址。`/api/health` 中的 `brand` 为 `Looma Studio`，`version` 为 `3.0.0`，`studio_version` 为 `3.0`。模块探针验证代码可加载，不表示已安装离线 SDXL 的模型权重或 GPU 环境。从源码构建并校验该 ZIP 可运行 `python -m scripts.build_v2_release`。

## 从示例开始

| 标签 | 输入与操作 | 可以带走什么 |
|---|---|---|
| 双图精修 | 两张重叠照片；选择 APAP、局部光流及 HDR 选项后拼接，以三色画笔指定归属或改道，再扶正和调色 | 无叠加层的 PNG、局部 Photo Sphere JPEG、可继续编辑的 `.looma`（旧 `.xiyuan` 仍可打开） |
| 多图 / 360° | 3–12 张照片。普通模式接受连续重叠视图；球面模式需绕同一光心拍摄，回到起始方向并保持首尾重叠。内置示例会重新从输入照片求解 | 全景 PNG；球面模式另有小行星与独立 `viewer.html`，可直接拖动环视 |
| 视频扫拍 | 拖入一个可解码的 MP4，或试用内存生成的扫拍片段。查看总帧数、模糊剔除、入选关键帧和时间 | 扫拍全景 PNG |
| 网格 / 体检 | 上传 4–9 块有纹理和重叠的乱序平面图，检查邻接边与闭环；也可直接上传一张成片或从其他标签页一键送检 | 二维拼图 PNG、六维分数、雷达与热点图、包含证据的离线 HTML 证书 |

各模式都在当前电脑上运算，不调用云端修图。服务端图像处理固定使用 CPU，无需显卡或 OpenCL 驱动。浏览器中的 WebGL 查看器独立于服务端，不支持 WebGL 时会切换到 Canvas 软件环视。普通多图的查看器仅平移、缩放，不把两端接成虚假球面。无参考体检只提示可疑区域，不能证明原始场景的真实性。演示照片及许可见[内置样片清单](../xiyuan_mvp/web_demo/SOURCES.md)。

### 双图引导、后期与工程

若选「局部光流」，工作台先检查重叠区的局部对齐，再生成可画笔改道的底图；保存的工程记录这个选择。若只想得到一张成片，可直接用同一对输入点击 **Smart Auto-Pro · 独立成片**：它在本机独立诊断、生成并提供下载，不替换正在编辑的工程；不要把它的成片坐标当成画笔底图坐标。

1. 把一对有纹理、有重叠的 PNG/JPEG 分别拖到 A/B 方框，执行拼接；没有素材时点击「试用示例」。APAP 有足够局部几何证据才替代全局单应；HDR 开关在计算画笔缓存前对两幅图的曝光与白平衡作和谐化。
2. 看不清重影时，切到「重叠预览」检查配准后的两图平均叠加。红线是所有权实际交界；绿笔保留上传的 A，蓝笔保留 B，黄笔让拼缝绕行。橡皮擦清除经过位置的三层笔迹。大小滑块以原生画布像素为单位；可用鼠标、触笔或触摸。
3. 默认松笔后等待 24 ms 合并连续笔迹，再用缓存重切；也可关掉「松笔重切」手动应用。此等待时间不等于端到端延迟。拖动对比滑块：分隔线左边为自动版，右边为引导版（或选中的重叠预览）。拼缝线和笔迹不会烙进导出图。无笔迹的指标显示「—」。
4. 「保存工程」和「导出 PNG」会先应用未提交的笔迹。「打开工程」会校验输入并在新的会话中重新渲染，不会拿缩略图冒充原图。**请主动保存**；关闭服务、会话过期或被淘汰后不能依靠浏览器恢复。
5. 后期始终以最后一次改道的无损结果为底图，不会叠加上一次的色调。扶正依赖可信直线，无证据时保持原图；重新画笔会回到配准坐标系并清除后期。GPano 导出采用标称 90° 水平视场将平面成片重投影为等距柱状裁片，写入标准 APP1 XMP 与虚拟球面裁框，**不代表拍到了完整球面**；要保留原像素请导出 PNG。

## HTTP 协议

所有写入端点均为 `POST`、`Content-Type: application/json`。字段中的 Base64 是原始标准编码，**不要**传 `data:…;base64,` 前缀、本机路径或远程 URL。

| 方法 / 路径 | 请求 | 响应 |
|---|---|---|
| GET / | 无 | 单文件 HTML |
| GET /api/health | 无 | brand、version、modules、active_sessions |
| POST /api/stitch | left_b64、right_b64，可选 parameters（max_feature_size 为 128–1600 的整数，apap、hdr、local_flow_align 为可选布尔值） | 新会话与渲染结果 |
| POST /api/auto-pro | images_b64 数组（恰好两张）；不接受其他参数或云端授权 | 独立 session_id、stitched_b64、download_url 与 auto_pro 决策报告 |
| POST /api/seam-brush | session_id、masks | 同会话新结果；每次**整组替换**蒙版 |
| POST /api/project/save | session_id | project_b64（解码为 ZIP 格式 .looma 工程） |
| POST /api/project/load | project_b64 | 新会话、原自动版、重新渲染结果及三层蒙版 |
| POST /api/postprocess | session_id，可选 upright_mode、color_preset、intensity、export_gpano | stitched_b64、metrics；请求 GPano 时另有 gpano_b64 |
| POST /api/multi-stitch | images_b64 数组或 use_demo:true；mode 为 panorama（默认）或 spherical_360 | session_id、stitched_b64、download_url、metrics、viewer_url；球面另有 planet_b64 |
| POST /api/video-pano | video_b64 或 use_demo:true | session_id、stitched_b64、download_url、metrics、keyframes（原帧序号与 JPEG 缩略图） |
| POST /api/mosaic-2d | images_b64 数组或 use_demo:true | session_id、stitched_b64、download_url、metrics 与实测 edges |
| POST /api/audit | image_b64 **或** session_id | scores（六维）、grade、overall_score、recommendations、defects、card_b64、hotspot_b64、certificate_url |
| GET /api/viewer/&lt;job_id&gt;、/api/audit-cert/&lt;job_id&gt;、/api/download/&lt;job_id&gt; | 使用响应内链接，不接受路径或文件名 | 相应的自包含 HTML 或无损 PNG |

`upright_mode` 取 `none`、`level_only` 或 `auto_full`；五种 `color_preset` 为 `natural`、`cinematic_teal_orange`、`classic_chrome`、`architectural_crisp`、`monochrome_fine`，强度为 [0, 1]。后期指标 `before_deg/after_deg` 为检测到的竖线平均绝对偏角（不可测为 null），另返回实际旋转与保留面积。体检通过会话读取的始终是当前成片，包括已应用的后期。

`/api/health` 的版本来自当前 Python 包；`modules` 记录服务启动时各引擎能否导入以及页面资源是否就绪。缺失时返回 HTTP 503，不输出异常细节。此检查不加载模型，也不表示执行过实际拼接。

渲染结果含 `session_id, stitched_b64, before_b64, overlap_b64, old_path, new_path, metrics, masks`。三种图片和蒙版均为全画布无损 PNG。路径是画布坐标系（左上原点）的 **[x,y] 边界像素集合**；边界可能不连通，不能把整个数组当作一根折线。`masks` 的键为 `keep_left, keep_right, avoid_seam`；均须是同尺寸、像素值为 0/255 的不透明黑白 PNG，省略的层为空。

最小 Python 客户端（将 a.png / b.png 换成自己的重叠图）：

```python
import base64, json, urllib.request
from pathlib import Path

base = "http://127.0.0.1:8765/api/"
def post(route, obj):
    req = urllib.request.Request(base + route, json.dumps(obj).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)

def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")

s = post("stitch", {"left_b64": b64("a.png"), "right_b64": b64("b.png")})
# 准备好与返回画布同尺寸的二值 brush.png 后：
s = post("seam-brush", {"session_id": s["session_id"], "masks": {"keep_left": b64("brush.png")}})
Path("panorama.png").write_bytes(base64.b64decode(s["stitched_b64"]))
z = post("project/save", {"session_id": s["session_id"]})
Path("looma-project.looma").write_bytes(base64.b64decode(z["project_b64"]))
restored = post("project/load", z)
```

## 算法、工程与边界

- 使用缓存的 B→A 单应矩阵与画布变换；适配横向、纵向及反向平移。基于颜色与梯度差异的能量场中，对每个候选切分点累计所有权违例与禁行代价，再作带连续性限制的动态规划。不可用的源像素不参加覆盖。若互相矛盾，重叠区左笔优先，右笔违例仍记入满足率。对单路径无法分开的保留笔迹强制赋予所有权，并重新提取真实边界。
- Keep 分母是该层所有涂色像素；Avoid 衡量穿过笔迹且**未被实际接缝命中**的有效重叠扫描线比例。若画满整个重叠区，不保证能避开。`recut_ms` 包含蒙版验证、求解和合成，不含上传、注册、PNG/Base64 编解码与显示。低对比交界做窄带羽化，不修改保留笔迹或独占区；不等同于曝光统一、去除全部视差或生成式修复。
- v1 工程内嵌两幅源图、三层 PNG、preview.png 及 manifest.json（时间、输入散列与尺寸、画布矩阵、渲染配置、笔迹计数和最近指标）。HTTP 导入的原始文件字节保留不变，**可能包含 EXIF**，不要公开私人照片的工程。仅接受已知成员名、版本和可验证的内容；不将压缩包解压到文件系统，不跟随工程指定的外部文件。像素复现检验以相同软件栈为准，ZIP 时间戳或运行耗时不用于比较。
- 双图工程与导出作品分开缓存：4 个可编辑工程；另有至多 16 组 / 合计 80 MiB 的不可变作品，均按最近使用次序淘汰，空闲 30 分钟失效。两个重计算槽，同一双图会话串行更新；不合并不同客户端同时提交的笔迹。服务关闭后这些链接失效，下载的 HTML 则可脱离服务打开。
- 传输上限：单张输入 18 MiB、工程 48 MiB、JSON 请求 68 MiB。双图/网格/普通全景画布至多 400 万像素；输入图单边至多 8192，组图原始像素合计至多 1600 万。球面输出为 1536×768，未覆盖的球面区域不会虚构补画。复杂画笔边界超过 65,536 采样点会被拒绝。
- 视频只接受自包含 MP4（不接受外部引用、播放列表或 URL），至多 32 MiB、1200 帧、210 万像素/帧及累计 4 亿解码像素；受本机 OpenCV 编解码器支持范围限制。上传的数据只在私有临时目录以固定文件名供解码，完成或失败后清除；示例不写入视频。
- 常见状态码：400（输入、蒙版、工程或配准不合法）、403（Host / Origin 不匹配）、404（接口或会话不存在）、413（请求体过大）、415（不是 JSON）、429（繁忙）。默认仅绑定回环；服务**没有身份验证或 TLS**。不要公开映射端口。跨设备使用时优先用受控的本地端口转发，而非直接绑定公网地址。

## 复核

`QT_QPA_PLATFORM=offscreen` 下运行 `python -m pytest -q`，以及 `python -m scripts.smoke_order30_web_v3`。后者使用临时 Qt Chromium 配置、真实回环 HTTP 与原生鼠标操作，输出[逐请求记录与四张原始截图](../outputs/order33-looma-rebrand-20261129/)。使用 `python -m scripts.build_readme_plates` 从原始截图生成[主页四页拼板](assets/showcase-web-studio-v3.png)和封面。

在工作树根目录设置 `PYTHONPATH` 后运行 `python scripts/run_order18_web_studio.py`。首次仅为实验 A 下载清单中固定哈希的研究照片，缓存后用 `--offline` 重跑；日常 Studio 不联网。实验 B 用可再分发的 CC0 受控图对和独立解释器核实工程重载。实验 C 通过真实回环 HTTP 记录延迟、状态码及并发结果。另可用 `python scripts/smoke_order18_browser.py` 做实际 Chromium 画笔、导出和工程恢复冒烟（仅此开发验证需要 QtWebEngine）。
