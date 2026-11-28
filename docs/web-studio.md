# Web Studio：双图引导拼缝

在现有项目环境运行 `python -m xiyuan_mvp serve --port 8765`，打开 <http://127.0.0.1:8765/>。页面、HTTP 框架和工程封装都不需要额外安装依赖，不需要云服务、API 密钥或 CDN。图像计算仍使用项目已有的 OpenCV、NumPy、Pillow 等库。按 Ctrl+C 关闭，`--port 0` 可自动分配端口。

## 使用

1. 把一对有纹理、有重叠的 PNG/JPEG 分别拖到 A/B 方框，点击「配准并拼接」。也可以点击「试用示例」练习，内置地形为程序绘制，不是真实实验样本。
2. 看不清重影时，切到「重叠预览」检查配准后的两图平均叠加。红线是所有权实际交界；绿笔保留上传的 A，蓝笔保留 B，黄笔让拼缝绕行。橡皮擦清除经过位置的三层笔迹。大小滑块以原生画布像素为单位；可用鼠标、触笔或触摸。
3. 点击「实时重切拼缝」，不重新匹配特征点。拖动对比滑块：分隔线左边为自动版，右边为引导版（或选中的重叠预览）。拼缝线和笔迹仅供查看，不会烙进导出图。无笔迹的指标显示「—」。
4. 「保存工程」和「导出 PNG」会先应用未提交的笔迹。「打开工程」会校验输入并在新的会话中重新渲染，不会拿缩略图冒充原图。**请主动保存**；关闭服务、会话过期或被淘汰后不能依靠浏览器恢复。

## HTTP 协议

所有写入端点均为 `POST`、`Content-Type: application/json`。字段中的 Base64 是原始标准编码，**不要**传 `data:…;base64,` 前缀、本机路径或远程 URL。

| 方法 / 路径 | 请求 | 响应 |
|---|---|---|
| GET / | 无 | 单文件 HTML |
| GET /api/health | 无 | version、modules、active_sessions |
| POST /api/stitch | left_b64、right_b64，可选 parameters（max_feature_size 为 128–1600 的整数） | 新会话与渲染结果 |
| POST /api/seam-brush | session_id、masks | 同会话新结果；每次**整组替换**蒙版 |
| POST /api/project/save | session_id | project_b64（解码为 ZIP 格式 .xiyuan） |
| POST /api/project/load | project_b64 | 新会话、原自动版、重新渲染结果及三层蒙版 |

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
Path("panorama.xiyuan").write_bytes(base64.b64decode(z["project_b64"]))
restored = post("project/load", z)
```

## 算法、工程与边界

- 使用缓存的 B→A 单应矩阵与画布变换；适配横向、纵向及反向平移。基于颜色与梯度差异的能量场中，对每个候选切分点累计所有权违例与禁行代价，再作带连续性限制的动态规划。不可用的源像素不参加覆盖。若互相矛盾，重叠区左笔优先，右笔违例仍记入满足率。对单路径无法分开的保留笔迹强制赋予所有权，并重新提取真实边界。
- Keep 分母是该层所有涂色像素；Avoid 衡量穿过笔迹且**未被实际接缝命中**的有效重叠扫描线比例。若画满整个重叠区，不保证能避开。`recut_ms` 包含蒙版验证、求解和合成，不含上传、注册、PNG/Base64 编解码与显示。低对比交界做窄带羽化，不修改保留笔迹或独占区；不等同于曝光统一、去除全部视差或生成式修复。
- v1 工程内嵌两幅源图、三层 PNG、preview.png 及 manifest.json（时间、输入散列与尺寸、画布矩阵、渲染配置、笔迹计数和最近指标）。HTTP 导入的原始文件字节保留不变，**可能包含 EXIF**，不要公开私人照片的工程。仅接受已知成员名、版本和可验证的内容；不将压缩包解压到文件系统，不跟随工程指定的外部文件。像素复现检验以相同软件栈为准，ZIP 时间戳或运行耗时不用于比较。
- HTTP 仅支持双图，未启用扩图；多图、投影、扩图仍用原 CLI。进程内保留最近 4 个会话，空闲 30 分钟过期；两个重计算槽，同会话按请求串行更新，不合并不同客户端同时提交的笔迹。每幅/画布至多 400 万像素、单边 8192，每输入 18 MiB、工程 48 MiB、JSON 请求 68 MiB。照片过大请先等比例缩小。复杂边界超过 65,536 个采样点会被拒绝。
- 常见状态码：400（输入、蒙版、工程或配准不合法）、403（Host / Origin 不匹配）、404（接口或会话不存在）、413（请求体过大）、415（不是 JSON）、429（繁忙）。默认仅绑定回环；服务**没有身份验证或 TLS**。不要公开映射端口。跨设备使用时优先用受控的本地端口转发，而非直接绑定公网地址。

## 复核

在工作树根目录设置 `PYTHONPATH` 后运行 `python scripts/run_order18_web_studio.py`。首次仅为实验 A 下载清单中固定哈希的研究照片，缓存后用 `--offline` 重跑；日常 Studio 不联网。实验 B 用可再分发的 CC0 受控图对和独立解释器核实工程重载。实验 C 通过真实回环 HTTP 记录延迟、状态码及并发结果。另可用 `python scripts/smoke_order18_browser.py` 做实际 Chromium 画笔、导出和工程恢复冒烟（仅此开发验证需要 QtWebEngine）。
