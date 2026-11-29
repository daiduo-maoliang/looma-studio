# Order 28 · 离线全景补边复测

默认模式未变。CLI 用 `--outpaint local_sdxl_v2`，或设置
`outpainting.mode: local_sdxl_v2`。`outpainting.ring_width` 是**原图像素**下的最大环宽
（默认 128，本次复测 160）；历史 `local_sdxl` 保留作 v1。直接调用示例：

```python
from xiyuan_mvp.outpaint_borders import outpaint_borders

image, audit = outpaint_borders(
    panorama_bgr_u8, valid_mask_u8, mode="local_sdxl_v2", ring_width=160,
    sdxl_options={"model_id": "/offline/models/sdxl", "seed": 2026},
)
```

掩膜非零即受保护，不从像素颜色推断有效区。先验在邻近真实边界向内反射纹理，
用半径 48 px 邻域估计颜色均值与方差，并加入有种子的微纹理。每个距离环只写一次：
以前一轮原尺寸结果作条件，仅在本环做扩散、Lab 低频锚定和羽化，最后从原图恢复
**所有有效像素**。传入的初始 RGB 不含空洞零值哨兵；SDXL 自身的掩膜条件没有被移除。
编辑异常直接报错，不把 CPU 先验充作扩散成功。模型每图加载一次，跨环复用；
长边 1024、短边取 8 的倍数，FP16 / CPU offload / VAE slicing + tiling。

## 复现顺序（从仓库根目录）

1. 指定已认证的 Kaggle CLI 可执行文件（`KAGGLE_CLI`）并设置 `PYTHONPATH` 为仓库根目录。
   已有的私有 Order 12 离线权重及六个实拍图/掩膜是必要输入。权重不随代码发布。
2. **仅在确实要新跑 GPU 时**：`python -m scripts.order28.kaggle submit`。默认请求 T4，
   内核运行限时 900 秒；`verify` 回读**远端**隐私、GPU、互联网开关、挂载关系和代码，
   `monitor` 查询该版本，排队达到 25 分钟就停止等待。不要为比较排队速度同时占两份 GPU。
3. COMPLETE 后运行 `python -m scripts.order28.kaggle fetch`。长连接失败可改用
   `python -m scripts.order28.fetch`（需同版本 Kaggle SDK），按 HTTPS 字节范围重试并
   验证整体 SHA-256。作业不访问云端对照图。`run.json` 是去敏运行回执；临时 ZIP 不进 Git。
4. 如未保存旧版原尺寸图，运行仓库既有的 `python -m scripts.order12.fetch_ranges`
   取回经过指纹核验的 Order 12 归档（同一 Kaggle SDK）。云端对照直接使用已归档的
   Order 10 原尺寸 PNG，不重新调用云服务。执行 `python -m scripts.order28.report`
   和 `python -m scripts.order28.review` 重算三方指标、四列图、CPU 先验诊断和固定局部对照。

## 读数

- 比率只在**原始空洞**计算：纯黑要求三个通道都为 0；近黑要求三个通道都 ≤16 DN。
  数量和分母一起保留。边界跳变复用 Order 12 四邻接跨界像素对的通道平均绝对差。
- `summary.json` 同时保留 Lab/羽化前的逐环提案近黑数，`review.json` 另给最终
  近黑区域的最大八连通分量，辅助区分零星暗像素和成片暗楔，不当作场景真实度评分。
- 耗时含每图模型加载、推理、CPU 原尺寸合成与释放，不含集群排队。Allocated 与
  reserved 是 PyTorch 两种不同的峰值口径，均非整卡功耗或显存总占用。
  云端显存不可观测，保留空值；每图计时口径沿用历史回执。
