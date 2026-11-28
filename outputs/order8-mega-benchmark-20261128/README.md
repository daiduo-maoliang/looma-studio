# Order 8 — 20 组冻结接缝评测

本目录将**生成、离线评分、推断统计**分开。真实实拍没有独立真值，不与受控纹理混合打分；保护区承诺指各神经修复相对其生成底图，而非传统融合相对另一种融合算法。

| 入口 | 内容 |
|---|---|
| `fixtures/manifest.json`、`fixtures/README.md` | 20 个样例的输入、对齐约定、源哈希、像素网格、评分支持域 |
| `cloud/manifest.json` | 仅接收底图裁窗与透明度掩码的请求及回图摘要；`--verify` 可在无网下复核 |
| `kaggle-sealed.json`、`kaggle-kernel.json`、`kaggle-out/` | 私有上传清单、内核状态、原始输出与校验回执 |
| `mega_metrics_12truth.csv` | 12 × 6 行；从 T4 原始结果按字节复制，不用历史 LPIPS 补空 |
| `mega_real_8.csv` | 每行同一原图 A 坐标下的四种方法、文件摘要、推理计时与修复锁区 |
| `statistical_tests.csv`、`summary.json` | 原始与校正 p 值、配对效应及 CI、W/T/L、均值、样本标准差及 CI |
| `charts/`、`figures/` | 300 DPI 统计图与同位置细节对照图 |

## 复核已有结果（不产生 API 费用）

在项目根目录执行：

```powershell
.venv\Scripts\python.exe scripts\prepare_order8_fixtures.py --group all
.venv\Scripts\python.exe scripts\run_order8_cloud.py --verify
.venv\Scripts\python.exe scripts\analyze_order8_mega.py
$env:QT_QPA_PLATFORM='offscreen'; .venv\Scripts\python.exe -m pytest -q
```

原生成管线入口为 `scripts/run_order8_cloud.py --cases A B C R`（已有成功签名断点跳过；新编辑使用项目配置）与 `scripts/build_order8_kaggle.py`。后者的顺序为 `build --stage full`、`create`（已有私有数据集改用 `version`）、`push`（仅 Kaggle 内核）、`monitor`、`fetch`。签名、保护区或完整性不一致时应停止，不跨签名复用结果。新机器上需要还原私有输入和归档图像；Git 仅纳入汇总产物。

## 如何读表

- **评分**：同一张 T4 上的原生完整画布，空间 AlexNet LPIPS v0.1、11×11 高斯 SSIM（σ = 1.5），只归约冻结掩码中的位置；邻近上下文影响感受野。MAE 单位为 8 位像素级，PSNR 为 dB。各例等权，不按接缝面积加权。
- **耗时与显存**：`eval_elapsed_s` / `eval_peak_vram_mib` 是同机 CUDA 同步的评分开销（含驻留模型，不含文件 I/O）。`generation_*` 指原方法执行：传统 CPU、扩散 T4、云端请求。无法观测的服务端分配显存不填虚构的数值，也不计为 0。
- **统计**：分硬断缝 8、光照形变 4、全体 12；按 case_id 对齐，样本 SD，种子 2026，10,000 次 case 配对百分位 bootstrap。方法相对 comparator 改善记为正 gain；两侧 Wilcoxon 使用非零配对差的符号精确枚举，并列取平均秩。每个分层、每个指标的 15 对单独做 Holm 校正；LPIPS 为主要指标。胜率为 W / N，不丢弃并列例。小样本 CI 是探索性区间。不同变体可共享源素材，12 个唯一离线真值并不代表 12 种独立材质。
- **实拍**：羽化和 APAP+避障切缝覆盖全部 8 个场景；路口、隔离桩、万达基于 APAP 底图修复，另外 5 例保留原始 H/切缝底图，另设对齐的 APAP 对照。不能据此给实拍场景编写真值排名。
- **冻结修订**：最初的新增强光红砖沿用了 A 的中心裁片，真值字节完全相同。GPU 提交前因重复真值淘汰该版本，采用原图上不同的原生裁窗；A/C 冻结评分像素映回原图交集为零。只对新签名重新请求，旧回图保存在本机临时审计目录，不参加评分或择优。
