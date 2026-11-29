# 曦源项目结题材料

## v3.0 定稿 · Looma Studio

| 用途 | 文件 |
| --- | --- |
| 研究报告 | [Word 正本](01-结题研究报告/复旦曦源结题研究报告-v3.0.docx) · [带证据链接的 Markdown](01-结题研究报告/复旦曦源结题研究报告-v3.0.md) |
| 答辩 | [宽屏 PPT](02-结题答辩材料/复旦曦源结题答辩-v3.0.pptx) · [8 分钟逐字稿](02-结题答辩材料/8分钟答辩逐字讲稿-v3.0.md) · [30 题问答](02-结题答辩材料/评委与导师高频QA30题-v3.0.md) |
| 盲评与申报 | [匿名聚合结果](../../outputs/blind-eval-summary-20261129/blind_eval_summary.md) · [V3.0 软著申报包](../软件著作权申报包-织幕V3.0/) |

[定稿质检回执](../../outputs/order35-final-defense/acceptance.json)记录逐件摘要、Office 实际分页和隐私扫描。单独转发可用内嵌全部图片的 Word 和 PPT；Markdown 的原图和证据链接按仓库目录解析。重建使用项目环境运行 `python scripts/build_order35_defense.py`。本地留有匿名原件时，追加 `--ballot outputs/blind-eval-user-20261129.json` 核对汇总，不提交原始答卷。

## v1.0 历史归档及共用财务模板

| 用途 | 入口 |
| --- | --- |
| 提交研究报告 | [Word 正本](01-结题研究报告/复旦曦源结题研究报告-v1.0.docx) · [Markdown 阅览版](01-结题研究报告/曦源结题研究报告-v1.0.md)；单独转发 Markdown 时附同目录 `figures/` |
| 上台答辩 | [演示文稿](02-结题答辩材料/复旦曦源结题答辩-v1.0.pptx) · [逐页逐字稿](02-结题答辩材料/8分钟答辩逐字讲稿.md) · [评委问答](02-结题答辩材料/评委与导师高频QA25题.md) |
| 经费填报 | [财务日志模板](03-财务日志/FDUROP财务日志模板.xlsx)；先填明细，预算与决算汇总自动计算 |
| 软件著作权申请初稿 | [源程序鉴别材料](04-软件著作权材料/曦源图像无缝拼接系统V1.0-源程序鉴别材料.docx) · [用户操作说明书](04-软件著作权材料/曦源图像无缝拼接系统V1.0-用户操作说明书.docx) |

软著材料按普通交存准备。正式申请时另行填写申请表、准备权属证明；材料范围与鉴别材料要求见国家版权局[《计算机软件著作权登记办法》第九至十一条](https://www.ncac.gov.cn/xxfb/flfg/bmgz/202410/t20241015_869486.html)。

## v1.0 历史回填流程（不修改 v3.0）

向评审分发 `deliverables/final-blind-eval/index.html` 与同级 `images/`，不要同时分发主持人用的答案映射。每位评审答完全部题目后，下载匿名 JSON。主持人先关闭报告和答辩文件，在仓库根目录运行：

```powershell
.venv\Scripts\python.exe scripts/inject_blind_eval_to_report.py blind_eval_results.json
```

有多份答卷时，把**本轮全部独立答卷**作为空格分隔的多个路径传入。命令按整批重新计算，不累加旧汇总。有效题次、胜负、打平和“都不好”将同步进入第 4.6 节及答辩第 13 页；讲稿和问答随之更新。原始答卷不复制到交付包。仅演练时，请追加 `--output-root .work/盲评演练`，不改正式材料。

## 离线复建

在仓库根目录运行下列命令。构建读取归档实验文件、源码与真实截图，不启动模型或请求云端编辑。

```powershell
.venv\Scripts\python.exe -m pip install -r requirements/final-delivery.txt
.venv\Scripts\python.exe scripts/build_final_report.py
.venv\Scripts\python.exe scripts/build_defense_deck.py
.venv\Scripts\python.exe scripts/build_copyright_materials.py
.venv\Scripts\python.exe scripts/verify_final_delivery.py
```

正式盲评汇总保存在本地 `outputs/order6-delivery/blind_eval_summary.json`；独立重建报告、答辩时自动读取。实际填报前保留模板副本，在提交版补充负责人、指导教师和票据信息。重建会覆盖程序生成的同名文件。

原生 8 GB 显卡验收与盲评相互独立。准备好本地模型缓存后，在目标机器运行 `.venv\Scripts\python.exe scripts/run_8gb_acceptance.py` 并保存设备记录和运行产物；`--dry-run` 只检查环境，不代表通过实机验收。
