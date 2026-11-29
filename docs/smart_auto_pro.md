# Smart Auto-Pro：如何读懂一次双图决策

Auto-Pro 是独立的双图入口，不是把手动配置里的开关全部打开。桌面把两张有重叠的照片拖入双图工作区，再点 **一键 Pro 智能模式**。命令行使用新目录：

```console
python -m xiyuan_mvp left.jpg right.jpg --auto-pro --output-dir out
```

成功得到 `out/panorama.png` 和 `out/auto_pro_report.json`。在 Python 中：

```python
from xiyuan_mvp.smart_auto_pro import diagnose_and_stitch_auto_pro

result = diagnose_and_stitch_auto_pro(left_bgr, right_bgr)
print(result.plan.warp_mode, result.plan.enabled_modules)
for d in result.decision_trace:
    print(d["stage"], d["module"], d["status"], d["reason"], d["evidence"])
```

只接受图片路径或至少 16×16 的三通道 uint8 BGR 数组。没有可信配准时抛出 `RegistrationError`，不把并排摆放的照片算作成功。报告中的空值表示未获得该测量，不是测得零。

| 阶段 | 决策证据 | 保守策略 |
|---|---|---|
| 拍摄环境、镜头 | 两图灰度分位数、初始 SIFT 内点；径向模型矫正前后留出点 RMSE | 单纯背光不代表需要救援；三级匹配逐级尝试，不强行跑满。镜头矫正须有实质收益并能重新配准，证据不足则保留原像素。 |
| 深度 | 原图坐标下的单应性残差向量、独立位置邻域投票、第二平面可解释的比例 | 小而孤立的移动区域不应拉弯整张图。只有空间一致且模型通过几何守卫才采用局部网格或双平面，否则用全局 H。 |
| 亮度、色偏、运动 | 重叠区未剪裁配对样本的有符号 CIE Lab 差；经曝光补偿后足够大、紧凑的差异连通块 | 曝光或色偏须方向一致；动态模块只让拼缝绕行，绝不凭两帧判断谁是“多余的人”。 |
| 画布、细节 | 原生画布像素数；相同纹理块上相对清晰度与所有权分区的复核 | 严格大于 3,500,000 像素请求分层切缝和分块多频段。遇到运动或分层保护时，受约束图割优先于快速切缝，报告列明实际后端。增强时锁定锚定像素。 |
| 拼缝、交付 | 无参考拼缝扫描的持续性、结构分量与原画布定位框；对最终图及有效覆盖运行六维体检 | 默认只标出疑点，未找到可用窗口不等于没有缺陷。体检不参与选择照片、调参或评测标签匹配。 |

**隐私与授权。** 桌面一键模式纯离线。Python 的 `allow_cloud_ai=True` 或 CLI 的 `--allow-cloud` 仅授权本次调用；高分且有结构证据、缺陷聚集在局部、项目云配置可用时才发送缺陷裁窗。授权可能产生费用。守卫不通过或云服务失败则交付离线底图；不把服务响应、路径或凭据写入账单。保护区外像素不重绘。成片本身仍可能包含输入照片上的人物或文字，一键拼接不等于匿名化。

**评测复跑。** 环境需包含项目依赖；在工作树根目录将 `PYTHONPATH` 设为当前目录，首次运行 `python scripts/run_order29_smart_auto_pro.py --fetch` 取回公开清单中缺失的上游实拍素材并校验，已有缓存后去掉 `--fetch` 即可离线复跑。基线使用项目默认双图配置，不用桌面预设。两臂从相同 BGR 数据独立开始，统一对最终栅格和覆盖掩膜评分；预先定义的场景标签、已知变形、未退化照片只供外部评测器。每组报告有源像素摘要、输入构造、启用项、分数、耗时及可用的独立对照指标。总体微平均 Precision/Recall 把 APAP 与双平面归为同一视差家族；真实混合场景的额外触发不一定是物理误判。

生成后可用 `python scripts/run_order29_smart_auto_pro.py --verify` 在本机核验输入、实现摘要、JSON/CSV 与预览；另外运行 `python scripts/order29_control_probes.py` 可复跑独立采样网格上的连续视差、双平面与模糊探针。探针是可控构造，**不计入**十场景 P/R。[完整决策账单](../outputs/order29-smart-auto-pro-20261129/auto_pro_report.json) · [补充探针读数](../outputs/order29-smart-auto-pro-20261129/control_probes.json)

六维分数是无参考的诊断指标，不是真实三维误差或人工审美分数。例如，冷调对的两侧色偏明显收敛，体检总分却没有升高。补充探针中，两种静态视差都额外触发了运动避障：两帧在遮挡显露、运动与视差共存、重复纹理、重叠过窄或接近全黑时，不能保证区分所有原因。分块限制融合工作集，并不意味着整条管线是流式或可处理任意大小画布。
