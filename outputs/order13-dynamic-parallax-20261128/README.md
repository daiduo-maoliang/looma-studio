# Order 13 · 四组实拍复核

[四组总览](dynamic_parallax_4_overview.png) · [逐例数值](summary.csv) · [完整协议与指标](summary.json)

**动态双人不是两个检测框就能判定的。** 运动检测只在共同可见区域找差异并给切缝加权；不会把路人自动判定成分身。操场由人工选中右侧姿态与投影，生成补草坪；万达采用另一帧实拍到的完整行人和空地，不把其他行人送去重绘。每个动态案例的 `cases/<id>/` 包含同尺寸无损 PNG：`before_erase`、`after_erase`、`clone_mask`、`changed_pixels`。两次结果的保护区比较的是**消除前后**，不是拿不同拼接方法作差。

**几何分数有两个口径，都以原图 A 像素计。**

- 光学特征匹配先去重，按固定随机种子切出 25% 留点，再只用训练集拟合；三种方法在同一组、被两个冻结平面之一解释的留点上评分。分前景/背景以及剔除数量均在 JSON。联合 RMSE 是合并点的平方误差均值开方，不是两个平面 RMSE 的算术平均。
- 独立人工标记杯缘、杯底、桩顶、建筑等显著位置，不按模型误差删点。这组误差明显更大；前景立体物并不都落在拟合出的同一平面上。保留完整杯子还依赖避开高形变区的切缝。零折叠指接受的连续双线性网格；单侧的刚性外观合成面积另列，不计作几何对齐精度。

## 复跑

以下命令在 worktree 根目录执行，主仓只读。其中仅明确选 `cloud_gpt26` **且未命中响应缓存**时可能付费。

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$py = '..\..\.venv\Scripts\python.exe'
$survey = '..\..\outputs\midterm-survey'
# 已有产物：离线复核保护区、逐例指标、当前机器的原生检测性能。
& $py scripts/order13_dynamic_cases.py --survey $survey --audit-existing
# 如需从源素材重算动态照片（操场使用项目凭据，断点响应按内容寻址）：
# & $py scripts/order13_dynamic_cases.py --survey $survey --engine cloud_gpt26
& $py scripts/order13_layer_cases.py --source $survey
& $py scripts/order13_publish.py
```

## 在程序中使用

- 桌面「双平面分层对齐」用于极端视差双图；「运动感知避障切缝」可以单独开启。「消除分身」读取当前全景坐标下的黑白 PNG，白色可跨缝或伸入单侧区，黑色一律不得改动。云操作每次询问。
- Python/YAML：`registration.warp_mode: layered_parallax`，`dynamic_ghost.motion_aware_seam: true`；`dynamic_ghost.engine` 可为 `fast_local`、`local_sdxl` 或 `cloud_gpt26`。调用 `pipeline.erase_clone(result, clone_mask)` 对**当前成片**操作；或把 `clone_mask=` 传给 `pipeline.run` 作为最后一步。云端还需 `cloud_confirmed=True`。已知有另一帧可靠观测时可用 `restore_observed_pose`，避免不必要的合成。
