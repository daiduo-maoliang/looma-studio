# 全景后期 · API 与复核

**先区分投影。** 建筑扶正处理的是直线仍为直线的透视画面（或已从球面取出的透视视窗）。不要对整张等距柱状图套一个平面单应性；左右缝、两极和投影都会失真。GPano 不改变投影。本次 [360° 样片](../outputs/order23-postprocess-upright-20261128/demo_gpano_360.jpg) 使用了[真正的球面照片](../data/order23/SOURCES.md)。

```python
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.upright_geometry import analyze_vertical_tilt, auto_upright_perspective
from xiyuan_mvp.smart_eraser import erase_object_in_panorama
from xiyuan_mvp.pano_postprocess import apply_color_preset, inject_gpano_xmp_jpeg, read_gpano_xmp_jpeg

view = read_image("facade.png")                     # uint8 BGR
result, diag = auto_upright_perspective(view, mode="auto_full", strength=1, auto_crop=True)
write_image("upright.png", result)

# 单通道 bool 或 uint8 二值蒙版（0/1/255），与待修图同尺寸；影子也要涂进去。
mask = read_image("painted-mask.png")[:, :, 0]
clean, audit = erase_object_in_panorama(view, mask)   # offline，不联网
assert audit["outside_changed_pixels"] == 0
write_image("clean.png", clean)                      # 用无损格式保存此保证
graded = apply_color_preset(clean, "classic_chrome", intensity=0.65)
write_image("graded.png", graded)

# 输入必须已是真实的 2:1 球面，此步不解码重压 JPEG。
inject_gpano_xmp_jpeg("sphere.jpg", "sphere-tagged.jpg")
fields = read_gpano_xmp_jpeg("sphere-tagged.jpg")
```

- **扶正**：`level_only` 只转平，`vertical_only` 只从竖直线族估计滚转/灭点，`auto_full` 用一致的水平证据辅助。返回的 `homography` 从输入坐标映射到**最终输出**，含裁剪平移；`retained_fraction` 为保留的原图面积比例，不是输出像素数比例。缺乏证据或强度为零时不重采样。均值、中位数是共识线的长度/倾角加权绝对偏角。倾斜立面的檐线本来就可能不水平，所以此值不等同于地平线误差；报告另附已知相机姿态的检验。
- **消除**：云端需显式设置 `backend="cloud_gpt26"`。只发送目标方形 ROI 及 alpha 掩膜，不上传整份源文件、EXIF 或用户路径；ROI 仍包含相邻景物，小图可能全部落在 ROI 内，发送前检查隐私。离线优先采用结构传播与本地纹理块，云端做 Lab 锚定与多频段回贴；窄羽化只在蒙版内。大面积、强反射、重复几何未必能还原真实遮挡内容；边界统计衡量相邻像素色差，而非语义真实性。颜色预设或另存 JPEG 后，不再适用消除阶段的零漂移保证。
- **色彩**：`natural`、`cinematic_teal_orange`、`classic_chrome`、`architectural_crisp`、`monochrome_fine`，强度在 BGR 码值空间对原片与完整效果做线性插值；强度零或 natural 返回原像素的副本。
- **导出**：普通 JPEG/PNG 不自动推断投影。保存已裁切的等距柱状图时，用 API 指定原始球面尺寸 `full_width, full_height` 以及裁切原点 `left, top`；裁切宽高须与 JPEG 尺寸一致。不虚构朝向、拍摄日期及经纬度。不支持扩展 XMP 分片时会报错，不会悄悄覆盖。

### 重跑与证据

在工作树根目录设置 `PYTHONPATH` 为该根目录，用项目环境运行：

```powershell
$env:PYTHONPATH = $PWD.Path
python -m scripts.run_order23_postprocess                # 默认校验真实云端留档；不联网
python -m scripts.run_order23_postprocess --cloud off --out-dir outputs/order23-offline
# 明确需要重新付费时，选全新目录（两个目标各一次；不应与复核混用）：
python -m scripts.run_order23_postprocess --cloud live --out-dir outputs/order23-new-run
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q
```

[主报告](../outputs/order23-postprocess-upright-20261128/postprocess_report.json) 记录输入坐标、相机设置、每条测线、变换、裁剪、耗时、模型回执摘要及色彩/解码验证；[几何与消除总览](../outputs/order23-postprocess-upright-20261128/upright_and_eraser_overview.png) 和[色彩样张](../outputs/order23-postprocess-upright-20261128/color_presets_gallery.png) 来自同一轮数据。云端回放验证原图、蒙版与真实回贴结果的 SHA-256；复跑时照片不变，耗时可变。实拍消除指标以两个公开场景中的固定原生裁窗为整幅测试输入，展板再放大同一局部以便观察。未对第三方查看器做在线兼容性认证。
