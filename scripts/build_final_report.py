"""Build the Chinese final report from immutable Order 1–5 evidence (offline).

Usage: .venv/Scripts/python.exe scripts/build_final_report.py
Markdown and its figures directory remain portable during a staged rebuild.
"""
from __future__ import annotations
import argparse
import csv
import json
import shutil
import re
from pathlib import Path
from statistics import mean
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
DEST = ROOT / 'docs/结题交付大礼包/01-结题研究报告'
A1 = OUT / 'order1-seam-cut-20261127'
A2 = OUT / 'order2-gpt26-seam-20261127'
A3 = OUT / 'order3-full-eval-20261128'
A5 = OUT / 'order5a-apap-20261128'
B5 = OUT / 'order5b-sdxl-eval-20261128'
A6 = OUT / 'order6-delivery'
PILOT = OUT / 'proposal-core-20261126/kaggle-run-20261127/reports/paired_metrics.csv'
GUI = A6 / 'gui_overview.png'
TESTS = A6 / 'baseline_tests.json'
KEY = ROOT / 'deliverables/final-blind-eval/answer_key.json'
PAGES = 'https://patimaheira283-hash.github.io/xiyuan-stitch/'
MD = '曦源结题研究报告-v1.0.md'
WORD = '复旦曦源结题研究报告-v1.0.docx'
TITLE = '复旦大学曦源项目结题研究报告'
SUBTITLE = '大视差图像配准与受保护的局部语义修缝'
METHODS = {'feather':'羽化', 'poisson':'泊松', 'optimal_seam':'避障切缝', 'old_sd15':'旧 SD1.5', 'sd15_cfg_fixed':'SD1.5 修正配置', 'sdxl_inpaint_25':'SDXL-25', 'sdxl_inpaint_lcm8':'SDXL-LCM8', 'gpt26':'GPT-2.6'}
SCENES = {'rew-anap-intersection-88514d1e':'路口红砖楼','ges-ges-18-railstation-1-3afa9293':'火车站台','rew-apap-railtracks-76259972':'铁路道岔','lpc-cup-e95e0f77':'单杯近景','rew-fcase-guardbar-e6936384':'隔离桩','ges-apap-01-garden-b6f9916a':'花园路沿','rew-rew-wall-de776f7d':'石墙地面','openpano-example-data-cmu0-ca577bf1':'CMU 校园'}
REFS = [
'SUN J, SHEN Z, WANG Y, et al. LoFTR: detector-free local feature matching with transformers[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE, 2021: 8922-8931.',
'ZARAGOZA J, CHIN T J, BROWN M S, et al. As-projective-as-possible image stitching with moving DLT[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE, 2013: 2339-2346.',
'PÉREZ P, GANGNET M, BLAKE A. Poisson image editing[J]. ACM Transactions on Graphics, 2003, 22(3): 313-318.',
'KWATRA V, SCHÖDL A, ESSA I, et al. Graphcut textures: image and video synthesis using graph cuts[J]. ACM Transactions on Graphics, 2003, 22(3): 277-286.',
'BURT P J, ADELSON E H. A multiresolution spline with application to image mosaics[J]. ACM Transactions on Graphics, 1983, 2(4): 217-236.',
'ROMBACH R, BLATTMANN A, LORENZ D, et al. High-resolution image synthesis with latent diffusion models[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE, 2022: 10684-10695.',
'PODELL D, ENGLISH Z, LACEY K, et al. SDXL: improving latent diffusion models for high-resolution image synthesis[EB/OL]. (2023-07-04)[2026-11-28]. https://arxiv.org/abs/2307.01952.',
'ZHANG L, RAO A, AGRAWALA M. Adding conditional control to text-to-image diffusion models[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision. Piscataway: IEEE, 2023: 3836-3847.',
'LUO S, TAN Y, HUANG L, et al. Latent consistency models: synthesizing high-resolution images with few-step inference[EB/OL]. (2023-10-06)[2026-11-28]. https://arxiv.org/abs/2310.04378.',
'ZHANG R, ISOLA P, EFROS A A, et al. The unreasonable effectiveness of deep features as a perceptual metric[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. Piscataway: IEEE, 2018: 586-595.'
]

def js(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def fmt(x,n=2):
    return '—' if x in (None,'') else f'{float(x):.{n}f}'

def decrease(base,new):
    return 100*(base-new)/base

def build_content(blind):
    seam,cloud,bench,ap,xl = [js(p/'summary.json') for p in (A1,A2,A3,A5,B5)]
    full=rows(A3/'master_metrics.csv'); ab=rows(A3/'ablation_summary.csv')
    scale=rows(A3/'vram_scaling.csv'); upgrade=rows(B5/'master_sdxl_comparison.csv'); pilot=rows(PILOT)
    reg=ap['means']; ag=seam['aggregate']; sw=xl['group1_means']
    # Reconcile displayed values to case rows, not rounded headline prose.
    def metric(data, group, method, name):
        vals=[float(r[name]) for r in data if r['group']==group and r['method']==method and r[name]!='']
        return mean(vals) if vals else None
    for m in METHODS:
        for k,v in sw[m].items():
            value=metric(upgrade,'1',m,k)
            if (v is None)!=(value is None) or (v is not None and abs(v-value)>1e-7):
                raise ValueError(f'Order 5B summary mismatch: {m}/{k}')
    landmark=next(r for r in ap['details'] if 'intersection' in r['case_id'])['visual_landmarks'][0]
    g1=sw['gpt26']['lpips']; sdx=sw['sdxl_inpaint_25']['lpips']
    lp2=lambda m:metric(full,'2',m,'lpips')
    g2gain=decrease(lp2('poisson'),lp2('optimal_seam'))
    rmsegain=decrease(reg['global_rmse_px'],reg['apap_rmse_px'])
    cloudgain=decrease(sw['poisson']['lpips'],g1)
    ghostgain=decrease(ag['ghost_clear'],ag['ghost_optimal'])
    mem=max(float(r['peak_vram_mb']) for r in scale)
    xlmem=xl['max_peak_mib_by_arm']['sdxl_inpaint_25']
    locks=max(r['metrics']['protected_changed_pixels'] for r in cloud['cases'] if r['metrics'].get('protected_changed_pixels') is not None)
    nt=js(TESTS)['passed']; nq=len(js(KEY)['questions'])
    groupn={g:len({r['case_id'] for r in full if r['group']==g}) for g in ('1','2','3')}
    pending="已备妥盲评工具与一键验收脚本，待最终补测回填"
    items=[]
    def item(kind,*fields):items.append((kind,*fields))
    def h1(t):item('h1',t)
    def h2(t):item('h2',t)
    def h3(t):item('h3',t)
    def p(t):item('p',t)
    def note(t):item('note',t)
    def fig(path,cap):item('fig',path,cap)
    def tab(cap,head,data,widths):item('tab',cap,head,data,widths)
    def page():item('break')
    item('cover')
    page()
    h1('中文摘要')
    p(f"复杂纹理拼接的接缝有两种成因：同一物体被投影到不同位置，或被选中的纹理在边界处不连续。曦源系统先修正可观测的几何误差，再沿差异较小的路径切换图像来源；仅对仍断裂的区域调用局部重绘。对 {reg['cases']} 组大视差实拍，计入回退样例后，APAP 将多平面一致匹配点的平均重投影 RMSE 降低 {rmsegain:.1f}%；路口红砖转角的独立标志点残差由 {landmark['h_residual_px']:.1f} 降至 {landmark['apap_residual_px']:.1f} px。在中期 {ag['cases']} 对输入上，避障切缝相较旧版清晰融合将重影梯度残差降低约 {ghostgain:.0f}%；在光照形变组，其 LPIPS 较泊松降低 {g2gain:.1f}%。")
    p(f"对硬断缝，SDXL-25 的平均 LPIPS 为 {sdx:.4f}，低于泊松、羽化和避障切缝；热推理峰值分配显存为 {xlmem:.0f} MiB，低于 8 GiB。轻量扩散分块扩展至 4K 时，该口径峰值保持 {mem:.0f} MiB。云端 GPT-2.6 的 LPIPS 为 {g1:.4f}，较泊松降低 {cloudgain:.1f}%，已返回结果的保护区改动均为 {locks} 像素。PyQt 架构的 Qt for Python 桌面版 1.0（实际绑定为 PySide6）通过 {nt} 项原有自动化测试。原生 8 GB 显卡验收与实测分配量分列报告。")
    note('关键词：图像拼接；局部单应性；图割切缝；潜在扩散；像素保护')
    h1('Abstract')
    p(f"We separate misregistration from residual texture breaks. A guarded local warp is applied before a graph cut assigns source ownership; masked synthesis is reserved for visible discontinuities. Across {reg['cases']} real pairs, APAP reduced the mean reprojection RMSE by {rmsegain:.1f}%, including a fallback. An independent intersection landmark improved from {landmark['h_residual_px']:.1f} to {landmark['apap_residual_px']:.1f} px. On {ag['cases']} pairs the ghost-gradient proxy fell by approximately {ghostgain:.0f}% against the previous fusion pipeline. On lighting/deformation cases, seam selection reduced LPIPS by {g2gain:.1f}% relative to Poisson blending.")
    p(f"On hard seams, local SDXL-25 reached LPIPS {sdx:.4f}, ahead of all three classical comparators, at {xlmem:.0f} MiB peak allocated GPU memory. Tiled lightweight diffusion held the peak at {mem:.0f} MiB through 4K. Cloud refinement reached {g1:.4f} ({cloudgain:.1f}% below Poisson) without changing protected pixels in returned images. The desktop release passed {nt} baseline tests. GPU allocations were measured on a {bench['run']['device']}, not on a physical 8 GB card.")
    note('Keywords: image stitching; local homography; seam finding; latent diffusion; protected pixels')
    page()
    h1('第 1 章  绪论')
    h2('1.1  问题提出')
    p('从相邻视点拍摄站台时，近处台沿和远处楼房并不随相机等量移动。同一单应矩阵可以把楼房对齐，却可能把台沿拼成两层。羽化降低了颜色突变，但也把两条实边平均成半透明重影；泊松融合[3]能使亮度梯度接续，却没有决定哪条边应当保留的机制。因此，接缝的颜色变柔和，不等于物体的轮廓接通。')
    h2('1.2  研究内容与申请书四个模块的对应')
    tab('表 1-1  立项任务、技术增量与核验位置',['申请书模块','本研究的贡献','核验位置'],[
        ['LoFTR 空间配准','用独立匹配分歧预警，用受约束的局部网格校正多深度对齐','表 4-2；图 4-1、4-2'],
        ['形态学掩码与交互','让可编辑带跟随最优切缝；自动膨胀后仍可用画笔增删','表 4-3；桌面画布'],
        ['SD 与 ControlNet 语义重绘','在冻结掩膜内比较本地与云端解法；掩膜外精确复写','表 4-4、4-5'],
        ['算力优化与 PyQt 集成','按局部块而非画布面积分配显存，保留滑块与离线查看','表 4-7；图 5-1']
    ],[.27,.47,.26])
    h1('第 2 章  相关工作与理论基础')
    h2('2.1  匹配与局部投影')
    p('LoFTR[1]在粗分辨率特征图上以自注意力和交叉注意力寻找对应关系，再细化可信匹配的位置。它不要求两幅图先各自检测出相同的角点；但重复窗格仍可能产生整列错配。APAP[2]在不同位置对对应点赋予不同权重，以移动 DLT 求局部投影。前者回答“哪些点可能对应”，后者回答“这些对应能否由同一种投影解释”。')
    h2('2.2  切缝与多尺度融合')
    p('动态规划可在给定方向上搜索最小累计代价路径；图割[4]把重叠区写成像素归属的二元标记问题，容许边界绕开障碍物。本系统的避障主路径采用图割，而非对整图做最短直线裁切。拉普拉斯金字塔[5]把细节和缓慢变化的照明分离，使高频保留单一来源、低频跨接缝平滑成为可能。')
    h2('2.3  条件扩散与少步推理')
    p('潜在扩散[6]在编码后的潜空间去噪；SDXL[7]扩充了高分辨率条件生成能力。ControlNet[8]把边缘或纹理条件送入去噪网络。LCM[9]蒸馏潜空间去噪轨迹以减少采样次数，但压缩采样预算是否损伤细木纹，应在同窗、同掩膜下实测，而非由步数推断。')
    page()
    h1('第 3 章  系统总体架构与核心方法')
    h2('3.1  四层自适应端云融合流水线')
    p('输入是有重叠的原照片，输出是原生尺度全景，而非由模型重新画出的整幅图像。第一层估计配准变换，比较独立匹配结果；第二层在注册画布上求所有权、合成多频段底图；第三层把剩余断缝分派给传统结果、本地扩散或显式启用的云端编辑；第四层回贴后检查边界，复写保护区。局部修缝是可选分支，不是所有场景的默认终点。')
    h2('3.2  APAP 局部网格与防折叠守卫')
    p('先由稳健估计获得主平面，再纳入经过共识检验的次平面匹配。在全局投影之上估计局部位移场：离网格顶点近的有效匹配对该顶点的修正更大；缺少支撑的区域由全局投影约束。渲染器插值顶点位移，而非为每个像素拟合一套自由变换。')
    p('候选网格必须同时通过覆盖度、位移幅度、雅可比方向及局部伸缩检查。若出现折叠风险，先平滑或衰减位移，再核验残差；若不相容深度层不能由一个连续网格同时解释，则使用全局单应性，并在运行记录中写明原因。SIFT 与 LoFTR 的独立投影分歧只用于预警，并非独立真值或误差上界。')
    h2('3.3  最优能量避障切缝与无黑晕多频段融合')
    p('图边代价综合 Lab 色差、梯度及高频细节失配。先扣除重叠区的全局色偏，避免把光照差当成运动物体；再提高错位轮廓周边的代价，阻止切线从两条轮廓之间钻过。求解工作分辨率只影响标签：回到原图后仍从原生像素采样，细节不经缩图回放。')
    p('重建从硬归属底图出发，只在低频层修正色调。金字塔下采样时分别累积重叠区的颜色差和有效样本质量，归一化后才重建。无效黑画布不参加平均，因此画布外的黑色不会渗入边缘；只被单侧照片覆盖的位置逐字节复制原像素。')
    h2('3.4  端云双引擎与保护区回贴')
    square=cloud["cases"][0]["api_wh"][0]
    p(f'沿真实归属边界膨胀构造硬掩膜，与重叠区相交、闭运算并平滑得到软权重。轻量本地路径以 SD1.5、Canny 或 Tile 条件和可选 LCM 处理重叠小块；高精本地路径复用端云共用的 {square} px SDXL 方窗重绘，结合 CPU 卸载与 VAE 切片。两种路径均从原生画布提取接缝裁窗，送入模型的是含两侧邻域上下文的图像和编辑掩膜，而不是掩膜内孤立的像素。输出回贴到原生画布时只允许编辑区发生变化；评价用参考图不参与生成。')
    p('云端 GPT-2.6 接收等比 1:1 裁窗和二值遮罩，不将长窄纹理带硬拉成方形。回贴时以掩膜周边有效颜色估计 Lab 锚点，在多频段合成后复写保护区；必要时本地边界门控按候选相对于底图的高频突变降低混合权重。门控看不到真值，作用是抑制异常接痕，而不是选择 LPIPS 最优的候选。')
    page()
    h1('第 4 章  实验设计与全面实证分析')
    h2('4.1  实验环境、数据与评价口径')
    p(f"配准对照使用 CPU LoFTR（OpenCV {ap['environment']['opencv']}，Kornia {ap['environment']['kornia']}），各分支共享特征估计。扩散基准在 {bench['run']['device']} 上运行，PyTorch {bench['run']['torch']}，CUDA {bench['run']['cuda']}。统一评测包含 {groupn['1']} 组硬断缝、{groupn['2']} 组光照形变和 {groupn['3']} 组无参考实拍，共 {len(full)} 条方法–样例记录；缺失方法不跨组插补。")
    p('有真值组只在冻结的原生评分掩膜内统计。LPIPS-Alex[10]在整幅归一化 RGB 上计算深度特征距离图，再于掩膜中心取均值，越小越接近参考纹理。SSIM 比较局部亮度、对比度与结构，PSNR 由均方像素误差换算，均越大越好；MAE 是通道绝对差均值，单位为灰度级 DN，越小越好。各图先独立评分，再等权求组均值，不能把空白区加入分母。')
    p('无参考照片只看固定窗口的线条连贯性、颜色跳变和保护区像素差；重影代理指标比较合成图的 Sobel 梯度向量与两来源中更接近的向量，对腐蚀后的有效重叠面积归一，不等于错位物体计数。显存取同步热推理的 PyTorch 最大已分配字节数，以 MiB 报告；不含驱动与分配器预留。核验保护区时，对硬掩膜或软权重为零的位置逐像素比较，任一通道不同即记一次。')
    h3('早期配对试验为何单列')
    p('申请书原型在砖墙与木纹上比较了同一批裁片。早期指标为掩膜 MAE 和包围框 SSIM，与后续原生评分掩膜不是同一统计口径。旧清晰底图在这两例几乎已复原纹理，扩散并不占优。这一结果促使结题评测将“底图已足够好”和“确有硬断缝”分开讨论。')
    prows=[]
    for method in dict.fromkeys(r['method'] for r in pilot):
        d={r['case']:r for r in pilot if r['method']==method}
        prows.append([method,fmt(d['brick']['seam_mask_mae'],3),fmt(d['brick']['seam_box_ssim'],4),fmt(d['wood']['seam_mask_mae'],3),fmt(d['wood']['seam_box_ssim'],4)])
    tab('表 4-1  申请书原型配对实验（逐例原值）',['方法','砖 MAE↓','砖 SSIM↑','木 MAE↓','木 SSIM↑'],prows,[.40,.15,.15,.15,.15])
    note('来源：proposal-core 的 reports/paired_metrics.csv。耗时与画质不可在不同时窗、不同计时范围之间直接相除。')
    page()
    h2('4.2  大视差配准：有支撑区域的投影误差')
    rr=[]
    for r in ap['rows']:
        rr.append([SCENES[r['case_id']],str(r['warp_inliers']),fmt(r['global_rmse_px']),fmt(r['apap_rmse_px']),fmt(r['global_mae_dn']),fmt(r['apap_mae_dn']), '回退' if r['warp_mode_applied']=='homography' else '局部'])
    tab('表 4-2  同一组共识匹配的原生重投影 RMSE 及共同重叠区 MAE',['场景','匹配数','全局 px','局部策略 px','全局 DN','局部策略 DN','采用'],rr,[.18,.12,.13,.16,.14,.18,.09])
    p(f"等权均值由 {reg['global_rmse_px']:.2f} 降至 {reg['apap_rmse_px']:.2f} px，{reg['apap_applied']}/{reg['cases']} 组采用局部网格，实际采用的网格共 {reg['folded_cells_total']} 个折叠单元。路口单点降幅与全组均值不是同一量：屋脊红砖转角是未参与拟合的手选标志点，误差由 {landmark['h_residual_px']:.1f} 降至 {landmark['apap_residual_px']:.1f} px；图中右侧檐线仍略弯。")
    fig(A5/'figures/rew-anap-intersection-88514d1e.png','图 4-1  路口红砖楼：比较固定窗口内的屋脊和砖墙腰线（Order 5A）')
    fig(A5/'figures/ges-ges-18-railstation-1-3afa9293.png','图 4-2  火车站台：局部配准前后的边线走向（Order 5A）')
    page()
    h2('4.3  避障切缝：接缝走向对重影的影响')
    p(f"固定中期 {ag['cases']} 对的配准与像素坐标，只改变融合方法。相较旧版清晰融合，整个重叠区的重影梯度残差由 {ag['ghost_clear']:.4f} 降至 {ag['ghost_optimal']:.4f}，相对下降 {ghostgain:.1f}%。将最优切缝与羽化所有权的中线比较，沿线源图 RGB 差异从 {ag['seam_rgb_mae_center']:.2f} 降至 {ag['seam_rgb_mae_optimal']:.2f} DN。前一指标衡量输出结构，后一指标检验算法是否绕开了分歧大处。")
    tab('表 4-3  中期输入的切缝与输出核验（Order 1）',['统计对象','指标','实测值'],[
        ['距离羽化','重影梯度残差',fmt(ag['ghost_feather'],4)],
        ['旧版清晰融合','重影梯度残差',fmt(ag['ghost_clear'],4)],
        ['避障切缝＋多频段','重影梯度残差',fmt(ag['ghost_optimal'],4)],
        ['有独立参考的对照','重叠区 MAE 不劣于旧版',f"{ag['truth_nonregressions']} / {ag['truth_cases']}"],
        ['单侧有效区 / 并集外','改变像素 / 非黑像素',f"{ag['changed_exclusive_pixels']} / {ag['nonblack_exterior_pixels']}"],
        ['切缝＋融合','平均算法耗时（不含配准与读写）',f"{ag['algorithm_mean_seconds']:.3f} s"]],[.30,.45,.25])
    fig(A1/'figures/rew-apap-railtracks-76259972.png','图 4-3  道岔同窗对照：沿轨面追踪重复轮廓，而非仅比较明暗（Order 1）')
    fig(A1/'figures/ges-ges-22-wandaindoor-1-e6cdae8f.png','图 4-4  万达室内同窗对照：比较羽化、旧清晰融合与避障切缝（Order 1）')
    p('梯度残差低表示输出边缘倾向跟随某一来源，并不证明几何投影正确。铁轨可以只留一条而位置仍然偏移；当屋脊两侧本身不共线，换切点也未必能使之接通。这正是将配准与去重影分别验收的原因。')
    page()
    h2('4.4  硬断缝与光照形变的综合对照')
    p(f"硬断缝组固定 {groupn['1']} 个样例、同一参考和同一评分掩膜。对归档结果重新评分，并保留原计时范围。表 4-4 的显存列是各例热运行峰值的均值；摘要所述 SDXL 上界取全部新样例中的最大值。空缺表示未测，不按零计。")
    tab('表 4-4  硬断缝组完整方法比较（Order 5B）',['方法','LPIPS↓','SSIM↑','PSNR↑ dB','MAE↓ DN','耗时 s','峰值 MiB'],[
        [METHODS[m]]+[fmt(metric(upgrade,'1',m,k),n) for k,n in [('lpips',4),('ssim',4),('psnr',2),('mae',2),('elapsed_s',2),('peak_vram_mb',0)]] for m in METHODS],[.23,.125,.125,.14,.14,.11,.13])
    note('羽化、泊松、避障：CPU 算法耗时；本地扩散：T4 热推理；云端：成功请求往返。相同输出被比较，不同计时边界不合并成速度排名。')
    fig(B5/'figures/group1_sdxl_vs_all.png','图 4-5  冻结硬断缝局部裁窗：以砖缝的折线、木纹的走向核对感知分数（Order 5B）')
    p(f"SDXL-25 的 LPIPS 为 {sdx:.4f}，本地方法中最低；它的 SSIM 并不最高。GPT-2.6 进一步降至 {g1:.4f}，相较泊松的 {sw['poisson']['lpips']:.4f} 下降 {cloudgain:.1f}%。折线变连贯可提升感知指标，若生成纹理在相位或色调上偏离真值，像素指标仍可能退步。")
    page()
    h3('分组解读：已有连贯纹理时，先保留像素')
    tab('表 4-5  光照形变组的传统方法与轻量生成对照（Order 3）',['方法','LPIPS↓','SSIM↑','PSNR↑ dB','MAE↓ DN'],[
        [name]+[fmt(metric(full,'2',m,k),n) for k,n in [('lpips',4),('ssim',4),('psnr',2),('mae',2)]]
        for m,name in [('feather','羽化'),('poisson','泊松'),('optimal_seam','避障切缝'),('sd15_canny_ctx_20','SD1.5 Canny DDIM20'),('sd15_tile_lcm8','SD1.5 Tile LCM8')]], [.34,.17,.17,.16,.16])
    p(f"光照形变组中，避障切缝 LPIPS 为 {lp2('optimal_seam'):.4f}，较泊松的 {lp2('poisson'):.4f} 降低 {g2gain:.1f}%。当重叠区仍有完整的纹理可选，绕行比合成新的纤维更忠实。图 4-6 比较硬断缝本地升级；图 4-7 是较早的统一评测，两图的方法覆盖不同，不应把缺项当作失败或零值。")
    note(f"表 4-5 降幅按未舍入的逐例均值计算（{g2gain:.4f}%）；仅用表内四位小数反算约为 {decrease(round(lp2('poisson'),4),round(lp2('optimal_seam'),4)):.1f}%，不作二次舍入。")
    fig(B5/'charts/chart_local_upgrade_lpips.png','图 4-6  硬断缝局部扩散升级的感知距离对照（Order 5B）')
    fig(A3/'charts/chart_lpips_ssim.png','图 4-7  按组报告的 LPIPS 与 SSIM（Order 3；非 SDXL 扩展表）')
    page()
    h2('4.5  采样、条件与分块显存扩展性')
    abr=[r for r in ab if r['group']=='1+2']
    tab('表 4-6  有真值两组的配对消融；差值为候选减基线（Order 3）',['对比','配对数','ΔLPIPS','ΔSSIM','Δ耗时 s'],[
        [r['contrast'],r['paired_cases']]+[f"{float(r[k]):+.4f}" for k in ['lpips_delta_candidate_minus_baseline','ssim_delta_candidate_minus_baseline','elapsed_s_delta_candidate_minus_baseline']] for r in abr],[.36,.13,.17,.17,.17])
    p('DDIM20 改为 LCM8 后时间明显下降，进一步缩为 LCM4 则 LPIPS 继续上升。Tile 以底图局部外观约束替代 Canny 边线，在配对均值上改善感知距离，但不能从此推断每幅图均获益。图 4-8 的改善方向与表中差值相反：向右表示更好。')
    fig(A3/'charts/chart_ablation.png','图 4-8  条件、采样预算和边界门控的配对效应（Order 3）')
    cfg=next(r for r in upgrade if r['method']=='sd15_cfg_fixed')
    p(f"更新 SD1.5 配置后（CFG {cfg['guidance_scale']}，名义 {cfg['nominal_steps']} 步），硬断缝 LPIPS 从 {sw['old_sd15']['lpips']:.4f} 变为 {sw['sd15_cfg_fixed']['lpips']:.4f}。原始样例与评分掩膜固定；改变的是输入预处理、条件分支、采样设置及模型配置，因此不能把差值单独归因于 CFG。边界门控在本批次未触发，启用与关闭画质相同；这是防护机制的负结果，不是画质收益。")
    fig(A3/'charts/chart_speed_quality.png','图 4-9  不同计算路径的时间与感知质量（Order 3；计时范围见表 4-4）')
    page()
    h3('分块渲染：空间预算固定，时间随块数增长')
    q=scale[-1];tile=scale[0]
    p(f"用冻结砖墙周期拓展画布，固定块边长 {tile['patch_size']} px、块间重叠 {tile['overlap']} px，以相同调度参数逐块推理。名义步数 {tile['nominal_steps']}，实际每块 {tile['steps_per_tile']} 步。实验检验的是画布扩展性，不把周期纹理当作真实大场景的画质证据。")
    tab('表 4-7  分块渲染的显存、时间与保护区（Order 3）',['原生画布 px','处理块数','耗时 s','峰值 MiB','保护区改动 px'],[
        [f"{r['width']} × {r['height']}",r['tiles'],fmt(r['elapsed_s']),fmt(r['peak_vram_mb'],2),r['protected_changed_pixels']] for r in scale],[.23,.16,.19,.20,.22])
    fig(A3/'charts/chart_vram_scaling.png','图 4-10  固定工作块的峰值分配显存与画布尺寸（Order 3）')
    p(f"最大画布为 {q['width']} × {q['height']} px，处理 {q['tiles']} 块，用时 {float(q['elapsed_s']):.2f} s，峰值 {mem:.2f} MiB（约 {mem/1024:.2f} GiB）。恒定的是 GPU 的活动块尺寸，而非总工作量；块数越多，推理耗时及主机侧输出缓存需求仍会增长。")
    p(f"SDXL 的另一组热推理在 CPU Offload、VAE 切片与平铺开启时，SDXL-25 全样例最大已分配量为 {xlmem:.0f} MiB。它和 SD1.5 分块是不同实验，不能把两者拼成“4K 整图 SDXL 已在 8 GB 实机验证”。实机验收需同时保存运行设备、整卡占用（若可采样）和最终全景。")
    page()
    h2('4.6  真实街拍、回退与适用边界')
    p(f"云端实验登记 {cloud['api_attempts_total']} 次预留尝试，其中 {cloud['api_returned']} 次取得返回。已有输出保护区改动最大值为 {locks} 像素；铁轨道岔请求未返回，不计为成功或失败画质。以下只比较可见的线条与颜色，不为无参考街景报告 LPIPS 或 PSNR。")
    fig(A2/'figures/ges-ges-18-railstation-1-3afa9293.png','图 4-11  站台金属台沿：上下两条边线在局部编辑后与两端衔接（Order 2）')
    fig(A2/'figures/ges-apap-01-garden-b6f9916a.png','图 4-12  花园路沿：黄线连续，但路沿暗面仍有亮度台阶（Order 2）')
    cup=next(r for r in ap['details'] if 'cup' in r['case_id'])['apap_metadata']
    p(f"单杯近景的前景与背景深度不相容，未经守卫的候选网格含 {cup['proposed_folded_cells']} 个折叠单元。即使候选 RMSE 降到 {cup['candidate_rmse_px']:.2f} px，也不应以撕裂物体为代价；最终退回全局投影，实际 RMSE 为 {cup['apap_rmse_px']:.2f} px。与此对应，光滑的生成结果也可能不真实：细木纹的过密条带有所减弱，但中部仍偏软、局部呈条纹，不能认定原纤维得到了重建。")
    p('在路口红砖楼，单用云端编辑仍未接顺屋脊，配准修正才改变了两侧端点的位置。对于本就错开的轮廓，应先复核几何；对于已消失的细节，应保留原图比较并允许放弃候选。保护区差分为零，证明的是编辑范围可控，不证明掩膜内部新增的细节属实。')
    h3('真人偏好与原生显卡补测')
    p(f"匿名页面设 {nq} 题，评审只看匿名图像，独立选择左、右、打平或都不好；主持人保留映射并在收齐完整答卷后揭盲。两类非胜选项均留在分母，不把平局算成胜场。" + (f"真人盲评与原生 8GB 实机验证：{pending}。" if not blind else "本次仅回填真人偏好；原生 8GB 实机仍待最终补测回填。"))
    if blind:
        page()
        h3('匿名盲评揭盲结果')
        p(f"按本次收到的 {blind['ballots']} 份完整答卷统计。{blind['scoring']} 候选因题组而异，合计不是某个单一模型的胜率。")
        tab('表 4-8  真人匿名盲评有效题次与胜负',['分组','题次','候选胜','对照胜','平局','都不好','候选胜率'],[
            [k,r['n'],r['candidate_wins'],r['baseline_wins'],r['ties'],r['neither'],f"{r['candidate_win_rate']:.1%}"] for k,r in [*blind['groups'].items(),('合计',blind['overall'])]],[.25,.11,.12,.12,.10,.13,.17])
        tab('表 4-9  实际对照方法揭盲（不重复计入合计）',['候选','对照','题次','候选胜率','平局率'],[
            [r['candidate'],r['baseline'],r['n'],f"{r['candidate_win_rate']:.1%}",f"{r['tie_rate']:.1%}"] for r in blind['comparisons']],[.29,.29,.10,.16,.16])
    page()
    h1('第 5 章  桌面软件系统实现与验收')
    h2('5.1  配准、编辑、对照与导出')
    p('曦源桌面版 1.0 采用 Qt for Python（PySide6）实现申请书的 PyQt 工作台设计。导入两张相邻图像后，用户先选择匹配器与全局或 APAP 模式，运行配准并阅读错配警告，再在画布上放大、平移或涂改接缝带。界面将几何变形与融合方式分开设置，便于一次只改变一个因素。')
    fig(GUI,'图 5-1  工作台 1.0 真实窗口离屏抓取：已载入路口照片并启用同窗左右滑块')
    p('默认交付链路为避障切缝与多频段融合；羽化、泊松、经典清晰融合可作对照。尚有断缝时，再选择本地扩散或可选云端服务，本地高精分支不需要云端凭据。拖动滑块应固定观察一个标志物，例如檐线是否连成一条，而不是比较两张整体缩略图。最后导出原尺寸 PNG，并保留掩膜、变换与运行元数据以便复核。')
    h2('5.2  验收范围与交互展板')
    p(f"桌面版原有 {nt} 项自动化测试通过，覆盖配准回退、掩膜裁切、保护区合成、配置路由与界面操作等。离屏截图来自运行窗口，不是界面草图；自动化测试不替代真人打分。审核人可打开在线展板，拖动真实归档像素的滑块复核。")
    item('link','在线交互展板',PAGES)
    note('离线入口：deliverables/final-showcase/interactive_showcase.html；请保留同目录 assets。')
    page()
    h1('第 6 章  总结与展望')
    p('本项目建立了一条可逐层归因的拼接流程。多深度观测支撑充分时，局部网格解决全局投影无法解释的错位；只要场景仍有完整像素可选，最优切缝优先保留原始纹理；当两侧都不能提供连续结构时，才将任务交给受保护的局部重绘。这样既保留了真实图像可核验的部分，也给生成模型限定了明确的工作范围。')
    p('后续验证优先解决两类外部效度问题。其一，在冻结方法、保持随机左右顺序的条件下增加独立评审，按题组与候选方法分别报告偏好，并保留双方均差的选择。其二，在原生目标显卡记录冷启动、热推理、整卡占用和宿主内存，定位装载峰值与推理峰值是否出现在同一阶段。对单杯深度冲突和细木纹相位不确定性，下一步应研究分层几何或跳过生成的判据，而不是进一步扩大重绘区域。')
    h2('结果复核索引')
    note('以下均为仓库相对路径；各文件是表中原始值、分组标识与图题所述图像的依据。相对降幅由未舍入均值计算，表格舍入仅用于阅读。')
    for path in [A5/'summary.json',A1/'summary.json',A2/'summary.json',A3/'summary.json',A3/'master_metrics.csv',A3/'ablation_summary.csv',A3/'vram_scaling.csv',B5/'summary.json',B5/'master_sdxl_comparison.csv',PILOT,TESTS]:
        item('source',path.relative_to(ROOT).as_posix())
    if blind: item('source','outputs/order6-delivery/blind_eval_summary.json（揭盲后）')
    page()
    h1('参考文献')
    for i,ref in enumerate(REFS,1): item('ref',f'[{i}] {ref}')
    return items

COVER = A1/'cases/rew-apap-railtracks-76259972/08_optimal_multiband.png'
COVER_CAP = '封面图  铁路道岔实拍拼接全景；黑色区域不在两图有效覆盖范围内（Order 1）'

def rfont(run, size, east='宋体', latin='Cambria', bold=False, color='202A31'):
    run.font.name=latin
    run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),east)
    run.font.size=Pt(size)
    run.font.bold=bold
    run.font.color.rgb=RGBColor.from_string(color)
    return run

def el(tag, **attrs):
    element=OxmlElement('w:'+tag)
    for attr,v in attrs.items():element.set(qn('w:'+attr),str(v))
    return element

def styled(doc,text,size=11,east='宋体',latin='Cambria',bold=False,color='202A31',style='Normal',before=0,after=4,line=1.20):
    p=doc.add_paragraph(style=style)
    f=p.paragraph_format
    f.space_before=Pt(before); f.space_after=Pt(after); f.line_spacing=line
    rfont(p.add_run(text),size,east,latin,bold,color)
    return p

def image_p(doc,path,cap,width_cm=16.8):
    # Embed the original full-resolution PNG. No raster re-encoding occurs here.
    with Image.open(path) as im:w,h=im.size
    width_cm=min(width_cm,13.1*w/h)
    p=doc.add_paragraph()
    p.alignment=A.CENTER
    p.paragraph_format.space_before=Pt(5); p.paragraph_format.space_after=Pt(1)
    p.paragraph_format.line_spacing=1
    p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(path),width=Cm(width_cm))
    p=styled(doc,cap,9,'黑体','Calibri',color='28465B',after=8,line=1.1)
    p.alignment=A.CENTER
    p.paragraph_format.keep_together=True

def table(doc,title,headers,data,widths):
    p=styled(doc,title,10,'黑体','Calibri',True,'172F43',before=4,after=4)
    p.paragraph_format.keep_with_next=True
    t=doc.add_table(rows=0,cols=len(headers))
    t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for col,w in zip(t.columns,widths):col.width=Cm(w*16.8)
    pr=t._tbl.tblPr; borders=el('tblBorders')
    for k in ['top','left','bottom','right','insideH','insideV']:
        borders.append(el(k,val='single' if k in ['top','bottom'] else 'nil',sz=11,color='3B5767'))
    pr.append(borders)
    margins=el('tblCellMar')
    for k,v in [('top',29),('bottom',29),('left',60),('right',60)]:margins.append(el(k,w=v,type='dxa'))
    pr.append(margins)
    for j, rr in enumerate([headers,*data]):
        row=t.add_row()
        rpr=row._tr.get_or_add_trPr();rpr.append(el('cantSplit'))
        if j==0:rpr.append(el('tblHeader',val='true'))
        for col,(value,w) in enumerate(zip(rr,widths)):
            c=row.cells[col];c.width=Cm(w*16.8);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cp=c._tc.get_or_add_tcPr()
            if j==0:
                cp.append(el('shd',fill='EDF3F6'))
                border=el('tcBorders');border.append(el('bottom',val='single',sz=5,color='577C8C'));cp.append(border)
            p=c.paragraphs[0]; p.alignment=A.LEFT if col==0 or len(str(value))>14 else A.CENTER
            p.paragraph_format.space_after=Pt(1);p.paragraph_format.space_before=Pt(1);p.paragraph_format.line_spacing=1.03
            rfont(p.add_run(str(value)),9.1,'黑体' if not j else '宋体','Calibri',not j)

def link(p,label,url):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    node=OxmlElement('w:hyperlink')
    node.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    run=el('r');prop=el('rPr');prop.append(el('color',val='175D75'));prop.append(el('u',val='single'));run.append(prop)
    txt=el('t');txt.text=label;run.append(txt);node.append(run);p._p.append(node)

def store_figure(path, out, number):
    """Copy the accepted PNG bytes; relative URLs survive moving the report."""
    relative=Path('figures')/f'{number:02d}-{path.name}'
    (out/relative.parent).mkdir(parents=True,exist_ok=True)
    shutil.copyfile(path,out/relative)
    return relative.as_posix()

def emit(items,out):
    doc=Document(); sec=doc.sections[0]
    sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=Cm(2.05);sec.bottom_margin=Cm(1.9);sec.left_margin=Cm(2.1);sec.right_margin=Cm(2.1)
    sec.header_distance=Cm(.9);sec.footer_distance=Cm(.9);sec.different_first_page_header_footer=True
    head=sec.header.paragraphs[0];rfont(head.add_run('复旦大学曦源项目     /     图像拼接研究'),9,'黑体','Calibri',False,'50606A')
    foot=sec.footer.paragraphs[0];foot.alignment=A.RIGHT
    rfont(foot.add_run('曦源研究报告     /     '),9,'黑体','Calibri',False,'50606A')
    field=el('fldSimple',instr='PAGE');foot._p.append(field)
    doc.core_properties.title=TITLE;doc.core_properties.subject=SUBTITLE;doc.core_properties.author='曦源项目组'
    doc.core_properties.comments=''
    normal=doc.styles['Normal']; normal.font.name='Cambria';normal.font.size=Pt(11)
    normal._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体')
    # Remove the default Word Title border, including its style-level theme rule.
    title_pr=doc.styles['Title']._element.get_or_add_pPr()
    for border in title_pr.findall(qn('w:pBdr')):title_pr.remove(border)
    md=[];next_page=False
    img_idx=0
    for it in items:
        kind,*vals=it
        if kind=='break':next_page=True;continue
        start=len(doc.paragraphs)
        if kind=='cover':
            md += [f'# {TITLE}',f'## {SUBTITLE}','负责人：[负责人姓名/学号]　｜　指导教师：[指导教师姓名]　｜　版本：v1.0','',
                   f'![{COVER_CAP}]({store_figure(COVER,out,img_idx)})',COVER_CAP]
            styled(doc,'复旦大学本科生学术研究资助计划',15,'黑体','Calibri',color='33596D',before=38,after=7)
            styled(doc,'FUDAN  /  UNDERGRADUATE RESEARCH',11,'黑体','Calibri',True,'33596D',after=32)
            styled(doc,TITLE,27,'黑体','Cambria',True,'000000',style='Title',after=12,line=1.05)
            styled(doc,SUBTITLE,17,'宋体','Cambria',after=16)
            image_p(doc,COVER,COVER_CAP)
            styled(doc,'研究领域    计算机视觉 · 计算摄影',11,'黑体',before=18)
            styled(doc,'项目负责人    [负责人姓名/学号]     指导教师    [指导教师姓名]',11)
            styled(doc,'版本    v1.0',11)
        elif kind in ('h1','h2','h3'):
            level=int(kind[-1]);t=vals[0]
            md.append('#'*(level+1)+' '+t)
            styled(doc,t,{1:20,2:15,3:13}[level],'黑体','Calibri',True,'000000',
                   style=f'Heading {level}',before=0 if next_page else (9 if level==1 else 6),
                   after=6,line=1.1)
        elif kind=='fig':
            path,cap=vals;img_idx+=1;md += [f'![{cap}]({store_figure(path,out,img_idx)})',cap]
            compact=path.name in {'chart_ablation.png','chart_speed_quality.png','chart_local_upgrade_lpips.png','chart_lpips_ssim.png'}
            image_p(doc,path,cap,14.15 if compact else 16.8)
        elif kind=='tab':
            cap,head,rr,widths=vals
            md.append(cap);md.append('\n'.join(['| '+' | '.join(map(str,r))+' |' for r in [head,['---']*len(head),*rr]]))
            table(doc,cap,head,rr,widths)
        elif kind=='link':
            name,url=vals;md.append(f'[{name}]({url})')
            p=doc.add_paragraph();link(p,name+'  '+url,url)
        else:
            t=vals[0];md.append(t if kind!='source' else '- `'+t+'`')
            if kind=='p':
                p=styled(doc,t,10.8);p.paragraph_format.first_line_indent=Pt(21.6) if re.match('[\u3400-\u9fff]',t) else Pt(0)
            elif kind=='note':styled(doc,t,9.2,'宋体','Calibri',color='445864',before=2,after=5)
            elif kind=='source':styled(doc,t,9.1,'黑体','Consolas',color='304857',after=2)
            elif kind=='ref':
                p=styled(doc,t,10.8,after=8)
                p.paragraph_format.left_indent=Cm(.72);p.paragraph_format.first_line_indent=Cm(-.72);p.paragraph_format.keep_together=True
            else:raise ValueError(kind)
        if next_page:
            doc.paragraphs[start].paragraph_format.page_break_before=True
            next_page=False
    out.mkdir(parents=True,exist_ok=True)
    (out/MD).write_text('\n\n'.join(md)+'\n',encoding='utf8')
    doc.save(out/WORD)
    return doc

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=DEST)
    parser.add_argument('--blind-summary',type=Path,default=None)
    args=parser.parse_args()
    path=args.blind_summary or A6/'blind_eval_summary.json'
    blind=js(path) if args.blind_summary or path.exists() else None
    document=emit(build_content(blind),args.output_dir)
    print(f'{len(document.inline_shapes)} inline images; {len(document.tables)} tables.')
if __name__=='__main__':
    main()
