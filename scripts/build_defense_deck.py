r"""Build the local, editable 16:9 defense PPTX and its two companion handouts.

Run: .venv\Scripts\python.exe scripts/build_defense_deck.py
Optional: --blind-summary <summarize_blind_eval.py JSON> --output-dir DIRECTORY.
Numbers are computed from archived case rows; no model inference or network I/O.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from _defense_copy import QA, SECONDS, SPEECH
from _defense_ooxml import write_deck

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
F = {
    'o1': OUT/'order1-seam-cut-20261127', 'o2': OUT/'order2-gpt26-seam-20261127',
    'o3': OUT/'order3-full-eval-20261128', 'a': OUT/'order5a-apap-20261128',
    'b': OUT/'order5b-sdxl-eval-20261128', 'gui': OUT/'order6-delivery',
    'p': OUT/'proposal-core-20261126/kaggle-run-20261127/reports',
}
DEFAULT_OUTPUT = ROOT/'docs/结题交付大礼包/02-结题答辩材料'
PPT = "复旦曦源结题答辩-v1.0.pptx"
SHOW = ROOT/'deliverables/final-showcase/assets'
KEY = ROOT/'deliverables/final-blind-eval/answer_key.json'
WEB = "https://patimaheira283-hash.github.io/xiyuan-stitch/"
GIT = "https://github.com/patimaheira283-hash/xiyuan-stitch"
INK, SUB, TEAL, WHITE, NIGHT, AQUA = '173543','425E68','087568','FFFFFF','10343E','8AE4CB'
def j(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def csvrows(p):
    with p.open(encoding="utf-8-sig",newline='') as f:return list(csv.DictReader(f))
def drop(a,b):return (1-b/a)*100
def rel(p):return p.relative_to(ROOT).as_posix()
def load(blind):
    one,two,three,ap,xl=[j(F[k]/'summary.json') for k in ('o1','o2','o3','a','b')]
    sw=csvrows(F['b']/'master_sdxl_comparison.csv')
    all3=csvrows(F['o3']/'master_metrics.csv')
    for base,file,hash0 in [(F['b'],'master_sdxl_comparison.csv',xl['csv_sha256']),
                             *[(F['o3'],f,three['artifact_sha256'][f]) for f in ['master_metrics.csv','vram_scaling.csv','ablation_summary.csv','charts/chart_vram_scaling.png','charts/chart_ablation.png']]]:
        if hashlib.sha256((base/file).read_bytes()).hexdigest()!=hash0:raise ValueError(f'Frozen evidence hash mismatch: {file}')
    if len(sw)!=xl['rows'] or len(all3)!=three['method_case_rows']:raise ValueError("Case ledger length mismatch")
    hard={k:mean(float(r['lpips']) for r in sw if r['group']=='1' and r['method']==k) for k in xl['group1_means']}
    light={k:mean(float(r['lpips']) for r in all3 if r['group']=='2' and r['method']==k) for k in ['optimal_seam','poisson']}
    if any(abs(xl['group1_means'][k]['lpips']-v)>1e-7 for k,v in hard.items()):raise ValueError("Hard-seam aggregation mismatch")
    agg=one['aggregate']; geom=ap['means']; roof=next(x for x in ap['details'] if 'intersection' in x['case_id'])['visual_landmarks'][0]
    cup=next(x for x in ap['rows'] if 'cup' in x['case_id'])
    ab={r['contrast']:r for r in csvrows(F['o3']/'ablation_summary.csv') if r['group']=='1+2'}
    a=ab['DDIM20 → LCM8'];b=ab['LCM8 → LCM4'];t=ab['Canny → Tile']
    scales=csvrows(F['o3']/'vram_scaling.csv'); stress=max(scales,key=lambda r:int(r['width']))
    vm=float(stress['peak_vram_mb']); assert all(float(r['peak_vram_mb'])==vm for r in scales)
    protected=[r['metrics']['protected_changed_pixels'] for r in two['cases'] if 'protected_changed_pixels' in r.get('metrics',{})]
    q=len(j(KEY)['questions']); votes=j(blind) if blind else None
    early=next(r for r in csvrows(F['p']/'paired_metrics.csv') if r['case']=='brick' and r['method']=='SD1.5+Canny+LCM (8 steps)')
    cfg=next(r for r in sw if r['method']=='sd15_cfg_fixed')
    m=dict(tests=j(F['gui']/'baseline_tests.json')['passed'],roof0=f"{roof['h_residual_px']:.1f}",roof1=f"{roof['apap_residual_px']:.1f}",
           geo=f"{drop(geom['global_rmse_px'],geom['apap_rmse_px']):.1f}%",ngeo=geom['cases'], apap=geom['apap_applied'],
           m0=f"{geom['global_rmse_px']:.2f}",m1=f"{geom['apap_rmse_px']:.2f}",folds=geom['folded_cells_total'],cup=f"{cup['apap_rmse_px']:.2f}",
           nseam=agg['cases'],ghost=f"{drop(agg['ghost_clear'],agg['ghost_optimal']):.0f}%",g0=f"{agg['ghost_clear']:.3f}",g1=f"{agg['ghost_optimal']:.3f}",
           light_gain=f"{drop(light['poisson'],light['optimal_seam']):.1f}%",light_seam=f"{light['optimal_seam']:.4f}",
           gpt=f"{hard['gpt26']:.4f}",xl=f"{hard['sdxl_inpaint_25']:.4f}",fixed=f"{hard['sd15_cfg_fixed']:.4f}",old=f"{hard['old_sd15']:.4f}",
           xlmem=f"{xl['max_peak_mib_by_arm']['sdxl_inpaint_25']:.0f}",cloudgain=f"{drop(hard['poisson'],hard['gpt26']):.1f}%",
           lock=max(protected),cfgold=f"{three['run']['guidance_scale']:g}",cfgnew=f"{float(cfg['guidance_scale']):g}",
           has_ref_count=len({r['case_id'] for r in sw if r['group']=='1'}), nmethods=len(hard),
           ddim=f"{float(a['elapsed_s_baseline']):.2f}",lcm=f"{float(a['elapsed_s_candidate']):.2f}",lcm4=f"{float(b['elapsed_s_candidate']):.2f}",
           tile_gain=f"{-float(t['lpips_delta_candidate_minus_baseline']):.4f}",
           q=q,vm=f"{vm:.0f}",vg=f"{vm/1024:.2f}",w4k=stress['width'],h4k=stress['height'],tiles=stress['tiles'],time4k=f"{float(stress['elapsed_s']):.1f}",
           early_s=early['infer_s'],early_v=early['peak_vram_mb'])
    if votes:
        o=votes['overall']; m['blind_talk']=f"现在表里是 {votes['ballots']} 份完整答卷，共 {o['n']} 个有效题次。候选方法明确胜出 {o['candidate_wins']} 次；平局和都不好也在分母里。不同组的候选方法并不完全相同，应该分组解读。"
        m['blind_qa']=f"本轮回填了 {votes['ballots']} 份完整答卷，合计 {o['n']} 题次。"
    else:
        m['blind_talk']=f"人眼是否更喜欢，是另一项问题。我们准备了 {q} 题匿名比较，允许选左、选右、打平或都不好。现在没有真人结果，所以表里是待测，不是零票。"
        m['blind_qa']='已备妥盲评工具与一键验收脚本，待最终补测回填。'
    return m,votes

def compose(m,votes):
    slides=[]
    def fmt(v):return v.format_map(m)
    def text(x,y,w,h,v,size=26,bold=False,col=INK,align='l',link=None):
        s['elements'].append(('text',(x,y,w,h),(fmt(v),size,bold,col,align,link)))
    def img(x,y,w,h,p,alt):
        p=p if isinstance(p,Path) else SHOW/(p+'.png')
        if not p.is_file():raise FileNotFoundError(p)
        s['elements'].append(('image',(x,y,w,h),(p,alt)))
        s['sources'].append(rel(p))
    def slide(sec,title,source='',dark=False):
        nonlocal s
        i=len(slides)+1
        s={'title':fmt(title),'bg':NIGHT if dark else WHITE,'elements':[],'sources':[source] if source else []};slides.append(s)
        text(55,29,1000,27,'曦源   /   '+sec,17,True,AQUA if dark else TEAL)
        text(1148,29,75,26,f'{i:02d} / 16',16,False,AQUA if dark else SUB,'r')
        if title:text(55,78,1180,76,title,45,True,WHITE if dark else INK)
    def foot(v):text(55,665,1180,31,v,17,False,SUB)
    def cite(k,file='summary.json'):return rel(F[k]/file)
    s=None
    slide('复旦大学 · 本科生学术研究资助计划','',dark=True);s['title']='曦源图像无缝拼接系统'
    text(55,180,580,165,'曦源图像\n无缝拼接系统',68,True,WHITE)
    text(58,394,545,103,'大视差配准、避障切缝\n与局部语义修补',31,False,AQUA)
    text(58,618,540,53,'结题答辩   /   [负责人姓名/学号]',21,False,WHITE)
    img(660,140,564,420,'railplatform-apap','站台实拍：APAP 配准与避障切缝结果')
    text(663,581,550,37,'站台实拍  ·  APAP 与避障切缝结果',18,False,AQUA)
    slide('问题','为什么羽化会把人拼成两个？',cite('o1'))
    img(55,163,555,365,'wanda-feather','万达商场：羽化产生半透明人影');img(670,163,555,365,'wanda-seam','同一区域：避障切缝')
    text(79,547,500,50,'羽化  /  两个位置加权叠合',27,True)
    text(695,547,500,50,'切缝  /  人体只取一侧',27,True,TEAL)
    foot('同一商场、同一局部。平滑亮度不能替代像素来源选择。')
    slide('方法','从配准到贴回：四道判断','xiyuan_mvp/{registration,optimal_seam,multiband,inpainting,seam_attachment}.py')
    for k,(label,why) in enumerate([
        ('几何配准','桌面默认 SIFT 对照 ORB；选用 LoFTR 时对照 SIFT。'),
        ('绕开重影','在重叠区找低代价路径；不同频段分开过渡，保住细边。'),
        ('局部修缝','纹理确实断裂时，才调用本地扩散或云端生成。'),
        ('像素保护','检查补区边界，把不可编辑区域从底图原样拷回。')]):
        y=186+k*104;text(57,y,90,64,f'0{k+1}',39,True,TEAL);text(147,y+3,249,60,label,34,True);text(402,y+10,824,66,why,24)
    foot('不需要重绘的区域，在传统融合阶段就可以得到最终结果。')
    slide('大视差  /  APAP','红砖屋脊：全局变换对不上近处转角',cite('a'))
    img(54,157,567,297,'intersection-globalH','路口全局 H 与避障切缝');img(664,157,567,297,'intersection-apap','同一局部 APAP 与避障切缝')
    text(102,469,500,40,'全局单应  /  屋脊错成两层',24,True);text(710,469,500,40,'APAP 局部网格  /  台阶收拢',24,True,TEAL)
    text(56,547,598,78,'{roof0} → {roof1} px',48,True)
    text(665,547,526,78,'平均 RMSE ↓ {geo}',44,True,TEAL)
    foot('左：独立屋脊手标点的残差。右：{ngeo} 组匹配观测的平均 RMSE（含回退例），不是稠密真值。')
    slide('去重影  /  最优切缝','切缝绕过隔离桩，保留一条轮廓',cite('o1')+'；'+cite('o3'))
    for k,(asset,lb) in enumerate([('posts-feather','羽化'),('posts-clear','旧版清晰融合'),('posts-seam','避障切缝 + 多频段')]):
        x=55+395*k;img(x,170,380,279,asset,lb+'：隔离桩');text(x,470,382,44,lb,25,True,TEAL if k==2 else INK)
    text(55,555,1174,70,'{nseam} 对：梯度残差 {g0} → {g1}，比旧版低 {ghost}',42,True)
    foot('另测光照／形变组：避障切缝的 LPIPS 比泊松低 {light_gain}。两个百分比来自不同实验。')
    slide('生成方法','端云双引擎都只编辑接缝附近',cite('o2')+'；'+cite('b'),True)
    text(56,190,530,77,'本地扩散',46,True,WHITE);text(665,190,555,77,'云端 GPT-2.6',46,True,WHITE)
    text(56,294,550,245,'SD1.5 + ControlNet + LCM\n重叠分块，控制推理显存\n\nSDXL 高精模式\n方窗局部修复，模型按需卸载至 CPU',24,False,WHITE)
    text(665,294,540,245,'等比方窗，保留几何比例\nLab 色彩锚定，减少补丁色偏\n多频段贴回，检查边界突变\n\n只让模型决定掩膜内的像素',24,False,WHITE)
    text(56,618,1170,55,'已交付云端结果：掩膜外改变的像素数为 {lock}。',29,True,AQUA)
    slide('定量对照','硬断缝：SDXL 超过三种传统方法，云端最低',cite('b')+'；'+cite('b','master_sdxl_comparison.csv'))
    img(31,171,908,454,F['b']/'charts/chart_local_upgrade_lpips.png','硬断缝八方法 LPIPS 与分配显存，归档 300 DPI 图')
    text(961,211,284,58,'{xl}',45,True,TEAL);text(963,276,266,75,'本地 SDXL-25\n峰值 {xlmem} MiB',22)
    text(961,394,284,58,'{gpt}',45,True,TEAL);text(963,458,270,80,'云端 GPT-2.6\n比泊松低 {cloudgain}',22)
    foot('{has_ref_count} 个冻结案例、{nmethods} 种方法；只在同一评分掩膜内求 LPIPS-Alex，越低越接近参考图。')
    slide('实拍  /  无参考图','看台沿和黄线是否在接缝处连续',cite('o2'))
    for x,lb in [(55,'避障切缝底图'),(457,'云端局部精修')]:text(x,155,365,42,lb,23,True,TEAL)
    for k,(asset,title,details) in enumerate([('platform','金属台沿','上下两道边线接上，\n原有错台消退。'),('garden','花园黄线','黄线已连续；暗色路沿\n仍有局部明暗台阶。')]):
        y=207+k*210
        img(55,y,371,191,asset+'-seam',title+'底图');img(457,y,371,191,asset+'-refine',title+'云端精修')
        text(877,y+16,350,51,title,33,True);text(877,y+77,360,89,details,23)
    foot('同一原图坐标的局部放大；真实街景没有独立真值，不报告 LPIPS、SSIM 或 PSNR。')
    slide('消融','采样加速与纹理质量之间有取舍',cite('o3','ablation_summary.csv')+'；'+cite('b'))
    img(35,169,825,434,F['o3']/'charts/chart_ablation.png','配对消融：条件、步数、Tile 与门控，归档 300 DPI 图')
    text(895,182,330,48,'DDIM20 → LCM8',26,True,TEAL);text(895,237,330,76,'{ddim} → {lcm} 秒\n提速，LPIPS 变差',23)
    text(895,345,330,48,'Canny → Tile',26,True,TEAL);text(895,398,333,66,'LPIPS 均值降 {tile_gain}',22)
    text(895,473,330,47,'CFG 配置更新',26,True,TEAL);text(895,525,335,78,'{old} → {fixed}\n不是 CFG 单因素实验',22)
    foot('前两项：硬断缝与光照／形变组配对均值。CFG 对照：硬断缝组；模型管线和采样设置也有变化。')
    slide('资源与扩展性','4K 分块：峰值分配显存保持 {vg} GiB',cite('o3','vram_scaling.csv'))
    img(35,175,822,464,F['o3']/'charts/chart_vram_scaling.png','画布尺寸、峰值分配显存和总耗时，归档 300 DPI 图')
    text(891,217,339,66,'{vm} MiB',45,True,TEAL);text(892,298,344,90,'同一 T4，固定分块\n各档画布峰值相同',23)
    text(891,418,338,50,'{tiles} 块 · {time4k} 秒',30,True);text(892,480,345,100,'最大画布 {w4k} × {h4k}\n时间随分块数量增长',22)
    foot('基于周期平铺的砖墙压力画布。分配峰值不含预留池与驱动，不等同于原生 8 GB 卡验收。')
    slide('桌面版本  /  现场演示','在同一张图上拖动滑块比较结果','xiyuan_mvp/gui.py；'+WEB)
    img(48,158,787,485,F['gui']/'gui_overview.png','曦源 1.0 桌面程序真实离屏截图，左右滑块')
    text(865,190,355,62,'曦源桌面版 1.0',32,True);text(865,270,348,198,'导入照片并执行配准\n选择融合与局部修缝引擎\n拖动滑块比较同一位置\n导出结果与运行记录',23)
    text(864,502,355,57,'打开在线滑块展板 ↗',27,True,TEAL,link=WEB)
    text(55,663,1180,33,WEB,18,False,TEAL,link=WEB)
    slide('边界','一只近景杯子，为什么要回退？',cite('a')+'；'+cite('o2'))
    img(51,193,354,278,'cup-feather','杯子羽化轮廓');img(437,193,354,278,'cup-seam','杯子触发回退，保留单侧杯体')
    text(69,497,336,47,'全局配准 + 羽化',24,True);text(453,497,355,47,'回退后 + 避障切缝',24,True,TEAL)
    text(830,192,384,55,'不相容的深度层',31,True);text(830,261,404,151,'前景杯与背景要求不同位移。\n不强行扭曲网格：该例回退，\n几何 RMSE 未改善。',23)
    text(830,437,390,56,'细木纹仍可能偏软',28,True,TEAL);text(830,504,400,101,'去掉色块不是找回真值。\n细纤维不宜承诺逐根复原。',23)
    foot('APAP 在 {ngeo} 组中实际启用 {apap} 组；最终采用网格的折叠单元合计 {folds}。')
    slide('验收边界','人眼偏好与真机验收分开记录',rel(KEY)+'；scripts/summarize_blind_eval.py；scripts/run_8gb_acceptance.py')
    if votes:s['sources'].append('盲评：已校验的 summarize_blind_eval.py 原生汇总')
    gr=['实拍去重影','硬断缝纹理','实拍局部修缝']
    text(55,164,1170,46,('匿名评测  /  '+str(votes['ballots'])+' 份完整答卷') if votes else '匿名评测  /  {q} 题已备妥，尚无真人答卷回填',28,True,TEAL)
    rows=[['场景组','有效题次','候选胜','对照胜','平局','都不好','候选胜率']]
    for g in gr+['合计']:
        v=(votes['overall'] if g=='合计' else votes['groups'][g]) if votes else None
        rows.append([g]+([str(v[k]) for k in ['n','candidate_wins','baseline_wins','ties','neither']]+[f"{v['candidate_win_rate']:.1%}"] if v else ['—']*6))
    s['elements'].append(('table',(55,227,1170,249),(rows,[.22,.14,.12,.12,.11,.14,.15])))
    text(55,492,1171,42,'胜率分母含平局与都不好；候选指每道题中指定的方法，并非所有组都是同一种算法。',21)
    text(55,568,1169,70,'原生 8 GB：已备妥一键验收脚本，待最终补测回填。' if votes else '已备妥盲评工具与一键验收脚本，待最终补测回填。',29,True,TEAL)
    foot('原生卡需记录设备和完整运行日志；不能以 T4 分配峰值代替。')
    slide('工程复现','测试、证据和可交付的软件',cite('gui','baseline_tests.json')+'；'+GIT)
    text(57,194,494,145,'{tests}',108,True,TEAL);text(61,354,490,91,'项工程回归测试\n冻结版基线全部通过',29,True)
    text(598,189,620,59,'复现算法与实验',31,True);text(598,253,624,79,'保留配置、逐例 CSV 与图像；对照报告\n可按案例和指标追溯。',23)
    text(598,365,620,58,'复现操作与展示',31,True);text(598,431,624,80,'桌面程序、在线滑块展板、报告与答辩材料；\n软著源程序鉴别材料与说明书已成稿。',23)
    text(599,554,612,53,'GitHub 仓库 ↗',26,True,TEAL,link=GIT)
    foot('回归测试检验程序契约，不为视觉质量代打分；软著材料为申请初稿。')
    slide('总结','按缺陷选方法，而不是按模型选图片',cite('a')+'；'+cite('o1')+'；'+cite('b'),True)
    for k,(num,lab) in enumerate([('↓ {geo}','实拍平均配准 RMSE\nAPAP 相对全局单应'),('↓ {ghost}','重影梯度残差\n避障切缝相对旧版'),('{xl}','硬断缝掩膜 LPIPS\n本地 SDXL-25')]):
        x=55+k*396;text(x,211,376,103,num,58,True,AQUA);text(x+1,335,372,112,lab,25,False,WHITE)
    text(55,530,1172,114,'下一步：增加深度突变与细木纹样本，让系统更准确地决定何时保留底图。',27,False,WHITE)
    slide('讨论','',dark=True);s['title']='致谢与 Q&A'
    text(55,190,550,150,'谢谢各位老师',62,True,WHITE);text(57,324,500,107,'Q & A',64,True,AQUA)
    text(58,514,570,87,'欢迎从一条真实接缝开始提问。',28,False,WHITE)
    img(685,163,521,365,'stone-refine','真实石墙局部修复结果')
    text(691,548,520,66,'查看互动案例 ↗',26,True,AQUA,link=WEB)
    for ix,s in enumerate(slides):
        s['note']=fmt(SPEECH[ix])+'\n\n证据：'+'；'.join(s['sources'])
    return slides
def build(directory,blind=None):
    m,votes=load(blind); slides=compose(m,votes)
    if (len(slides),len(SPEECH),sum(SECONDS),len(QA))!=(16,16,480,25):raise ValueError("Delivery structure mismatch")
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    script=["# 曦源项目｜8 分钟答辩逐字讲稿", "", "**总时长 08:00（含滑块演示）。** 每一节的正文可直接朗读；方括号里的动作不要念。",
            "",f"上台前预打开[在线滑块展板]({WEB})的路口红砖案例，并让浏览器保留该标签页。断网则直接使用第 4 页并排图，或在桌面版拖动滑块。",""]
    qa=["# 评委与导师高频 Q&A｜25 题", "", "先直接回答问题，再给出对照对象、证据和边界；除真实街拍外，质量比较均明确所属测试组。",""]
    time=0
    stamp=lambda s:f"{s//60:02d}:{s%60:02d}"
    for ix,(s,sec,speech) in enumerate(zip(slides,SECONDS,SPEECH),1):
        script += [f"## 第 {ix:02d} 页｜{s['title']}（{sec} 秒；{stamp(time)}–{stamp(time+sec)}）",""]
        if ix==11:script += ["[点击 PPT 上的“打开在线滑块展板”或切到预开的浏览器；拖动路口案例的分隔线，让屋脊来回切换；停顿后切回 PPT。网络不通就直接指第 4 页前后对照。]",""]
        script += [speech.format_map(m),""]
        time+=sec
    for ix,(q,a) in enumerate(QA,1):
        qa.extend([f"## {ix:02d}｜{q.format_map(m)}","",a.format_map(m),""])
    qa.extend(["### 快速查证","","- 配准与切缝：`"+cite0('a')+"`、`"+cite0('o1')+"`。",
               "- 硬缝与实拍：`"+cite0('b','master_sdxl_comparison.csv')+"`、`"+cite0('o2')+"`。",
               "- 消融与压力测试：`"+cite0('o3','ablation_summary.csv')+"`、`"+cite0('o3','vram_scaling.csv')+"`。",
               f"- 早期试验另有口径：砖墙样例的 SD1.5+Canny+LCM（8 步）用时 {m['early_s']} 秒、峰值 {m['early_v']} MiB，见 `{cite0('p','paired_metrics.csv')}`；不要用它代替 4K 全画布时延。"])
    with TemporaryDirectory(dir=directory) as stage:
        p=Path(stage)
        write_deck(slides,p/PPT)
        with ZipFile(p/PPT) as z:
            if z.testzip() is not None:raise ValueError("PPTX integrity failure")
        (p/'8分钟答辩逐字讲稿.md').write_text('\n'.join(script),encoding="utf-8")
        (p/'评委与导师高频QA25题.md').write_text('\n'.join(qa)+'\n',encoding="utf-8")
        for f in p.iterdir():f.replace(directory/f.name)
    return slides
def cite0(k,f='summary.json'):return rel(F[k]/f)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--blind-summary",type=Path,help="已有 12 题完整答卷的揭盲汇总，不是原始答卷。")
    args=parser.parse_args()
    default=F["gui"]/"blind_eval_summary.json"
    b=args.blind_summary or (default if default.is_file() else None)
    slides=build(args.output_dir,b)
    print(f"PPTX: {len(slides)} slides, {sum(k=='image' for s in slides for k,_,_ in s['elements'])} embedded images; speech: {sum(SECONDS)} s; Q&A: {len(QA)}.")
if __name__=="__main__":main()
