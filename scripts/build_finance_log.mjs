import fs from 'node:fs/promises';
import path from 'node:path';
import { homedir } from 'node:os';
import { createRequire } from 'node:module';
import { pathToFileURL, fileURLToPath } from 'node:url';
// Use the managed spreadsheet runtime, without installing packages into the project.
const runtime=process.env.ARTIFACT_NODE_ROOT ??
  path.join(homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node');
const req=createRequire(path.join(runtime,'resolve.cjs'));
const { Workbook, SpreadsheetFile }=await import(pathToFileURL(req.resolve('@oai/artifact-tool')).href);
process.chdir(fileURLToPath(new URL('../',import.meta.url)));
await fs.mkdir('.work/order6-finance',{recursive:true});
await fs.mkdir('docs/结题交付大礼包/03-财务日志',{recursive:true});

const wb = Workbook.create(), a=wb.worksheets.add('预算与决算汇总'), b=wb.worksheets.add('逐笔支出明细日志');
const cats=['算力租赁','学术交流','材料费'], out='docs/结题交付大礼包/03-财务日志/FDUROP财务日志模板.xlsx';
const font='Microsoft YaHei', navy='#173759', muted='#46617A', teal='#116963', blue='#165D9E';
const money='#,##0.00;(#,##0.00);0.00';
const f=(s,r,x)=>s.getRange(r).format=x;
const v=(s,r,x)=>s.getRange(r).values=[[x]];
const formula=(s,r,x)=>s.getRange(r).formulas=[[x]];
function span(s,r,text){s.mergeCells(r);v(s,r.split(':')[0],text)}
for(const [s,last,widths] of [[a,'E',[21,18,19,19,18]],[b,'G',[17,18,37,18,23,16,37]]]){
  s.showGridLines=false; s.tabColor=s===a?navy:'#9E8159';
  f(s,'A1:'+last+(s===a?15:506),{font:{name:font,size:11,color:navy},verticalAlignment:'center',rowHeight:23});
  widths.forEach((w,i)=>s.getCell(0,i).format.columnWidth=w);
  s.getRange('A1').format.rowHeight=9;
  span(s,'A2:'+last+'2',s===a?'曦源项目经费预算与决算':'逐笔支出与票据登记');
  f(s,'A2:'+last+'2',{font:{name:font,bold:true,size:19,color:navy},rowHeight:40,verticalAlignment:'center'});
  span(s,'A3:'+last+'3',s===a?'人民币元　｜　预算依据：曦源项目申请书经费预算。决算取自明细日志，不代表已审定。':'从第 8 行起据实填报：一笔支出一行，填日期、科目、用途、金额及票据索引。示例不属于报销凭证。');
  s.getRange('A3:'+last+'3').format.font={name:font,color:muted,size:10};
  f(s,'A5:'+last+'5',{fill:navy,font:{name:font,bold:true,size:11,color:'#FFFFFF'},rowHeight:29,verticalAlignment:'center'});
}
a.getRange('A5:E5').values=[['预算科目','申请预算（元）','实际支出（元）','结余（元）','执行率']];
b.getRange('A5:G5').values=[['发生日期','预算科目','事项或用途','实付金额（元）','票据或附件编号','经办人','说明']];
b.getRange('A6:G7').values=[
  [null,cats[0],'免费 Kaggle T4 云显卡',0,null,null,'示例：使用免费配额，无现金支付。'],
  [null,cats[2],'开源模型与本地开发',0,null,null,'示例：无新增采购，不计设备折旧。']
];
a.getRange('A6:B8').values=cats.map((c,i)=>[c,[3000,3500,1000][i]]);
for(let i=6;i<=8;i++){
  formula(a,'C'+i,"=SUMIF('逐笔支出明细日志'!$B$6:$B$506,A"+i+",'逐笔支出明细日志'!$D$6:$D$506)");
  formula(a,'D'+i,'=B'+i+'-C'+i);
  formula(a,'E'+i,'=IF(B'+i+'=0,0,C'+i+'/B'+i+')');
}
v(a,'A9','项目合计');
for(const c of ['B','C','D']) formula(a,c+'9','=SUM('+c+'6:'+c+'8)');
formula(a,'E9','=IF(B9=0,0,C9/B9)');
v(a,'A12','未归类支出（元）');
formula(a,'B12',"=SUM('逐笔支出明细日志'!$D$6:$D$506)-C9");
span(a,'C12:E12','若非零，请检查已填金额的明细行是否选对科目。');
span(a,'A14:E14','蓝字可填写；表内金额均为人民币元。结余＝预算－支出。');
span(a,'A15:E15','明细输入范围为第 8–506 行；实际票据另行保管，表内填写索引，不登记个人敏感信息。');
a.getRange('B6:B8').format.font={name:font,color:blue,size:11};
f(a,'A9:E9',{fill:'#E2F0ED',font:{name:font,size:11,bold:true,color:teal},rowHeight:28,verticalAlignment:'center'});
a.getRange('B6:D9').setNumberFormat(money); a.getRange('B12').setNumberFormat(money);
a.getRange('E6:E9').setNumberFormat('0.0%');
a.getRange('B12').conditionalFormats.addCustom('ABS(B12)>0.005',{fill:'#FBE9E9',font:{bold:true,color:'#9A362D'}});
a.getRange('D6:D9').conditionalFormats.addCustom('D6<0',{fill:'#FBE9E9',font:{bold:true,color:'#9A362D'}});
f(b,'A6:G7',{fill:'#F2F5F7',font:{name:font,size:10,color:muted},rowHeight:24,verticalAlignment:'center'});
b.getRange('A8:G506').format.font={name:font,color:blue,size:11};
b.getRange('B8:B506').dataValidation={rule:{type:'list',values:cats}};
b.getRange('D8:D506').dataValidation={rule:{type:'decimal',operator:'greaterThanOrEqual',formula1:0}};
b.getRange('D6:D506').setNumberFormat(money);
b.getRange('A6:A506').setNumberFormat('yyyy-mm-dd'); b.getRange('E8:E506').setNumberFormat('@');
b.freezePanes.freezeRows(5);
// Verify the final editable row, then erase the trial (no simulated expenses published).
v(b,'B506',cats[1]);v(b,'D506',27.75);wb.recalculate();
if(a.getRange('C7').values[0][0]!==27.75 || a.getRange('C9').values[0][0]!==27.75) throw Error('分类汇总验证失败');
for(const c of ['B506','D506']) b.getRange(c).clear({applyTo:'contents'});
wb.recalculate();
if(a.getRange('D9').values[0][0]!==7500 || a.getRange('C9').values[0][0]!==0) throw Error('模板复位失败');
console.log((await wb.inspect({kind:'table',range:'预算与决算汇总!A5:E9',include:'values,formulas',tableMaxRows:5,tableMaxCols:5})).ndjson);
for(const [s,range,n] of [[a,'A1:E15','summary'],[b,'A1:G12','ledger']]){
 const preview=await wb.render({sheetName:s.name,range,scale:1.3,format:'png'});
 await fs.writeFile('.work/order6-finance/'+n+'.png',new Uint8Array(await preview.arrayBuffer()));
}
await (await SpreadsheetFile.exportXlsx(wb)).save(out);
// Renderer diagnostics belong to QA, not to the user-facing package.
try {await fs.rename(out+'.inspect.ndjson','.work/order6-finance/workbook.inspect.ndjson')}
catch (e) {if(e.code!=='ENOENT')throw e}
