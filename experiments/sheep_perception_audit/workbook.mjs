import fs from 'node:fs/promises';
import path from 'node:path';
import {Workbook, SpreadsheetFile} from '@oai/artifact-tool';
const rows=JSON.parse(await fs.readFile('private/review.json','utf8'))
const wb=Workbook.create({defaultFont:"Helvetica Neue"})
const s=wb.worksheets.add('人工复核')
const titles=['编号','机位','原始视频名称','开始时间（秒）','结束时间（秒）','异常类型','人工标注行为','模型预测行为','模型置信度','目标跟踪ID','视频文件路径','截图文件路径','人工复核结果','实际行为','备注']
const choices=['模型识别错误','人工标注遗漏','人工标注错误','ROI设置错误','目标检测失败','目标跟踪失败','行为定义不一致','视频画面无法判断','模型与标注均正确','其他']
const records=rows.map(x=>[x.code,x.cam,x.v+'.mp4',x.start,x.end,x.reason,x.gt,x.pred,x.c,x.track||null,path.resolve('private',x.file),path.resolve('private',x.pic)])
if(rows.length!==75)throw Error('Review selection count')
s.getRange('A1:O1').values=[titles]
s.getRange('A2:L76').values=records
const tbl=s.tables.add("A1:O76",true,"ReviewLog")
tbl.style='TableStyleLight1';tbl.showFilterButton=true
s.showGridLines=true
const rng=s.getRange("A1:O76")
rng.format.font={name:"Helvetica Neue",size:10,color:"#173649"}
rng.format.verticalAlignment="center";rng.format.rowHeight=37
for(const [j,w] of [90,74,228,138,138,175,178,182,117,132,290,290,191,160,240].entries())s.getRangeByIndexes(0,j,76,1).format.columnWidthPx=w
s.getRange('G2:H76').format.wrapText=true
s.getRange('K2:L76').format.wrapText=true
s.getRange('K2:L76').format.font={name:"Helvetica Neue",size:9,color:"#465D6B"}
s.getRange('I2:I76').setNumberFormat('0.0000')
s.getRange('M2:O76').format.fill='#F1FAF7'
s.getRange("M2:M76").dataValidation={rule:{type:"list",values:choices}}
s.getRange('A1:O1').format.fill='#DEEAF1'
s.getRange('M1:O1').format.fill='#C7E7DF'
s.getRange("A1:O1").format.font.bold=true
s.getRange('A1:O1').format.rowHeight=27
s.freezePanes.freezeRows(1)
wb.recalculate()
console.log((await wb.inspect({kind:'region',sheetId:s.name,range:'A1:E3',maxChars:350})).ndjson)
const target='outputs/Sheep15/manual_review.xlsx'
await fs.mkdir(path.dirname(target),{recursive:true})
if(await fs.stat(target).catch(()=>false))throw Error('Review file exists. Use a fresh output directory.')
const file=await SpreadsheetFile.exportXlsx(wb)
await file.save(target)
const preview=await wb.render({sheetName:s.name,range:'A1:O6',scale:0.75,format:'png'})
await fs.writeFile('private/excel.png',new Uint8Array(await preview.arrayBuffer()))
