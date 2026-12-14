"""Build a standalone local HTML report from aggregate CSVs."""
import json
import pandas as pd
from screen import OUT

def records(name):
    return json.loads(pd.read_csv(OUT/(name+'.csv')).to_json(orient='records'))

page = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hiring｜999 人的個人預測</title>
<style>
body{font:16px/1.65 system-ui,sans-serif;color:#183340;background:#f5f7f7;margin:0}
main{max-width:940px;margin:auto;padding:4vw}section{padding:20px;background:white;border:1px solid #dae2e1;border-radius:12px;margin:20px 0}
h1,h2{line-height:1.3;margin:.4em 0}small,p{color:#48606b}b{color:#087361}
select,button{padding:8px;border:1px solid #9caeb2;border-radius:5px;background:white;color:inherit;font-size:15px}
.row{display:grid;grid-template-columns:28% 1fr 22%;align-items:center;gap:10px;margin:10px 0;font-variant-numeric:tabular-nums}
.track{position:relative;height:26px;background:linear-gradient(90deg,#f1f4f6 20%,#c4ced4 20%,#c4ced4 20.4%,#f1f4f6 20.4%)}
.bar,.ci{position:absolute;top:4px;height:18px;background:#208673}.ci{height:2px;top:12px;background:#142836}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:6px;text-align:right;border-bottom:1px solid #e2e8eb;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{background:#eef3f4} .scroll{overflow:auto} @media(max-width:600px){.row{font-size:13px}.row small{display:block}section{padding:12px}}
</style>
<main><small>TWIN-2K-500　／　2026.12.14　／　HIDING TARGET JOBS 3 & 4</small>
<h1>模型分得出誰打高分，也分得出職缺嗎？</h1>
<p>999 人 × 3 種線索 × 16 題。Qwen 加本人經驗後，組內相關為 <b>0.146</b>。但 999 人的兩組職缺預測都一模一樣，989 人連 16 題都填同一分。</p>
<section><h2>從整體到題型</h2>
<select id="block" aria-label="比較目標"></select><div id="bars"></div>
<small>橫軸 −0.2 到 0.8，垂線為零。黑線為按人分層重抽的 95% 區間。各題先扣除分派組平均，再跨人算 r 並做 Fisher z 平均。無變異時 r 無定義。監督式模型使用其他人的目標答案，區間固定折外預測。</small></section>
<section><h2>16 題全填同分的比例</h2>
<p>限定保存版本皆可解析的 99 人。高溫下每列代表一次抽樣。</p><div id="flat"></div></section>
<section><h2>19 項研究的舊問卷增益</h2>
<p>從人口背景換成完整 profile 後，跨人 r 改變多少？本表未扣除實驗分組，以共同可估且真人標籤一致的題目彙總。Hiring 在這裡包含其他問項，不能和上方 16 題直接比較。</p>
<label>排序 <select id="sort"><option value="ridge_gain">Ridge 增益</option><option value="GPT_gain">GPT 增益</option><option value="ridge_full">Ridge 完整</option><option value="GPT_full">GPT 完整</option></select></label>
<div class="scroll"><table><thead><tr><th>研究</th><th>題數</th><th>Ridge 背景</th><th>完整</th><th>增益</th><th>GPT 背景</th><th>完整</th><th>增益</th></tr></thead><tbody id="studies"></tbody></table></div>
<small>Ridge 取三次五折的平均。GPT 使用官方 T=0 輸出。跨研究共用受試者，結果供探索。完整方法及限制見 README.md。</small></section></main>
<script>
const [paired,matched,screen]=DATA;
const names={profile:'Qwen 原 profile',other:'Qwen 加別人',own:'Qwen 加本人',own_mean:'加本人後取預測均分',GPT_full:'GPT-4.1 原 profile',source_mean:'真人歷史均分',carry_forward:'逐項沿用',demo:'Ridge 人口背景',full:'Ridge 完整 profile',jobs:'歷史評分線性預測',jobs_full:'歷史加完整 profile'};
const goals={all:'16 題',personal:'應徵與錄取',process:'流程與公司觀感',relative:'扣除每人每職缺均分',difference_personal:'職缺差｜應徵與錄取',difference_process:'職缺差｜流程與公司觀感'};
['應徵','錄取','透明','公平','時效','了解工作','識別人才','社交'].forEach((k,i)=>goals['item'+(i+1)]=k);
const el=id=>document.getElementById(id);
for(const [key,label] of Object.entries(goals))el('block').add(new Option(label,key));
function row(label,bar,value){return '<div class="row"><span>'+label+'</span><div class="track">'+bar+'</div><span>'+value+'</span></div>'}
function line(a,b,c){return '<div class="'+c+'" style="left:'+100*a+'%;width:'+100*(b-a)+'%"></div>'}
function draw(){el('bars').innerHTML=Object.entries(names).map(([key,label])=>{
const {estimate:v,lo,hi}=paired.find(x=>x.measure===key&&x.block===el('block').value);
return v===null?row(label,'','無定義'):row(label,line(.2+Math.min(0,v),.2+Math.max(0,v),'bar')+line(.2+lo,.2+hi,'ci'),v.toFixed(3)+' <small>['+lo.toFixed(2)+', '+hi.toFixed(2)+']</small>')}).join('')}
el('block').onchange=draw;draw();
el('flat').innerHTML=matched.filter(x=>!x.model.includes('cap')).map(x=>row(x.model.replace('qwen35-9b-','').replace('t0-nothink','T=0').replace('ft64-answer-only','AO').replace('t07-s','T=.7 / '),line(0,x.flat16/x.n,'bar'),x.flat16+' / '+x.n)).join('');
document.querySelectorAll('#flat .track').forEach(t=>t.style.background='#f1f4f6');
function sortRows(){let m=el('sort').value;el('studies').innerHTML=screen.sort((a,b)=>b[m]-a[m]).map(r=>'<tr><td>'+r.study+'</td><td>'+r.items+'</td>'+['ridge_demo','ridge_full','ridge_gain','GPT_demo','GPT_full','GPT_gain'].map(k=>'<td style="color:'+(k.endsWith('gain')?(r[k]>0?'#087361':'#a8452c'):'inherit')+'">'+r[k].toFixed(3)+'</td>').join('')+'</tr>').join('')}
el('sort').onchange=sortRows;sortRows();
</script></html>"""
payload = [records(k) for k in ('paired','matched','common_studies')]
(OUT.parent/'report.html').write_text(page.replace('=DATA;', '='+json.dumps(payload)+';'))
