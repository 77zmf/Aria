"""Local training dashboard. Reads runs/*/train.jsonl and valid.jsonl; never writes.

    python progress.py            # http://127.0.0.1:8790
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RUNS = Path(__file__).resolve().parent / 'runs'


def lines(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass  # a line still being written
    return out


def snapshot():
    runs = {}
    for d in sorted(p for p in RUNS.glob('*') if p.is_dir()):
        train, valid = lines(d / 'train.jsonl'), lines(d / 'valid.jsonl')
        if train or valid:
            runs[d.name] = dict(train=train, valid=valid,
                                paused=(d / 'PAUSE').exists())
    return runs


PAGE = r"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aria 训练进度</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--mute:#6b6b66;--line:#e4e3dc;--card:#fff;
--c1:#2a6fdb;--c2:#d9480f;--c3:#2b8a3e;--c4:#7048e8}
@media (prefers-color-scheme:dark){:root{--bg:#16161a;--fg:#ececea;--mute:#9a9a95;--line:#2c2c31;--card:#1e1e23}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,"PingFang SC",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 20px 48px}
h1{font-size:20px;margin:0 0 4px}.sub{color:var(--mute);margin-bottom:20px}
.runs{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px;margin-bottom:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.card h2{font-size:15px;margin:0 0 10px;display:flex;gap:8px;align-items:center}
.dot{width:10px;height:10px;border-radius:50%}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin:6px 0 10px}
.bar i{display:block;height:100%;background:var(--c1)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 14px;font-variant-numeric:tabular-nums}
.kv span:nth-child(odd){color:var(--mute)}
.state{font-size:12px;padding:1px 8px;border-radius:9px;border:1px solid var(--line);color:var(--mute);margin-left:auto}
.state.on{color:var(--c3);border-color:var(--c3)}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}
svg{width:100%;height:auto;display:block}
svg text{fill:var(--mute);font-size:11px}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--mute);margin-top:6px}
.legend b{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:5px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}
td,th{padding:4px 6px;border-bottom:1px solid var(--line);text-align:right}th{color:var(--mute);font-weight:500}
td:first-child,th:first-child{text-align:left}
</style>
<main><h1>Aria 训练进度</h1><div class="sub" id="sub">读取中…</div>
<div class="runs" id="runs"></div>
<div class="charts">
<div class="card"><h2>验证集交叉熵（越低越好）</h2><div id="vce"></div><div class="legend" id="lv"></div></div>
<div class="card"><h2>训练 loss</h2><div id="tl"></div><div class="legend" id="lt"></div></div>
<div class="card"><h2>验证集准确率</h2><div id="vacc"></div><div class="legend" id="la"></div></div>
<div class="card"><h2>最近几次验证</h2><div id="tab"></div></div>
</div></main>
<script>
const COLORS=['var(--c1)','var(--c2)','var(--c3)','var(--c4)'];
const NAMES={distill:'蒸馏版',baseline:'基线（只做自回归）'};
const name=k=>NAMES[k]||k;
const fmt=(x,d=3)=>x==null?'—':Number(x).toFixed(d);
function dur(s){if(!isFinite(s)||s<0)return '—';s=Math.round(s);const h=s/3600|0,m=(s%3600)/60|0;return h?`${h} 小时 ${m} 分`:m?`${m} 分 ${s%60} 秒`:`${s} 秒`}
function chart(el,series,{w=520,h=240}={}){
  const pts=series.flatMap(s=>s.data);if(!pts.length){el.innerHTML='<div class="sub">还没有数据</div>';return}
  let x0=Math.min(...pts.map(p=>p[0])),x1=Math.max(...pts.map(p=>p[0])),y0=Math.min(...pts.map(p=>p[1])),y1=Math.max(...pts.map(p=>p[1]));
  if(x1==x0)x1=x0+1;const pad=(y1-y0)*.08||.05;y0-=pad;y1+=pad;
  const L=48,R=10,T=10,B=26,X=x=>L+(x-x0)/(x1-x0)*(w-L-R),Y=y=>T+(1-(y-y0)/(y1-y0))*(h-T-B);
  let g='';for(let i=0;i<=4;i++){const v=y0+(y1-y0)*i/4;g+=`<line x1="${L}" x2="${w-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L-6}" y="${Y(v)+4}" text-anchor="end">${v.toFixed(3)}</text>`}
  for(let i=0;i<=4;i++){const v=x0+(x1-x0)*i/4;g+=`<text x="${X(v)}" y="${h-8}" text-anchor="middle">${Math.round(v)}</text>`}
  const paths=series.map(s=>s.data.length?`<polyline fill="none" stroke="${s.color}" stroke-width="2" ${s.dash?'stroke-dasharray="5 4"':''} points="${s.data.map(p=>X(p[0]).toFixed(1)+','+Y(p[1]).toFixed(1)).join(' ')}"/>`+
    (s.dots?s.data.map(p=>`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="2.5" fill="${s.color}"/>`).join(''):''):'').join('');
  el.innerHTML=`<svg viewBox="0 0 ${w} ${h}">${g}${paths}</svg>`;
}
function legend(el,series){el.innerHTML=series.map(s=>`<span><b style="background:${s.color};${s.dash?'opacity:.6':''}"></b>${s.label}</span>`).join('')}
function smooth(d,k=10){return d.map((p,i)=>{const a=d.slice(Math.max(0,i-k+1),i+1);return [p[0],a.reduce((s,q)=>s+q[1],0)/a.length]})}
async function tick(){
  let data;try{data=await (await fetch('data.json',{cache:'no-store'})).json()}catch(e){document.getElementById('sub').textContent='连不上看板服务，训练本身不受影响。';return}
  const keys=Object.keys(data);const now=Date.now()/1000;
  document.getElementById('sub').textContent=`每 5 秒自动刷新 · 最后更新 ${new Date().toLocaleTimeString()}`;
  document.getElementById('runs').innerHTML=keys.map((k,i)=>{
    const r=data[k],t=r.train,last=t[t.length-1]||{},head=t.find(x=>x.target)||{};
    const target=[...t].reverse().find(x=>x.target)?.target, start=[...t].reverse().find(x=>x.target);
    const step=last.step||0,pct=target?Math.min(100,100*step/target):0;
    const rec=t.filter(x=>x.time&&x.step).slice(-20);let rate=null;
    if(rec.length>1)rate=(rec[rec.length-1].step-rec[0].step)/(rec[rec.length-1].time-rec[0].time);
    const live=last.time&&now-last.time<60&&!r.paused&&step<target;
    const best=r.valid.length?r.valid.reduce((a,b)=>b.ce<a.ce?b:a):null;
    return `<div class="card"><h2><span class="dot" style="background:${COLORS[i%4]}"></span>${name(k)}
      <span class="state ${live?'on':''}">${r.paused?'已暂停':live?'训练中':step>=target?'已完成':'未在运行'}</span></h2>
      <div class="bar"><i style="width:${pct}%;background:${COLORS[i%4]}"></i></div>
      <div class="kv"><span>步数</span><span>${step.toLocaleString()} / ${target?target.toLocaleString():'—'}（${pct.toFixed(1)}%）</span>
      <span>第几轮</span><span>${last.epoch!=null?last.epoch+1:'—'}（每轮 10 万首）</span>
      <span>速度</span><span>${rate?rate.toFixed(1)+' 步/秒':'—'}</span>
      <span>预计还要</span><span>${live&&rate?dur((target-step)/rate):'—'}</span>
      <span>学习率</span><span>${last.lr!=null?last.lr.toExponential(2):'—'}</span>
      <span>最好验证</span><span>${best?`${fmt(best.ce)}（第 ${best.step} 步）`:'—'}</span></div></div>`}).join('')||'<div class="sub">runs/ 下还没有训练记录。</div>';
  const vs=[],ts=[],as=[];
  keys.forEach((k,i)=>{const r=data[k],c=COLORS[i%4];
    vs.push({label:name(k)+' 上声部',color:c,dots:1,data:r.valid.map(v=>[v.step,v.upper_ce])});
    vs.push({label:name(k)+' 下声部',color:c,dash:1,dots:1,data:r.valid.map(v=>[v.step,v.lower_ce])});
    ts.push({label:name(k),color:c,data:smooth(r.train.filter(x=>x.loss!=null).map(x=>[x.step,x.loss]))});
    as.push({label:name(k)+' 上声部',color:c,dots:1,data:r.valid.map(v=>[v.step,v.upper_acc])});
    as.push({label:name(k)+' 下声部',color:c,dash:1,dots:1,data:r.valid.map(v=>[v.step,v.lower_acc])});});
  chart(document.getElementById('vce'),vs);legend(document.getElementById('lv'),vs);
  chart(document.getElementById('tl'),ts);legend(document.getElementById('lt'),ts);
  chart(document.getElementById('vacc'),as);legend(document.getElementById('la'),as);
  const rows=keys.flatMap(k=>data[k].valid.slice(-4).map(v=>({k,...v}))).sort((a,b)=>b.step-a.step).slice(0,8);
  document.getElementById('tab').innerHTML=rows.length?`<table><tr><th>运行</th><th>步数</th><th>上声部熵</th><th>下声部熵</th><th>上准确率</th><th>下准确率</th></tr>${rows.map(r=>`<tr><td>${name(r.k)}</td><td>${r.step}</td><td>${fmt(r.upper_ce)}</td><td>${fmt(r.lower_ce)}</td><td>${fmt(100*r.upper_acc,1)}%</td><td>${fmt(100*r.lower_acc,1)}%</td></tr>`).join('')}</table>`:'<div class="sub">还没有验证结果</div>';
}
tick();setInterval(tick,5000);
</script>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split('?')[0] == '/data.json':
            body, kind = json.dumps(snapshot()).encode(), 'application/json'
        elif self.path.split('?')[0] in ('/', '/index.html'):
            body, kind = PAGE.encode(), 'text/html; charset=utf-8'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8790)
    args = parser.parse_args()
    print(f'Aria progress on http://127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
