"""PDMX v2.0 原始归档转成 Aria 的两条外线。所有文件就地读取，绝不解包到路径。"""
from pathlib import Path
import hashlib,csv,sqlite3,json,tarfile,sys,time,os,collections
import numpy as np
from paths import BANK as ROOT
SRC=ROOT/'来源'
DATA=ROOT/'数据'
DB=DATA/'曲谱.sqlite'
OLD=ROOT.parent/'08 连续续写'/'结果'
STOP=ROOT/'暂停'
def index():
    byid={}
    count=collections.Counter()
    group=collections.Counter()
    for r in csv.DictReader((SRC/'PDMX.csv').open(encoding='utf-8')):
        count['total']+=1
        if r['license_conflict']!='False' or r['subset:no_license_conflict']!='True' or r['subset:all_valid']!='True' or r['license'] not in ('publicdomain','cc-zero'):continue
        count['eligible']+=1
        if int(float(r['n_notes']))<24:continue
        id,work,arr=[r[k].rsplit('/',1)[-1].removesuffix('.json') for k in ('path','best_path','best_unique_arrangement')]
        assert work and id and arr and id not in byid
        group[work]+=1
        byid[id]=(work,arr,int(r['is_best_unique_arrangement']=='True'),r['license'])
    count.update(candidates=len(byid),groups=len(group),maxGroup=group.most_common(1)[0][1])
    print(dict(count),flush=True)
    (DATA/'来源统计.json').write_text(json.dumps(dict(count),indent=2))
    return byid

def guard():
    if os.environ.get('ARIA_NEW_CORPUS') == '1':
        return set()
    split=json.loads((OLD/'分曲.json').read_text())
    db=np.load(OLD/'数字.npz')
    out=set()
    for k in split['valid']+split['test']:
        for v in range(2):
            a=db[k][v::2,8];a=a[a>=3].astype('u1').tobytes()
            out.update(a[i:i+16] for i in range(1,len(a)-15))
    return out
HELD=None
def convert(item):
    ident,buf=item
    try:return ident,parse(json.loads(buf))
    except (ValueError,IndexError,KeyError,OverflowError,TypeError,ZeroDivisionError) as e:
        return ident,'invalid_'+type(e).__name__
def parse(d):
    if d['absolute_time']:return 'seconds'
    r=int(d['resolution'])
    if r<=0:return 'resolution'
    ts=[t for t in d['tracks'] if not t['is_drum'] and t['notes']]
    if not ts:return 'empty'
    piano=int(all(t['program']==0 for t in ts))
    named=int(piano and any('piano' in str(t.get('name','')).lower() for t in ts))
    notes=[(n['time'],n['duration'],n['pitch']) for t in ts for n in t['notes'] if not n.get('is_grace') and n['duration']>0]
    if len(notes)<24:return 'short'
    a,dur,p=np.asarray(notes,dtype=np.int64).T
    if a.min()<0 or p.min()<21 or p.max()>108:return 'range'
    # 按每个十六分格点仍响着的音取最高、最低。格点前已消失的短音不强行延长。
    s=(a*4+r-1)//r;e=((a+dur)*4+r-1)//r
    n=int(e.max())
    if not (32<=n<=16384) or (e-s).sum()>500000:return 'length'
    cnt=e-s
    if cnt.sum()==0:return 'empty'
    idx=np.repeat(s-cnt.cumsum()+cnt,cnt)+np.arange(cnt.sum())
    tone=np.repeat(p,cnt)
    high=np.zeros(n,dtype='i2');low=np.full(n,128,dtype='i2')
    np.maximum.at(high,idx,tone);np.minimum.at(low,idx,tone)
    low[(low>=high)]=0
    if (high>0).sum()<24:return 'sparse'
    grid=np.zeros((n,5),'u1')
    if (high>0).mean()<.30:return 'sparse'
    k=cnt>0
    track=[]
    global HELD
    if HELD is None:HELD=guard()
    for j,line in enumerate([high,low]):
        ons=np.r_[True,line[1:]!=line[:-1]]
        ons[s[k & (s<n) & (line[s.clip(max=n-1)]==p)]]=True
        ons &= line>0
        grid[:,j]=line
        grid[:,2]|=ons.astype('u1')<<j
        changes=np.diff(np.r_[[72,48][j],line[ons]])
        if np.any(np.abs(changes)>63):return 'jump'
        raw=(changes[1:]+66).astype('u1').tobytes()
        if any(raw[i:i+16] in HELD for i in range(len(raw)-15)):return 'legacyOverlap'
        track.append(len(changes))
    if sum(track)<24:return 'shortProjected'
    # 小节起点和拍号只在对应时间到达后更新，不按下一条小节线反推本小节长度。
    grid[:,3]=16
    for t in sorted(d['time_signatures'],key=lambda x:x['time']):
        z=16*t['numerator']/t['denominator']
        if not 1<=z<=24 or z!=int(z):return 'meter'
        grid[max(0,(4*t['time']+r-1)//r):,3]=int(z)
    bars=np.zeros(n,dtype='i4')
    for t in d['barlines']:
        z=(4*t['time']+r-1)//r
        if 0<=z<n:bars[z]=z
    grid[:,4]=(np.arange(n)-np.maximum.accumulate(bars))%grid[:,3]
    # 不把转调、前后多余休止、不同小节线算成新材料。
    norm=grid[:,:3].copy()
    valid=norm[:,:2]>0
    norm[:,:2][valid]=norm[:,:2][valid]-norm[:,:2][valid].min()+1
    z=np.where(high>0)[0]
    fp=hashlib.blake2b(norm[z[0]:z[-1]+1].tobytes(),digest_size=16).hexdigest()
    return piano,named,n,track[0],track[1],int((low>0).sum()),fp,grid.tobytes()
def run():
    DATA.mkdir(parents=True,exist_ok=True)
    import multiprocessing as mp
    assert (SRC/'data.tar.gz').stat().st_size==2237580506
    assert (SRC/'PDMX.csv').stat().st_size==225399738
    db=sqlite3.connect(DB)
    db.executescript("""CREATE TABLE IF NOT EXISTS scores(id TEXT PRIMARY KEY,work TEXT,arr TEXT,preferred INT,license TEXT,piano INT,named INT,n INT,hi INT,lo INT,both INT,fp TEXT,grid BLOB);
    CREATE TABLE IF NOT EXISTS skipped(id TEXT PRIMARY KEY,reason TEXT);""")
    choices=index()
    for key, in db.execute('select id from scores union all select id from skipped'):choices.pop(key)
    need=len(choices);num=0;ok=0;t0=time.monotonic()
    if not need:return
    with mp.get_context('spawn').Pool(1) as pool, tarfile.open(SRC/'data.tar.gz','r|gz',bufsize=1024*1024) as tf:
        def batches():
            a=[]
            for f in tf:
                if STOP.exists():break
                if not f.isfile() or not f.name.endswith('.json'):continue
                key=f.name.rsplit('/',1)[-1][:-5]
                if key not in choices:continue
                if f.size>64000000:
                    db.execute("insert into skipped values (?,?)",(key,"oversize"));choices.pop(key);continue
                a.append((key,tf.extractfile(f).read()))
                if len(a)==128:yield a;a=[]
            if a:yield a
        for batch in batches():
            for key,res in pool.map(convert,batch,chunksize=4):
                meta=choices.pop(key)
                if type(res)==str:db.execute('insert into skipped values (?,?)',(key,res))
                else:
                    db.execute('insert into scores values (?,?,?,?,?,?,?,?,?,?,?,?,?)',(key,*meta,*res))
                    ok+=1
                num+=1
            db.commit()
            if num%4096==0 or num==128:print(num,need,ok,round(time.monotonic()-t0,1),flush=True)
            if STOP.exists():break
    db.commit()
    print('remaining',len(choices),'ok',ok,flush=True)
    if choices and not STOP.exists():raise ValueError(list(choices)[:3])
    print(db.execute('select piano,count(*),count(distinct fp),count(distinct work),sum(lo>=8) from scores group by piano').fetchall())
    print(db.execute('select reason,count(*) from skipped group by reason').fetchall())
if __name__=='__main__':run()
