"""只从已经划分好的训练和验证谱取出两条外线。不载入统计特征和旧权重。"""
from pathlib import Path
import sqlite3, hashlib, csv, os, time, json
import numpy as np
HERE=Path(__file__).resolve().parent
from paths import RUN, BANK
SRC=BANK/'数据'
def to_notes(grid):
    p=grid[:,:2].astype('i2')
    start=(grid[:,2:3]>>np.array([0,1]))&1
    if not np.all((p==0)|((p>=21)&(p<=108))):raise ValueError('pitch')
    if np.any((p==0)&(start!=0)):raise ValueError('attack in silence')
    # 0休止。1..88起音。89..176延续。每个延续都带实际音高，方便从曲中开读。
    return np.where(p==0,0,p-20+88*(1-start)).astype('u1')
def unpack(x):
    a=x.astype('i4')
    p=np.where(a==0,0,(a-1)%88+21)
    return np.column_stack([p,((a[:,0]>0)&(a[:,0]<=88))+2*((a[:,1]>0)&(a[:,1]<=88))])
def build():
    RUN.mkdir(exist_ok=True)
    start=time.process_time();wall=time.monotonic()
    stats=json.loads((SRC/'筛选结果.json').read_text())
    db=sqlite3.connect(f"file:{SRC/'曲谱.sqlite'}?mode=ro",uri=True)
    db.execute("PRAGMA cache_size=-4096")
    report={}
    for part in ('valid','train'):
        path=SRC/(part+'.csv')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==stats[part]['sha256']
        tmp=RUN/(part+'.tmp')
        idx=[0];paired=[];fingerprint=hashlib.sha256()
        with tmp.open('wb') as out,path.open(encoding='utf8') as meta:
            for i,r in enumerate(csv.DictReader(meta)):
                row=db.execute('select grid,fp from scores where id=?',(r['id'],)).fetchone()
                assert row[1]==r['fp']
                g=np.frombuffer(row[0],dtype='u1').reshape(-1,5)
                a=to_notes(g)
                assert np.array_equal(unpack(a),g[:,:3])
                idx.append(idx[-1]+len(a));paired.append(bool((a[:,1]>0).any()))
                out.write(a.tobytes());fingerprint.update(a.tobytes())
                if i%128==0:
                    if (RUN/'暂停').exists():return
                    time.sleep(max(0,(time.process_time()-start)/.15-(time.monotonic()-wall)))
        assert len(paired)==stats[part]['scores'] and idx[-1]==stats[part]['cells']
        np.savez(RUN/(part+'.index.npz'),offsets=np.array(idx),paired=np.array(paired))
        tmp.replace(RUN/(part+'.notes'))
        report[part]=dict(pieces=len(paired),cells=idx[-1],sha256=fingerprint.hexdigest(),source=stats[part]['sha256'])
        print(part,report[part],flush=True)
    (RUN/'数据.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':build()
