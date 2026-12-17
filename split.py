"""100000份不同的谱面输入。保留两条外线优先，模型只读谱面。"""
from archive import *
from collections import Counter
from dataclasses import dataclass,astuple
@dataclass(slots=True)
class Row:
    id:str
    work:str
    arr:str
    preferred:int
    license:str
    piano:int
    named:int
    n:int
    hi:int
    lo:int
    both:int
    fp:str
    @property
    def dual(self):return self.lo>=8 and self.both*10>=self.n
    def order(self):return (-int(self.dual),-self.named,-self.preferred,hashlib.sha256(self.id.encode()).digest())
def split():
    db=sqlite3.connect(DB)
    counts=json.loads((DATA/'来源统计.json').read_text())
    assert sum(db.execute('select (select count(*) from scores),(select count(*) from skipped)').fetchone())==counts['candidates']
    stats={'source':counts,'skip':dict(db.execute('select reason,count(*) from skipped group by reason'))}
    rows=[Row(*r) for r in db.execute('select id,work,arr,preferred,license,piano,named,n,hi,lo,both,fp from scores where piano=1')]
    stats['projectedProgram0']=len(rows)
    # 避免同一指纹的不同作品组被放到训练和留出中。多组共用指纹时，仅在训练侧取一份。
    rows.sort(key=Row.order)
    first={};works=Counter(x.work for x in rows)
    shared=set()
    for x in rows:
        if x.fp in first and first[x.fp].work!=x.work:shared.add(x.fp)
        first.setdefault(x.fp,x)
    pool=list(first.values())
    stats['uniqueProgram0']=len(pool);stats['namedUnique']=sum(x.named for x in pool)
    stats['dualUnique']=sum(x.dual for x in pool)
    selected=set()
    parts={}
    for splitname,n in [('valid',128),('test',512)]:
        part=[]
        for dual in [True,False]:
            block=[]
            for x in pool:
                if x.dual!=dual or x.work in selected or works[x.work]>100 or x.fp in shared:continue
                selected.add(x.work);block.append(x)
                if len(block)==n//2:break
            assert len(block)==n//2
            part+=block
        parts[splitname]=part
    train=[]; seen=set();later=[]
    for x in pool:
        if x.work in selected:continue
        sig=(x.work,x.arr,x.dual)
        if sig in seen:later.append(x)
        else:train.append(x);seen.add(sig)
    # 按双线、编配、音色标记排序。单线材料为上方旋律预训练，单列统计。
    options=train+later
    options.sort(key=lambda x:not x.dual)
    train=options[:100000]
    assert len(train)==100000,len(train)
    rng=np.random.default_rng(121701);rng.shuffle(train)
    parts['train']=train
    allrows=sum(list(parts.values()),[])
    assert len({x.fp for x in allrows})==len(allrows)
    assert len({x.work for x in allrows})==sum(len({x.work for x in a}) for a in parts.values())
    for tag,a in parts.items():
        file=DATA/(tag+'.csv')
        with file.open('w',encoding='utf-8',newline='') as out:
            w=csv.writer(out);w.writerow([*Row.__annotations__,'dual'])
            w.writerows([*astuple(x),int(x.dual)] for x in a)
        stats[tag]=dict(scores=len(a),groups=len(set(x.work for x in a)),arrangements=len(set(x.arr for x in a)),
            named=sum(x.named for x in a),dual=sum(x.dual for x in a),onlyUpper=sum(x.lo==0 for x in a),
            cells=sum(x.n for x in a),longest=max(x.n for x in a),maxGroup=max(Counter(x.work for x in a).values()),
            sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    print(stats,flush=True)
    (DATA/'筛选结果.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':split()
