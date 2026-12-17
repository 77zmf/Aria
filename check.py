"""Read-only smoke checks on synthetic tokens. No optimizer, datasets or output files."""
import json
import xml.etree.ElementTree as ET
from model import (SEED, W, batch, views, transpose, targets, components, gram, gram_loss,
                   init_reader, mx, np, VERSION as READER_VERSION, ROOT)
from compose import (VERSION, motif_events, candidates, diffuse, reference, collapse, compose, musicxml)


class Fixture:
    dual = [True, False, True, True]
    def piece(self, i):
        t = np.arange([32, 96, 160, 320][i])
        hi = 40 + (t//4+i)%8 + (t%4!=0)*88
        lo = 28 + (t//8+i)%6 + (t%8!=0)*88 if self.dual[i] else t*0
        return np.stack([hi,lo],-1).astype('i4')


def check():
    assert (ROOT/'VERSION').read_text().strip() == VERSION
    assert READER_VERSION == '0.1.3'
    m = init_reader(None)
    m.eval()
    db = Fixture()
    b = batch(db, range(4), SEED)
    for i in range(4):
        x,u,y,v,crop,valid,mask = views(db.piece(i), db.dual[i], np.random.default_rng(i))
        assert not np.any(mask & ~valid) and mask.any() and len(crop) == 32
        assert not np.any(crop == 177)
        assert (u[:31] == x[1:32,0]).all()
        if not db.dual[i]:
            assert (y[:,1] == -1).all()
        assert np.array_equal(x, transpose(transpose(x,2),-2))
    target = targets(m, m, b)
    for target_q in target[:2]:
        np.testing.assert_allclose(np.asarray(target_q).sum(1), 1, atol=1e-5)
    terms = np.asarray(components(m,b,target))
    assert np.isfinite(terms).all() and (terms[:3] > 0).all() and abs(terms[3]) < 1e-7
    h = m.features(b.x)
    changed = mx.where(b.valid[...,None],h,mx.ones_like(h))
    assert gram_loss(changed,gram(h),b.valid).item() < 1e-7
    assert gram_loss(h,mx.zeros_like(gram(h)),b.valid).item() > 0
    top,low = m(b.x,b.upper)
    for x,y in zip((top,low),m.net(b.x,b.upper)):
        np.testing.assert_allclose(np.asarray(x),np.asarray(y),atol=1e-5)
    cut = 40
    x = mx.concatenate([b.x[:,:cut],mx.zeros_like(b.x[:,cut:])],1)
    u = mx.concatenate([b.upper[:,:cut-1],mx.zeros_like(b.upper[:,cut-1:])],1)
    a,d = m(x,u)
    np.testing.assert_allclose(np.asarray(a[:,:cut]),np.asarray(top[:,:cut]),atol=1e-5)
    np.testing.assert_allclose(np.asarray(d[:,:cut-1]),np.asarray(low[:,:cut-1]),atol=1e-5)
    motif = [[60,4],[62,4],[64,4],[60,4]]
    options = candidates(motif)
    p = diffuse(m,options,4,[(0,3)])
    np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
    assert p[0,0] == 1 and p[1:].min() > 0
    path = collapse(p, options, reference(db.piece(0)),1,np.random.default_rng(SEED))
    assert len(path) == 4 and path[0] == 0
    score,plan = compose(m,motif,db.piece(0),slots=2)
    assert np.array_equal(score[:16,0],motif_events(motif)) and plan['path'][0]==0
    tree = ET.fromstring(musicxml(score))
    assert len(tree.findall('.//measure'))==2
    for bar in tree.findall('.//measure'):
        for v in ('1','2'):
            assert sum(int(e.findtext('duration')) for e in bar.findall('note')
                       if e.findtext('voice') == v) == 16
    spec = json.loads((ROOT/'example-structure.json').read_text())
    spec.pop('reference')
    spec['continuity'] = 0.
    score, plan = compose(m, style_score=db.piece(0), **spec)
    assert len(score) == 128 and len(plan['diagnostics']) == 7
    tv = plan['contrasts'][0]['tv_by_future_slot']
    np.testing.assert_allclose(tv[:5], 0., atol=1e-12)
    assert tv[5] > 0 and plan['reader_version'] == READER_VERSION
    json.dumps(plan, allow_nan=False)
    _, classic = compose(m, motif, db.piece(0), slots=4, links=[(0, 3)], planner='classic')
    assert classic['path'] == path
    print('Aria',VERSION,'forward and masking, causality, diffusion, delayed response, classic mode, fixed motif, MusicXML OK')


if __name__ == '__main__':
    check()
