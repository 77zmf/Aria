"""Motif graph diffusion, reference-conditioned path sampling and causal accompaniment."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from model import (Corpus, SEED, VERSION, BOS, SPAN, WINDOW, init_reader, l2, mx, np)
from material import unpack


def normalize(a):
    return a / a.sum(axis=-1, keepdims=True)


def softmax(x):
    return normalize(np.exp(x-x.max(axis=-1, keepdims=True)))


def motif_events(events):
    """[MIDI key or 0 for rest, duration in sixteenth notes]."""
    if not events or any(type(p) is not int or type(d) is not int or
                         not (p == 0 or 21 <= p <= 108) or not 1 <= d <= 64
                         for p, d in events):
        raise ValueError('invalid motif events')
    if sum(d for _, d in events) not in (16, 32, 48, 64) or not any(p for p, _ in events):
        raise ValueError('provide 1 to 4 nonempty measures in 4/4')
    return np.array([0 if not p else p-20+88*(k > 0)
                     for p, d in events for k in range(d)], np.int32)


def candidates(events):
    """Always retain the identity. Do not fold keys through piano boundaries."""
    variants = [list(events)]
    on = [i for i,(p,_) in enumerate(events) if p]
    for delta in (-1, 1):
        i = on[len(on)//2]
        p, d = events[i]
        if 21 <= p+delta <= 108:
            v = list(events)
            v[i] = (p+delta, d)
            variants.append(v)
    if len(events) > 1:
        i = max(range(len(events)), key=lambda j: events[j][1])
        if events[i][1] > 1:
            v = list(events)
            for j, change in [(i,-1),((i+1)%len(v),1)]:
                v[j] = (v[j][0],v[j][1]+change)
            variants.append(v)
    out = {}
    for v in variants:
        for shift in [0, -1, 1, -2, 2, -3, 3]:
            if any(p and not 21 <= p+shift <= 108 for p, _ in v):
                continue
            x = motif_events([(p+shift if p else 0, d) for p,d in v])
            out.setdefault(x.tobytes(),x)
    return np.stack(list(out.values()))


def diffuse(model, options, slots, links=()):
    """A lazy random walk on the product of a score graph and a motif graph."""
    if not 2 <= slots <= 64:
        raise ValueError('slots must be 2..64')
    notes = mx.array(np.stack([options,np.zeros_like(options)],axis=-1))
    z = np.asarray(l2(model.features(notes).mean(1))).astype('f8')
    similarity = softmax((z @ z.T) / 0.08)
    graph = np.eye(slots) + np.eye(slots,k=1) + np.eye(slots,k=-1)
    for a,b in links:
        if not (0 <= a < slots and 0 <= b < slots):
            raise ValueError('invalid link')
        graph[a,b] = graph[b,a] = 1
    graph = normalize(graph)
    p = np.full((slots, len(options)), 1.0 / len(options))
    p[0] = np.eye(len(options))[0]
    for _ in range(2*slots):
        update = graph @ p @ similarity
        p[1:] = normalize((p[1:]+update[1:])*0.5)
    return p


def hist(x, size):
    return normalize(np.bincount(x, minlength=size).astype('f8')+0.5)


def traits(x):
    ids = np.flatnonzero((x > 0) & (x <= 88))
    keys = x[ids]+20
    return keys, np.diff(ids).clip(max=16)


def reference(score):
    """Only empirical note statistics from the caller-supplied score, no labels."""
    pitches, lengths = traits(score[:,0])
    if len(pitches) < 2:
        raise ValueError('reference needs at least two upper attacks')
    hi, lo, _ = unpack(score).T
    both = (hi > 0) & (lo > 0)
    low = score[:,1]
    action = np.where(low == 0, 0, np.where(low > 88, 1, 2))
    return (hist(pitches % 12, 12), hist(np.diff(pitches)+87, 175),
            hist(lengths,17), hist((hi[both]-lo[both])%12,12),
            hist(action,3) if both.any() else np.full(3,1/3))


def collapse(prior, options, style, strength, rng):
    """Forward filtering / backward sampling. All slots influence the sampled path."""
    if not 0 <= strength <= 4:
        raise ValueError('style must be in [0,4]')
    pc, motion, rhythm = (np.log(a) for a in style[:3])
    starts, ends, score = [], [], []
    for x in options:
        pitches, lengths = traits(x)
        starts.append(pitches[0])
        ends.append(pitches[-1])
        logp = pc[pitches%12].mean()
        if len(lengths):
            logp += (motion[np.diff(pitches)+87] + rhythm[lengths]).mean()
        score.append(logp)
    bridge = strength*motion[np.subtract.outer(starts,ends).T + 87]
    transitions = np.exp(bridge-bridge.max())
    emission = prior*softmax(strength*np.asarray(score))
    forward = [normalize(emission[0])]
    for row in emission[1:]:
        forward.append(normalize((forward[-1] @ transitions)*row))
    path = [rng.choice(len(options),p=forward[-1])]
    for f in reversed(forward[:-1]):
        path.append(rng.choice(len(options),p=normalize(f*transitions[:,path[-1]])))
    path = [int(i) for i in reversed(path)]
    assert path[0] == 0
    return path


def accompany(model, upper, style, strength, rng, downbeat=True):
    """Condition only the bass head on the chosen soprano and the realized past.

    downbeat=True makes every measure's first cell a new bass attack (no rest, no hold
    carried over from the previous measure). Without it the bass head, whose rest action competes
    with attacks spread over many keys, tends to rest once and then rest for good.
    While the soprano rests the bass keeps holding whatever it was playing."""
    score = np.zeros((len(upper),2), np.int32)
    score[:,0] = upper
    choices = np.arange(90)
    for t, token in enumerate(upper):
        if token == 0:
            before = int(score[t-1,1]) if t else 0
            score[t,1] = (before-1)%88+89 if before else 0
            continue
        start = max(0,(t//SPAN - WINDOW//SPAN+1)*SPAN)
        j = t-start
        width = ((j//SPAN)+1)*SPAN
        prev = np.zeros((1,width,2), np.int32)
        prev[0,0] = score[start-1] if start else BOS
        prev[0,1:j+1] = score[start:t]
        top = np.zeros((1,width),np.int32)
        top[0,j] = token
        _, lower = model(mx.array(prev), mx.array(top))
        logits = np.asarray(lower[0,j]).astype('f8')
        before = int(score[t-1,1]) if t else 0
        pitch = int((token-1)%88+21)
        keys = choices+19
        keys[0] = 0
        keys[1] = (before-1)%88+21 if before else 0
        # Split the empirical mass of an attack across possible pitches.
        prior = np.log(style[4][np.minimum(choices,2)])
        sounding = keys > 0
        prior[sounding] += np.log(12*style[3][(pitch-keys[sounding])%12])
        prior[2:] -= np.log(max(1, pitch-21))
        logits += strength*prior
        logits[keys >= pitch] = -np.inf
        if not before:
            logits[1] = -np.inf
        if downbeat and t % 16 == 0:
            logits[:2] = -np.inf
        if not np.isfinite(logits).any():
            # Soprano at the bottom of the piano: nothing fits below it.
            continue
        a = int(rng.choice(90,p=softmax(logits)))
        score[t,1] = (before-1)%88+89 if a == 1 else max(0,a-1)
    return score


def musicxml(score):
    """Two staves, straight sixteenths, merge holds and tie over barlines."""
    if len(score)%16:
        raise ValueError('incomplete final measure')
    def tag(parent, name, value=None, **attrs):
        el = ET.SubElement(parent,name,attrs)
        if value is not None:
            el.text = str(value)
        return el
    root = ET.Element('score-partwise',version='4.0')
    part_list = tag(root,'part-list')
    tag(tag(part_list,'score-part',id='P1'),'part-name','Piano')
    part = tag(root,'part',id='P1')
    spelling = 'C C# D D# E F F# G G# A A# B'.split()
    for m in range(0,len(score),16):
        bar = tag(part,'measure',number=str(m//16+1))
        if not m:
            attr = tag(bar,'attributes')
            tag(attr,'divisions',4)
            meter = tag(attr,'time')
            tag(meter,'beats',4)
            tag(meter,'beat-type',4)
            tag(attr,'staves',2)
            for num,sign,line in [('1','G',2),('2','F',4)]:
                clef = tag(attr,'clef',number=num)
                tag(clef,'sign',sign)
                tag(clef,'line',line)
        for v in (0,1):
            if v:
                tag(tag(bar,'backup'),'duration',16)
            i = m
            while i < m+16:
                token = int(score[i,v])
                j = i+1
                while j < m+16 and (score[j,v]>88 if token else score[j,v]==0):
                    j += 1
                note = tag(bar,'note')
                ties = []
                if not token:
                    tag(note,'rest')
                else:
                    pitch = (token-1)%88+21
                    name = spelling[pitch%12]
                    pt = tag(note,'pitch')
                    tag(pt,'step',name[0])
                    if len(name)>1:
                        tag(pt,'alter',1)
                    tag(pt,'octave',pitch//12-1)
                    if token>88:
                        ties.append('stop')
                    if j < len(score) and score[j,v]>88:
                        ties.append('start')
                tag(note,'duration',j-i)
                for kind in ties:
                    tag(note,'tie',type=kind)
                tag(note,'voice',v+1)
                tag(note,'staff',v+1)
                if ties:
                    marks=tag(note,'notations')
                    for kind in ties:
                        tag(marks,'tied',type=kind)
                i=j
    ET.indent(root)
    return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def compose(model, motif, style_score, slots=8, strength=1.0, seed=SEED, links=(),
            downbeat=True):
    options = candidates(motif)
    prior = diffuse(model, options, slots, links)
    style = reference(style_score)
    rng = np.random.default_rng(seed)
    path = collapse(prior,options,style,strength,rng)
    result = accompany(model,options[path].flatten(),style,strength,rng,downbeat)
    return result, dict(version=VERSION, seed=seed, strength=strength, links=links,
                        downbeat=downbeat, candidates=options.tolist(),
                        prior=prior.tolist(), path=path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('spec', type=Path, help='motif, reference index, slots, links, strength, seed')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    net = init_reader(None)
    weights, metadata = mx.load(str(args.checkpoint),return_metadata=True)
    state = json.loads(metadata['state'])
    if state['config']['version'] != VERSION:
        raise ValueError('unexpected checkpoint')
    net.load_weights([(k[8:],v) for k,v in weights.items() if k.startswith('student.')])
    net.eval()
    db = Corpus('train')
    index = spec.pop('reference')
    if not 0 <= index < len(db.dual):
        parser.error('invalid training reference')
    result, record = compose(net,style_score=db.piece(index),**spec)
    record.update(reference=index, steps=state['steps'])
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'score.musicxml').write_bytes(musicxml(result))
    (args.out/'plan.json').write_text(json.dumps(record,indent=2))
