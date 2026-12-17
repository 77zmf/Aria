"""Motif graph diffusion, reference-conditioned path sampling and causal accompaniment."""
import argparse
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from model import (Corpus, SEED, VERSION as READER_VERSION, BOS, SPAN, WINDOW, init_reader, l2, mx, np)
from material import unpack
from revision import RevisionReader, VERSION as REVISION_VERSION
from edit import reconsider
from planner import (make_plan, normalize, position_graph, recall_sources,
                     shape_affinity, softmax, spread, style_terms)


VERSION = Path(__file__).with_name('VERSION').read_text().strip()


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


def similarity_graph(model, options):
    notes = mx.array(np.stack([options, np.zeros_like(options)], axis=-1))
    z = np.asarray(l2(model.features(notes).mean(1))).astype('f8')
    return softmax((z @ z.T) / 0.08)


def diffuse(model, options, slots, links=()):
    """The v0.1.3 lazy random walk, retained for paired comparisons."""
    graph = position_graph(slots, links)
    similarity = similarity_graph(model, options)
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
    unary, bridge = style_terms(options, style, strength)
    transitions = np.exp(bridge-bridge.max())
    emission = prior*softmax(unary)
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
            downbeat=True, planner='structure', echoes=None, echo_mix=0.25,
            continuity=0.65, contrasts=(), passes=None, margin=0.15):
    revision = isinstance(model, RevisionReader)
    if passes is None:
        passes = 2 if revision and planner == 'structure' else 0
    if type(passes) is not int or not 0 <= passes <= 8 or not 0 <= margin <= 10:
        raise ValueError('passes must be an integer in 0..8 and margin in 0..10')
    if passes and (not revision or planner != 'structure'):
        raise ValueError('editing requires v0.1.5 weights and the structure planner')
    options = candidates(motif)
    style = reference(style_score)
    rng = np.random.default_rng(seed)
    record = dict(version=REVISION_VERSION if revision else VERSION,
                  reader_version=REVISION_VERSION if revision else READER_VERSION, planner=planner,
                  seed=seed, strength=strength, links=links, downbeat=downbeat,
                  candidates=options.tolist())
    if planner == 'classic':
        if echoes is not None or contrasts or echo_mix != 0.25 or continuity != 0.65:
            raise ValueError('echoes, echo_mix, continuity and contrasts require structure')
        prior = diffuse(model, options, slots, links)
        path = collapse(prior, options, style, strength, rng)
    elif planner == 'structure':
        graph = position_graph(slots, links)
        sources = recall_sources(slots, links, echoes)
        affinity = shape_affinity(options)
        similarity = similarity_graph(model, options)
        prior = spread(graph, normalize(similarity * np.exp(affinity)))
        unary, bridge = style_terms(options, style, strength)
        policy = make_plan(prior, unary, bridge, affinity, sources,
                           echo_mix=echo_mix, continuity=continuity)
        comparisons = []
        for t, a, b in contrasts:
            tv = policy.influence(t, a, b)
            comparisons.append(dict(slot=t, a=a, b=b, tv_by_future_slot=tv.tolist()))
        path, diagnostics = policy.draw(rng)
        record.update(echo_sources=sources, echo_mix=echo_mix, continuity=continuity,
                      diagnostics=diagnostics, contrasts=comparisons)
    else:
        raise ValueError("planner must be 'classic' or 'structure'")
    bass_seed = copy.deepcopy(rng.bit_generator.state)

    def realize(selected):
        rng.bit_generator.state = copy.deepcopy(bass_seed)
        return accompany(model, options[selected].flatten(), style, strength, rng, downbeat)

    result = realize(path)
    if revision:
        record.update(draft_path=list(path), passes=passes, margin=margin, edits=[])
        if passes:
            record['draft_diagnostics'] = record.pop('diagnostics')
            record['draft_contrasts'] = record.pop('contrasts')
            result, path, edits = reconsider(model, result, options, policy, path, realize, passes, margin)
            record['edits'] = edits
    record.update(prior=prior.tolist(), path=path)
    return result, record


def load_student(path):
    """Dispatch by reader schema. Reject a resume checkpoint without a student."""
    weights, metadata = mx.load(str(path), return_metadata=True)
    state = json.loads(metadata['state'])
    version = state['config'].get('version')
    if version == READER_VERSION:
        net = init_reader(None)
    elif version == REVISION_VERSION:
        net = RevisionReader()
    else:
        raise ValueError('use the exported student weights for one arm')
    net.load_weights([(k[8:], v) for k, v in weights.items() if k.startswith('student.')])
    net.eval()
    return net, state['steps']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('spec', type=Path, help='motif, reference index, slots, links, strength, seed')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    net, steps = load_student(args.checkpoint)
    db = Corpus('train')
    index = spec.pop('reference')
    if not 0 <= index < len(db.dual):
        parser.error('invalid training reference')
    result, record = compose(net,style_score=db.piece(index),**spec)
    record.update(reference=index, steps=steps)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'score.musicxml').write_bytes(musicxml(result))
    (args.out/'plan.json').write_text(json.dumps(record,indent=2))
