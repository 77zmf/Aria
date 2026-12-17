"""Pure forward checks on synthetic notes. No corpus, gradients or optimizer."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from check import Fixture
from compare import objective, readers
from model import SEED, SPAN, EOS, batch, flat, mx, np
from compose import compose, musicxml, candidates
from evaluation import measure, report
from edit import draft_cost


def arrays(x):
    return np.asarray(x)


def main():
    old, new = readers(SEED)
    old.eval()
    new.eval()
    for k, value in flat(old).items():
        np.testing.assert_array_equal(arrays(value), arrays(flat(new)[k]))
    db = Fixture()
    b = batch(db, range(4), SEED)
    assert all(np.isfinite(objective(net, b.x, b.upper, b.labels).item()) for net in (old, new))
    causal, edited = new.both(b.x, b.upper, b.labels)
    for actual, expected in zip(causal, new(b.x, b.upper)):
        valid = arrays(b.labels[:, :, 0]) >= 0
        np.testing.assert_allclose(arrays(actual)[valid], arrays(expected)[valid], atol=2e-6)
    # Future edits in either voice cannot change a causal prefix.
    cut = 32
    for voice in (0, 1):
        x = arrays(b.x).copy()
        x[3, cut+SPAN+1:cut+2*SPAN+1, voice] = 53
        changed, review = new.both(mx.array(x), b.upper, b.labels)
        for a, z in zip(changed, causal):
            np.testing.assert_allclose(arrays(a)[:, :cut+1], arrays(z)[:, :cut+1], atol=2e-6)
        assert np.max(np.abs(arrays(edited[0])[3, cut] - arrays(review[0])[3, cut])) > 1e-6

    # Replace both staves of the held-out block, including its last note.
    x = arrays(b.x).copy()
    x[:, cut+1:cut+SPAN+1] = 49
    _, hidden = new.both(mx.array(x), b.upper, b.labels)
    for a, z in zip(hidden, edited):
        np.testing.assert_allclose(arrays(a)[:, cut], arrays(z)[:, cut], atol=2e-6)

    # No pitch leakage through a continuing note in a later block.
    draft = db.piece(2).copy()
    draft[3*SPAN:4*SPAN] = 89
    def blocks(score):
        return new.blocks(mx.array(score[None]), mx.ones((1, len(score)), dtype=mx.bool_))
    encoded = blocks(draft)
    draft[3*SPAN:4*SPAN] = 176
    np.testing.assert_allclose(arrays(encoded[0]), arrays(blocks(draft)[0]), atol=1e-7)
    # Replacing a hidden multi-bar motif must not change any alternative's cost.
    motif = [[60, 4], [62, 4], [64, 4], [60, 4]]
    options = candidates(motif * 2)
    cost = draft_cost(new, draft, options, 1, blocks(draft))
    draft[32:64] = 11
    hidden_cost = draft_cost(new, draft, options, 1, blocks(draft))
    np.testing.assert_allclose(cost, hidden_cost, atol=1e-6)
    values = measure(old, new, db, batch_size=3)
    r = report(values, 0)
    assert r['metrics']['ce']['n'] == 4
    assert r['metrics']['lower_ce']['n'] == 3
    np.testing.assert_allclose(values[0, :, 7], values[0, :, 8])
    json.dumps(r, allow_nan=False)
    spec = json.loads(Path(__file__).with_name('example-structure.json').read_text())
    spec.pop('reference')
    for net in (old, new):
        score, record = compose(net, style_score=db.piece(0), **spec)
        assert record['version'] == ('0.1.4' if net is old else '0.1.5')
        assert record['path'][0] == 0
        assert len(ET.fromstring(musicxml(score)).findall('.//measure')) == 8
        options = np.asarray(record['candidates'])
        np.testing.assert_array_equal(score[:, 0], options[record['path']].flatten())
        if net is new:
            _, original = compose(net, style_score=db.piece(0), passes=0, **spec)
            assert original['path'] == record['draft_path']
            assert all(e['slot'] > 0 and e['gain'] > record['margin'] for e in record['edits'])
        json.dumps(record, allow_nan=False)
    print('Synthetic forward checks passed: paired initialization, causal prefix, both voices,')
    print('hidden span, held pitches, macro metrics, draft revision, anchor and MusicXML.')


if __name__ == '__main__':
    main()
