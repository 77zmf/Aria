"""Make anonymous two-staff MusicXML pairs from one matched checkpoint step."""
import argparse
import json
from pathlib import Path
import secrets
from model import ROOT, Corpus
from compose import compose, load_student, musicxml
from compare import ARMS


def render(models, reference, out, spec, seeds):
    out.mkdir(exist_ok=False, parents=True)
    key = {}
    for i, seed in enumerate(seeds, start=1):
        versions = list(ARMS)
        if secrets.randbelow(2):
            versions.reverse()
        for side, arm in zip('AB', versions):
            score, record = compose(models[arm], style_score=reference, seed=seed, **spec)
            if record['version'] != arm.removeprefix('v'):
                raise ValueError('wrong checkpoint for arm')
            name = f'{i:02d}-{side}.musicxml'
            (out/name).write_bytes(musicxml(score))
            key[name] = dict(arm=arm, seed=seed, edits=len(record.get('edits', [])))
    return key


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=ROOT/'runs'/'ab-014-015')
    parser.add_argument('--spec', type=Path, default=ROOT/'example-structure.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=4)
    args = parser.parse_args()
    if args.pairs < 1 or args.out.exists():
        parser.error('use a positive pair count and an unused output directory')
    spec = json.loads(args.spec.read_text())
    if spec.get('planner', 'structure') != 'structure' or 'passes' in spec:
        parser.error('use the common structure planner and omit passes')
    index, seed = spec.pop('reference'), spec.pop('seed', 42)
    db = Corpus('train')
    if not 0 <= index < len(db.dual):
        parser.error('invalid reference')
    nets, steps = {}, {}
    for arm in ARMS:
        nets[arm], steps[arm] = load_student(args.run/(arm+'.safetensors'))
    if len(set(steps.values())) != 1:
        parser.error('the exported checkpoints must be from the same step')
    key = render(nets, db.piece(index), args.out/'scores', spec, range(seed, seed + args.pairs))
    (args.out/'key.json').write_text(json.dumps(dict(steps=steps, pairs=key), indent=2))
    print('Listen to scores/ before opening key.json')
