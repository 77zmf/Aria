"""Paired training of Aria v0.1.4 and v0.1.5. No work at import time."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from model import (ROOT, RUN, SEED, VERSION, Reader, Corpus, batch, flat, mx, nn,
                   np, optim, tree_flatten, tree_unflatten)
from notes import DEVICE
from revision import RevisionReader, VERSION as NEW
from evaluation import measure, save_report
from train import BATCH, schedule

ARMS = ('v0.1.4', 'v0.1.5')


def readers(seed):
    mx.random.seed(seed)
    old = Reader()
    mx.eval(old.parameters())
    mx.random.seed(seed)
    new = RevisionReader()
    mx.eval(new.parameters())
    # Copy rather than assuming backend initialization order.
    new.load_weights(list(flat(old).items()), strict=False)
    mx.eval(new.parameters())
    return old, new


def ce(logits, labels):
    total = 0.
    for v, z in enumerate(logits):
        y = labels[:, :, v]
        total = total + (nn.losses.cross_entropy(z, mx.maximum(y, 0)) * (y >= 0)).sum()
    return total / mx.maximum(1, (labels >= 0).sum())


def objective(net, x, upper, labels):
    if isinstance(net, RevisionReader):
        forecast, revision = net.both(x, upper, labels)
        return 0.5 * (ce(forecast, labels) + ce(revision, labels))
    return ce(net(x, upper), labels)


def fingerprint():
    h = hashlib.sha256()
    paths = [ROOT / file for file in ('model.py', 'notes.py', 'material.py', 'train.py',
                                      'compare.py', 'revision.py', 'evaluation.py')]
    for part in ('train', 'valid'):
        paths.extend([RUN / (part + '.notes'), RUN / (part + '.index.npz')])
    for path in paths:
        h.update(path.name.encode())
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
    return h.hexdigest()


def atomic_weights(path, tensors, state):
    temp = path.with_suffix('.tmp.safetensors')
    mx.save_safetensors(str(temp), tensors, metadata={'state': json.dumps(state)})
    temp.replace(path)


def save_pair(folder, nets, opts, config, step, elapsed):
    weights = {}
    for arm, net, opt in zip(ARMS, nets, opts):
        weights.update({arm + '.student.' + k: v for k, v in flat(net).items()})
        weights.update({arm + '.opt.' + k: v for k, v in tree_flatten(opt.state)})
    atomic_weights(folder/'pair.safetensors', weights,
                   dict(config=config, steps=step, seconds=elapsed))


def export(folder, nets, config, step):
    for arm, net, version in zip(ARMS, nets, (VERSION, NEW)):
        atomic_weights(folder/(arm+'.safetensors'),
                       {'student.' + k: v for k, v in flat(net).items()},
                       dict(config=dict(config, version=version, arm=arm), steps=step))


def restore_pair(path, nets, opts, config):
    if not path.exists():
        return 0, [0., 0.]
    weights, meta = mx.load(str(path), return_metadata=True)
    record = json.loads(meta['state'])
    if record['config'] != config:
        raise ValueError('different inputs, seed or code. Choose another --name.')
    for arm, net, opt in zip(ARMS, nets, opts):
        def get(key):
            p = arm + '.' + key + '.'
            return [(k[len(p):], v) for k, v in weights.items() if k.startswith(p)]
        net.load_weights(get('student'))
        opt.state = tree_unflatten(get('opt'))
        mx.eval(net.parameters(), opt.state)
        if int(opt.step) != record['steps']:
            raise ValueError('mismatched optimizer steps')
    return record['steps'], record['seconds']


def run(args, folder):
    if os.environ.get('ARIA_INIT'):
        raise ValueError('unset ARIA_INIT for a matched, fresh comparison')
    config = dict(seed=args.seed, batch=BATCH, fingerprint=fingerprint(), arms=list(ARMS))
    train = Corpus('train')
    valid = Corpus('valid')
    n = len(train.dual)
    if n < BATCH or not len(valid.dual):
        raise ValueError('invalid corpus')
    nets = readers(args.seed)
    opts = [optim.AdamW(learning_rate=schedule(), weight_decay=0.01) for _ in nets]
    step, elapsed = restore_pair(folder/'pair.safetensors', nets, opts, config)
    if step > args.steps:
        raise ValueError('requested total is below saved step')
    gradients = [nn.value_and_grad(net, objective) for net in nets]
    epoch = -1
    info = dict(device=DEVICE, start=step, target=args.steps, parameters={
        arm: sum(int(v.size) for v in flat(net).values()) for arm, net in zip(ARMS, nets)})
    print(json.dumps(info), flush=True)
    (folder/'config.json').write_text(json.dumps(dict(config, **info), indent=2))

    def validate():
        for net in nets:
            net.eval()
        result = save_report(folder, measure(*nets, valid), step)
        export(folder, nets, config, step)
        for net in nets:
            net.train()
        print(json.dumps(result), flush=True)

    if step == args.steps:
        validate()
        return True
    while step < args.steps:
        if (folder/'PAUSE').exists():
            if step:
                save_pair(folder, nets, opts, config, step, elapsed)
            print('Paused at paired step', step, flush=True)
            return False
        e, index = divmod(step, (n + BATCH - 1) // BATCH)
        if e != epoch:
            order = np.random.default_rng(args.seed + e).permutation(n)
            epoch = e
        ids = order[index * BATCH:(index + 1) * BATCH]
        b = batch(train, ids, args.seed + 1000000 + step)
        mx.eval(b.x, b.upper, b.labels)
        losses = {}
        for i in (step % 2, 1 - step % 2):
            start = time.monotonic()
            value, grads = gradients[i](nets[i], b.x, b.upper, b.labels)
            grads, norm = optim.clip_grad_norm(grads, 1.)
            mx.eval(value, norm, grads)
            if not np.isfinite([value.item(), norm.item()]).all():
                raise ArithmeticError(f'nonfinite update in {ARMS[i]}')
            opts[i].update(nets[i], grads)
            mx.eval(nets[i].parameters(), opts[i].state)
            elapsed[i] += time.monotonic() - start
            losses[ARMS[i]] = float(value.item())
        step += 1
        if step == 1 or step % 20 == 0 or step == args.steps:
            line = json.dumps(dict(step=step, losses=losses, seconds=elapsed))
            with (folder/'train.jsonl').open('a') as f:
                f.write(line + '\n')
            print(line, flush=True)
        due = step % args.every == 0 or step == args.steps
        if step % 100 == 0 or due:
            save_pair(folder, nets, opts, config, step, elapsed)
        if due:
            validate()
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=50000, help='total steps PER ARM, including restored steps')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--every', type=int, default=500)
    parser.add_argument('--name', default='ab-014-015')
    args = parser.parse_args()
    if min(args.steps, args.every) < 1 or args.seed < 0:
        parser.error('use positive steps and interval and a nonnegative seed')
    if not args.name.startswith('ab-') or Path(args.name).name != args.name:
        parser.error('use one directory name starting with ab-')
    folder = ROOT/'runs'/args.name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder/'PAUSE').exists():
            raise SystemExit('Paused')
        run(args, folder)
