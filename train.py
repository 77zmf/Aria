"""Manual launch only. Independent checkpoints. Never writes to a previous run."""
import argparse
import hashlib
import json
import time
import os
import fcntl
from pathlib import Path
from model import (ROOT, RUN, VERSION, SEED, INIT, Corpus, Reader, init_reader, flat,
                   copy_weights, targets, batch, loss, evaluate, mx, nn, np, optim,
                   tree_flatten, tree_unflatten, COEFFICIENTS)
from notes import DEVICE

EMA = 0.996
ANCHOR_PERIOD = 512
BATCH = 32
PEAK_LR = 0.0015
WARMUP = 500
HORIZON = 50000


def lineage():
    h = hashlib.sha256()
    for p in (ROOT / 'model.py', ROOT / 'train.py', RUN / '数据.json',
              RUN / 'train.index.npz', ROOT / 'notes.py', ROOT / 'material.py'):
        h.update(p.read_bytes())
    if INIT:
        h.update(INIT.read_bytes())
    return h.hexdigest()


def models():
    student = init_reader()
    teacher, anchor = Reader(), Reader()
    for other in (teacher, anchor):
        copy_weights(other, student)
        other.eval()
    return student, teacher, anchor


def write_checkpoint(path, nets, opt, config, step):
    data = {}
    for prefix, model in zip(('student', 'teacher', 'anchor'), nets):
        data.update({prefix + '.' + k: v for k, v in flat(model).items()})
    data.update({'opt.' + k: v for k, v in tree_flatten(opt.state)})
    info = dict(config=config, steps=step)
    temp = path.with_suffix('.tmp.safetensors')
    mx.save_safetensors(str(temp), data, metadata={'state': json.dumps(info)})
    temp.replace(path)


def restore(path, nets, opt, config):
    data, meta = mx.load(str(path), return_metadata=True)
    state = json.loads(meta['state'])
    if state['config'] != config:
        raise ValueError('Configuration or inputs have changed. Use a separate run.')
    def group(name):
        return [(k[len(name)+1:], v) for k, v in data.items() if k.startswith(name + '.')]
    for key, model in zip(('student', 'teacher', 'anchor'), nets):
        model.load_weights(group(key))
    opt.state = tree_unflatten(group('opt'))
    mx.eval(*(m.parameters() for m in nets), opt.state)
    assert int(opt.step) == state['steps']
    return state['steps']


def schedule():
    # Linear warmup, then cosine decay to 5% of the peak at HORIZON; constant afterwards.
    return optim.join_schedules(
        [optim.linear_schedule(PEAK_LR * 0.01, PEAK_LR, WARMUP),
         optim.cosine_decay(PEAK_LR, HORIZON - WARMUP, PEAK_LR * 0.05)], [WARMUP])


def validate(out, student, valid, step):
    """Valid-set metrics to valid.jsonl. Keeps the best student by mean cross entropy."""
    student.eval()
    result = dict(step=step, **{k: round(v, 5) for k, v in evaluate(student, valid).items()})
    student.train()
    with (out / 'valid.jsonl').open('a') as f:
        f.write(json.dumps(result) + '\n')
    print(json.dumps(dict(valid=result)), flush=True)
    return result


def run(out, steps, cpu, baseline, every):
    config = dict(version=VERSION, inputs=lineage(), seed=SEED, baseline=baseline,
                  batch=BATCH, weights=list(COEFFICIENTS), ema=EMA, refresh=ANCHOR_PERIOD,
                  lr=dict(peak=PEAK_LR, warmup=WARMUP, horizon=HORIZON, decay=0.01),
                  gram_after=ANCHOR_PERIOD)
    path = out / 'state.safetensors'
    db = Corpus('train')
    valid = Corpus('valid')
    n = len(db.dual)
    if n < BATCH:
        raise ValueError(f'Need at least {BATCH} training scores')
    nets = models()
    student, teacher, anchor = nets
    opt = optim.AdamW(learning_rate=schedule(), weight_decay=0.01)
    step = restore(path, nets, opt, config) if path.exists() else 0
    best_path = out / 'best.safetensors'
    best = None
    if (out / 'valid.jsonl').exists():
        past = [json.loads(l) for l in (out / 'valid.jsonl').read_text().splitlines() if l]
        past = [r for r in past if r['step'] <= step]
        best = min((r['ce'] for r in past), default=None)
    gradient = nn.value_and_grad(student, loss)
    log = (out / 'train.jsonl').open('a')

    def note(**record):
        record['time'] = round(time.time(), 2)
        log.write(json.dumps(record) + '\n')
        log.flush()
        print(json.dumps(record), flush=True)

    note(device=DEVICE, step=step, target=step + steps, batch=BATCH)
    epoch = -1
    stop = step + steps
    while step < stop and not (out / 'PAUSE').exists():
        wall, used = time.monotonic(), time.process_time()
        e, index = divmod(step, (n+BATCH-1)//BATCH)
        if e != epoch:
            order = np.random.default_rng(SEED + e).permutation(n)
            epoch = e
        ids = order[index*BATCH:(index+1)*BATCH]
        b = batch(db, ids, SEED + 1000000 + step)
        answer = None if baseline else targets(teacher, anchor, b)
        value, grads = gradient(student, b, answer, float(step >= ANCHOR_PERIOD))
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        mx.eval(value, norm, grads)
        if not np.isfinite([value.item(), norm.item()]).all():
            raise ArithmeticError('nonfinite update rejected')
        opt.update(student, grads)
        mx.eval(student.parameters(), opt.state)
        step += 1
        if not baseline:
            copy_weights(teacher, student, EMA)
            if step % ANCHOR_PERIOD == 0:
                copy_weights(anchor, teacher)
        if step == stop or step % 100 == 0 or step == 1:
            write_checkpoint(path, nets, opt, config, step)
        if step % 20 == 0 or step == stop or step == 1:
            note(step=step, epoch=e, loss=round(value.item(), 5), lr=float(opt.learning_rate))
        if step % every == 0 or step == stop:
            result = validate(out, student, valid, step)
            if best is None or result['ce'] < best:
                best = result['ce']
                write_checkpoint(best_path, nets, opt, config, step)
        delay = (time.process_time()-used)/cpu - (time.monotonic()-wall)
        if delay > 0:
            time.sleep(delay)
    if step and (out / 'PAUSE').exists():
        write_checkpoint(path, nets, opt, config, step)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, required=True, help='additional steps to run')
    parser.add_argument('--cpu', type=float, default=1.0,
                        help='fraction of one CPU core for the host process (throttles by sleeping)')
    parser.add_argument('--baseline', action='store_true', help='autoregression only')
    parser.add_argument('--every', type=int, default=500, help='validate every N steps')
    args = parser.parse_args()
    if args.steps <= 0 or not 0 < args.cpu <= 1.0 or args.every <= 0:
        parser.error('Specify positive steps and --every, and a CPU fraction in (0,1].')
    name = 'baseline' if args.baseline else 'distill'
    directory = ROOT / 'runs' / name
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / 'PAUSE').exists():
            raise SystemExit('Paused')
        run(directory, args.steps, args.cpu, args.baseline, args.every)
