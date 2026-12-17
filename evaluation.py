"""Paired, piece-level metrics. Only the validation split is opened by compare.py."""
import json
import numpy as np
from model import mx, nn, passages, pack, WINDOW, SPAN, EOS

METRICS = ('ce', 'attack_ce', 'attack_acc', 'upper_ce', 'lower_ce',
           'upper_acc', 'lower_acc', 'review_ce', 'review_causal_ce')


def measure(old, new, db, batch_size=32):
    totals = np.zeros((2, len(db.dual), len(METRICS), 2), dtype=float)
    rows, ids = [], []

    def flush():
        x, u, labels = pack(rows)
        y = np.asarray(labels)
        usable = (y[:, :, 0] >= 0) & (y[:, :, 0] < EOS)
        idx = np.arange(WINDOW)
        end = np.minimum(WINDOW - 1, np.where(usable, idx + 1, 0).max(1))
        future = ((idx // SPAN + 1) * SPAN < end[:, None]) & usable
        original = old(x, u)
        draft, edit = new.both(x, u, labels)
        for arm, (forecast, revised) in enumerate(((original, original), (draft, edit))):
            def add(m, values, mask):
                a = totals[arm, :, m]
                np.add.at(a[:, 0], ids, (values * mask).sum(1))
                np.add.at(a[:, 1], ids, mask.sum(1))
            for v, logits in enumerate(forecast):
                target = mx.maximum(labels[:, :, v], 0)
                keep = y[:, :, v] >= 0
                attack = keep & (y[:, :, v] >= 2) & (y[:, :, v] < EOS)
                ce = np.asarray(nn.losses.cross_entropy(logits, target))
                correct = np.asarray(logits.argmax(-1)) == y[:, :, v]
                add(0, ce, keep)
                add(1, ce, attack)
                add(2, correct, attack)
                add(3 + v, ce, keep)
                add(5 + v, correct, keep)
                revised_ce = np.asarray(nn.losses.cross_entropy(revised[v], target))
                add(7, revised_ce, keep & future)
                add(8, ce, keep & future)
        rows.clear()
        ids.clear()

    for i, dual in enumerate(db.dual):
        for row in passages(db.piece(i), dual, WINDOW):
            rows.append(row)
            ids.append(i)
            if len(rows) == batch_size:
                flush()
    if rows:
        flush()
    if not np.isfinite(totals).all():
        raise ArithmeticError('nonfinite validation metric')
    count = totals[..., 1]
    return np.divide(totals[..., 0], count, out=np.full_like(count, np.nan), where=count > 0)


def paired(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    d = (b - a)[ok]
    if not len(d):
        return None
    rng = np.random.default_rng(137)
    means = rng.choice(d, (2000, len(d)), replace=True).mean(1)
    return dict(n=len(d), old=float(a[ok].mean()), new=float(b[ok].mean()),
                delta=float(d.mean()), interval=np.quantile(means, [0.025, 0.975]).tolist())


def report(values, step):
    results = {name: paired(*values[:, :, j]) for j, name in enumerate(METRICS)}
    results['future_effect_new'] = paired(values[1, :, 8], values[1, :, 7])
    primary = results['ce']
    if primary is None:
        raise ValueError('empty validation set')
    lo, hi = primary['interval']
    verdict = 'v0.1.5' if hi < 0 else 'v0.1.4' if lo > 0 else 'inconclusive'
    return dict(step=step, primary='ce', lower_ce_preferred=verdict, metrics=results)


def save_report(folder, values, step):
    result = report(values, step)
    with (folder/'metrics.jsonl').open('a') as f:
        f.write(json.dumps(result, allow_nan=False) + '\n')
    np.savez(folder/'pieces.npz', scores=values, names=METRICS, step=step)
    table = ['# Aria 双组验证', '', f'两组各训练{step}步。主指标为逐曲等权的因果交叉熵，越低越好。',
             '区间按作品配对重采样，未涵盖训练随机种子差异。', '',
             '|指标|作品数|旧版|新版|新版减旧版|95%区间|',
             '|---|---:|---:|---:|---:|---:|']
    for name in METRICS:
        r = result['metrics'][name]
        if r is None:
            continue
        lo, hi = r['interval']
        table.append(f"|{name}|{r['n']}|{r['old']:.5f}|{r['new']:.5f}|{r['delta']:+.5f}|[{lo:+.5f}, {hi:+.5f}]|")
    title = result['lower_ce_preferred']
    table.extend(['', ('主指标差异暂不明确。' if title == 'inconclusive' else
                       f'本次验证中{title}的主指标较低。'), '',
                  'attack 只计新起音。review_causal_ce 与 review_ce 使用同一批可回看的位置。',
                  '旧版两列相同。新版回看时能读取当前块以后的草稿，两列的差值可衡量后文的帮助。',
                  '续写和回看分别评价，听感需另做盲听。'])
    (folder/'report.md').write_text('\n'.join(table)+'\n')
    return result
