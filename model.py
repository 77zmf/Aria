"""Aria v0.1.3. Two-voice autoregression with a separate training-only reading task."""
from paths import ROOT, INIT
import json
from dataclasses import dataclass
from notes import (Aria, Corpus, BOS, EOS, SPAN, WINDOW, W, actions, passages, pack,
                   np, mx, nn, optim, tree_flatten, tree_unflatten, RUN)

VERSION = '0.1.3'
SEED = 131303
CROP = 32


def l2(x):
    return x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-8)


class Head(nn.Module):
    """Small prototype classifier. Global and masked columns have separate heads."""
    def __init__(self, k):
        super().__init__()
        self.hidden = nn.Linear(W, W)
        self.prototypes = mx.random.normal((k, W)) * 0.15

    def __call__(self, x):
        return l2(nn.gelu(self.hidden(x))) @ l2(self.prototypes).T


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Aria()
        self.mask = mx.random.normal((W,)) * 0.02
        self.phrase = Head(16)
        self.column = Head(32)

    def features(self, prev, mask=None):
        # Same shifted, causal computation as the decoder. No attention to later blocks.
        a = self.net
        b, t, _ = prev.shape
        assert t >= SPAN and t % SPAN == 0
        z = a.pair(a.event(prev).reshape(b, t, 64))
        if mask is not None:
            z = mx.where(mask[..., None], self.mask, z)
        h = z
        for r, layer in enumerate(a.merge):
            h = layer(z, h, 1 << r)
        g = a.global_memory(h[:, SPAN - 1::SPAN])
        previous = mx.concatenate([mx.zeros_like(g[:, :1]), g[:, :-1]], 1)
        context = mx.broadcast_to(previous[:, :, None, :],
                                   (b, t // SPAN, SPAN, W)).reshape(b, t, W)
        return a.norm(h + nn.gelu(a.control(mx.concatenate([context, h], -1))))

    def predict(self, h, upper):
        # The upper action is predicted before its event enters the lower head.
        a = self.net
        b = a.below(mx.concatenate([h, a.event(upper)], -1))
        return a.top(h), a.low(nn.gelu(b))

    def __call__(self, prev, upper):
        return self.predict(self.features(prev), upper)


def init_reader(initial=INIT):
    mx.random.seed(SEED)
    m = Reader()
    if initial is None:
        mx.eval(m.parameters())
        return m
    weights, metadata = mx.load(str(initial), return_metadata=True)
    from hashlib import sha256
    if json.loads(metadata['state'])['source'] != sha256((RUN / '数据.json').read_bytes()).hexdigest():
        raise ValueError('Wrong dataset for the supplied checkpoint')
    m.net.load_weights([(k, v) for k, v in weights.items() if not k.startswith('opt.')])
    mx.eval(m.parameters())
    return m


def transpose(x, shift):
    """Keep rest, BOS and attack/hold identities. Never clip a pitch."""
    result = x.copy()
    playing = (x > 0) & (x < BOS)
    keys = (x[playing] - 1) % 88 + shift
    if np.any((keys < 0) | (keys >= 88)):
        raise ValueError('pitch outside the piano range')
    result[playing] += shift
    return result


def views(score, dual, rng):
    # One aligned crop per piece. The final action is present only at a real end.
    n = len(score)
    if n < CROP:
        raise ValueError('short score')
    start = int(rng.integers(max(1, n - WINDOW + 2)))
    count = min(n - start, WINDOW)
    x = np.zeros((WINDOW, 2), np.int32)
    u = np.zeros(WINDOW, np.int32)
    y = np.full((WINDOW, 2), -1, np.int32)
    x[0] = score[start - 1] if start else BOS
    seen = min(WINDOW - 1, count)
    x[1:seen+1] = score[start:start+seen]
    segment = score[start:start+count]
    u[:count] = segment[:, 0]
    y[:count] = actions(segment)
    if not dual:
        y[:, 1] = -1
    if count < WINDOW:
        y[count, 0] = EOS

    # Column 0 supplies context only. Real rests remain valid. No padding in crops.
    valid = (np.arange(WINDOW) >= 1) & (np.arange(WINDOW) <= seen)
    keys = (x[(x > 0) & (x < BOS)] - 1) % 88
    shift = 0
    if len(keys):
        lo, hi = max(-5, -int(keys.min())), min(5, 87 - int(keys.max()))
        shift = int(rng.integers(lo, hi+1))
    altered = transpose(x, shift)
    first = int(rng.integers(1, seen - CROP + 2))
    crop = altered[first:first+CROP].copy()
    # Mask contiguous four-column spans, including both voices.
    mask = np.zeros(WINDOW, bool)
    blocks = seen // 4
    begin = int(rng.integers(1, seen - 4 * blocks + 2))
    for j in rng.choice(blocks, max(1, blocks // 3), replace=False):
        mask[begin+4*j:begin+4*j+4] = True
    return x, u, y, altered, crop, valid, mask


@dataclass
class Batch:
    x: mx.array
    upper: mx.array
    labels: mx.array
    altered: mx.array
    crop: mx.array
    valid: mx.array
    mask: mx.array
    selected: mx.array


def batch(db, ids, seed):
    rng = np.random.default_rng(seed)
    rows = [views(db.piece(i), db.dual[i], rng) for i in ids]
    arrays = [np.stack(a) for a in zip(*rows)]
    indices = np.flatnonzero(arrays[-1]).astype(np.int32)
    return Batch(*(mx.array(a) for a in arrays), mx.array(indices))


def pool(h, valid):
    return (h * valid[..., None]).sum(1) / mx.maximum(1, valid.sum(1, keepdims=True))


def balanced(logits, temp=0.07, iterations=4):
    """Per-batch Sinkhorn targets. No cross-batch or validation statistics."""
    x = logits / temp
    q = mx.exp(x - mx.max(x, axis=-1, keepdims=True))
    for _ in range(iterations):
        q = q / mx.maximum(q.sum(0, keepdims=True), 1e-12)
        q = q / mx.maximum(q.sum(1, keepdims=True), 1e-12)
    return mx.stop_gradient(q)


def gram(h):
    z = l2(h)
    return z @ z.transpose(0, 2, 1)


def gram_loss(h, target, valid):
    differences = gram(h) - target
    keep = valid[:, :, None] & valid[:, None, :]
    keep = keep & (mx.arange(h.shape[1])[:, None] != mx.arange(h.shape[1])[None, :])
    return (((differences ** 2) * keep).sum((1, 2)) /
            mx.maximum(1, keep.sum((1, 2)))).mean()


def targets(teacher, anchor, b):
    # Full clean history goes to EMA. A separately frozen snapshot supplies relations.
    h = teacher.features(b.x)
    global_y = balanced(teacher.phrase(pool(h, b.valid)))
    local_y = balanced(teacher.column(h.reshape(-1, W)[b.selected]))
    past_gram = mx.stop_gradient(gram(anchor.features(b.x)))
    return global_y, local_y, past_gram


def soft_ce(logits, target):
    return -(target * nn.log_softmax(logits / 0.14, axis=-1)).sum(-1).mean()


def components(student, b, target):
    clean = student.features(b.x)
    top, low = student.predict(clean, b.upper)
    y = b.labels
    ce = sum((nn.losses.cross_entropy(z, mx.maximum(0, y[:, :, i])) *
              (y[:, :, i] >= 0)).sum() for i, z in enumerate((top, low)))
    ce = ce / mx.maximum(1, (y >= 0).sum())
    if target is None:
        return mx.stack([ce] + [mx.array(0.0)] * 3)
    global_y, local_y, old = target
    masked = student.features(b.altered, b.mask)
    short = student.features(b.crop)
    global_loss = 0.5 * (soft_ce(student.phrase(pool(masked, b.valid)), global_y)
                         + soft_ce(student.phrase(short.mean(axis=1)), global_y))
    local_loss = soft_ce(student.column(masked.reshape(-1, W)[b.selected]), local_y)
    return mx.stack([ce, global_loss, local_loss, gram_loss(clean, old, b.valid)])


COEFFICIENTS = (1.0, 0.10, 0.15, 0.5)


def loss(student, b, target, gram_on=1.0):
    # gram_on=0 until the anchor has been refreshed once; the initial anchor is random.
    weights = mx.array(COEFFICIENTS) * mx.array([1.0, 1.0, 1.0, gram_on])
    return (components(student, b, target) * weights).sum()


def evaluate(model, db, rows_per_call=32):
    """Next-step cross entropy and accuracy over every target of every piece in db."""
    total, count, hits = np.zeros(2), np.zeros(2), np.zeros(2)
    rows = []

    def flush():
        x, u, y = pack(rows)
        for i, z in enumerate(model(x, u)):
            t = y[:, :, i]
            keep = np.asarray(t >= 0)
            ce = np.asarray(nn.losses.cross_entropy(z, mx.maximum(0, t)))
            total[i] += ce[keep].sum()
            count[i] += keep.sum()
            hits[i] += (np.asarray(z.argmax(-1)) == np.asarray(t))[keep].sum()
        rows.clear()

    for i in range(len(db.dual)):
        for r in passages(db.piece(i), db.dual[i], WINDOW):
            rows.append(r)
            if len(rows) == rows_per_call:
                flush()
    if rows:
        flush()
    ce = total / np.maximum(1, count)
    return dict(upper_ce=float(ce[0]), lower_ce=float(ce[1]), ce=float(ce.mean()),
                upper_acc=float(hits[0] / max(1, count[0])),
                lower_acc=float(hits[1] / max(1, count[1])))


def flat(model):
    return dict(tree_flatten(model.parameters()))


def copy_weights(dest, source, momentum=0.0):
    current = flat(dest)
    updated = [(k, mx.stop_gradient(momentum * current[k] + (1.0 - momentum) * v)
                if momentum else mx.stop_gradient(v)) for k, v in flat(source).items()]
    dest.load_weights(updated)
    mx.eval(dest.parameters())
