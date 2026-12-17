"""Aria v0.1.5. A causal first draft and a separate, two-sided revision pass."""
from model import Reader, W, SPAN, EOS, mx, nn

VERSION = '0.1.5'


class RevisionReader(Reader):
    """Two shared local/global exchanges. No contextualized future keys."""

    def __init__(self):
        super().__init__()  # same order and seed as the original reader
        self.phase = mx.random.normal((SPAN, W)) * 0.1
        self.hold_event = mx.random.normal((32,)) * 0.02
        self.pool_norm = nn.RMSNorm(W)
        self.local = nn.Linear(W, W)
        self.feedback = nn.Linear(W, W, bias=False)
        self.direction = mx.random.normal((2, W)) * 0.1
        self.rate_gate = nn.Linear(2 * W, W)
        self.gate = nn.Linear(2 * W, W)
        self.project = nn.Linear(W, W, bias=False)

    def blocks(self, score, valid):
        """Independent keys. A held note must not reveal a hidden onset's pitch."""
        b, length, _ = score.shape
        n = length // SPAN
        event = self.net.event(score)
        event = mx.where((score > 88)[..., None], self.hold_event, event)
        z = self.net.pair(event.reshape(b, length, 64)).reshape(b, n, SPAN, W)
        mask = valid.reshape(b, n, SPAN, 1)
        pooled = (nn.gelu(z + self.phase) * mask).sum(2) / mx.maximum(1, mask.sum(2))
        return self.pool_norm(pooled), mask.sum(2).squeeze(-1) > 0

    def exchange(self, keys, present, starts, ends, review):
        """Every query excludes its entire [start, end) span in BOTH iterations.

        The field updated for one query is never passed to another query.
        Otherwise a hidden bar could return through a visible neighbor.
        """
        pos = mx.arange(keys.shape[1])[None, :]
        left, right = pos < starts[:, None], pos >= ends[:, None]
        allowed = (left | right) if review else left
        weights = (present[:, None, :] & allowed[None, :, :]).astype(mx.float32)
        weights = weights / mx.maximum(1., weights.sum(-1, keepdims=True))
        directions = mx.where(left[..., None], self.direction[0], self.direction[1])
        local = self.local(keys)[:, None, :, :] + directions[None, :, :, :]
        z = mx.zeros((keys.shape[0], starts.shape[0], W))
        for _ in range(2):
            response = mx.tanh(local + self.feedback(z)[:, :, None, :])
            proposal = (weights[..., None] * response).sum(2)
            rate = mx.sigmoid(self.rate_gate(mx.concatenate([z, proposal], -1)))
            z = z + rate * (proposal - z)
        return z

    def condition(self, h, scene):
        """One state per block, or broadcast one held-out motif state."""
        b, length, _ = h.shape
        n = length // SPAN
        z = mx.broadcast_to(scene[:, :, None, :], (b, n, SPAN, W)).reshape(b, length, W)
        gain = mx.sigmoid(self.gate(mx.concatenate([h, z], -1)))
        return h + gain * self.project(z)

    def local_features(self, prev):
        return super().features(prev)

    def contexts(self, prev, labels=None):
        # prev[t] is note t-1. Never append a ground truth target at the right edge.
        score = mx.concatenate([prev[:, 1:], mx.zeros_like(prev[:, :1])], 1)
        t = mx.arange(prev.shape[1])[None, :]
        last = mx.full((prev.shape[0], 1), prev.shape[1] - 1)
        if labels is not None:
            # Valid past can include an unscored prefix in overlapping windows.
            valid = (labels[:, :, 0] >= 0) & (labels[:, :, 0] < EOS)
            last = mx.minimum(last, mx.max(mx.where(valid, t + 1, 0), axis=1, keepdims=True))
        return self.blocks(score, t < last)

    def features(self, prev, mask=None):
        if mask is not None:
            raise ValueError('paired reader training uses next-event supervision only')
        h = self.local_features(prev)
        keys, present = self.contexts(prev)
        ix = mx.arange(keys.shape[1])
        scene = self.exchange(keys, present, ix, ix + 1, False)
        return self.condition(h, scene)

    def both(self, prev, upper, labels):
        h = self.local_features(prev)
        keys, present = self.contexts(prev, labels)
        ix = mx.arange(keys.shape[1])
        draft = self.exchange(keys, present, ix, ix + 1, False)
        edit = self.exchange(keys, present, ix, ix + 1, True)
        return (self.predict(self.condition(h, draft), upper),
                self.predict(self.condition(h, edit), upper))
