"""Aria's upper-line planner. Only NumPy, no reader state or training side effects."""
from dataclasses import dataclass
import math
import numpy as np


def normalize(x):
    return x / x.sum(axis=-1, keepdims=True)


def softmax(x):
    return normalize(np.exp(x - x.max(axis=-1, keepdims=True)))


def position_graph(slots, links):
    if type(slots) is not int or not 2 <= slots <= 64:
        raise ValueError('slots must be an integer in 2..64')
    graph = np.eye(slots) + np.eye(slots, k=1) + np.eye(slots, k=-1)
    for a, b in links:
        if any(type(i) is not int or not 0 <= i < slots for i in (a, b)):
            raise ValueError('invalid link')
        graph[a, b] = graph[b, a] = 1
    return normalize(graph)


def shape_affinity(options):
    """Compare relative attacks and articulation, invariant to whole-motif shifts.

    The candidate builder preserves attack count, including repeated pitches.
    Half the L1 distance between onset masks counts displaced attacks.
    """
    attack = (options > 0) & (options <= 88)
    counts = attack.sum(1)
    if not counts[0] or not np.all(counts == counts[0]):
        raise ValueError('variations must have the same positive attack count')
    notes = options[attack].astype(float).reshape(len(options), -1)
    relative = notes - notes[:, :1]
    pitch = np.abs(relative[:, None] - relative[None, :]).sum(-1)
    timing = (attack[:, None] != attack[None, :]).sum(-1) * 0.5
    rest = options == 0
    silence = (rest[:, None] != rest[None, :]).sum(-1) * 0.5
    return np.exp(-0.5 * pitch - timing - silence)


def spread(graph, similarity, activation=1.5, inhibition=1.0):
    """Anchored local reinforcement with a slower, broader inhibitory field."""
    n, k = len(graph), len(similarity)
    p = np.full((n, k), 1.0 / k)
    p[0] = np.eye(k)[0]
    slow = p.copy()
    wide = graph @ graph @ graph

    def saturate(x):
        return x / (x + 1.0 / k)

    for _ in range(2 * n):
        shared = p @ similarity
        drive = graph @ shared
        slow = 0.5 * (slow + wide @ shared)
        reaction = activation * saturate(p) - inhibition * saturate(slow)
        p[1:] = 0.5 * (p[1:] + softmax(np.log(drive[1:]) + reaction[1:]))
    return p


def recall_sources(slots, links, echoes):
    """An explicit list overrides automatic retrieval. No echo can read the future."""
    if echoes is None:
        echoes = [(min(a, b), max(a, b)) for a, b in links if abs(a - b) >= 2]
        if not echoes:
            echoes = [(s, t) for t in range(2, slots) for s in range(t - 1)]
    sources = [set() for _ in range(slots)]
    for s, t in echoes:
        if not (type(s) is int and type(t) is int and 0 <= s and s + 2 <= t < slots):
            raise ValueError('each echo needs two in-range slots, source + 2 <= target')
        sources[t].add(s)
    return tuple(tuple(sorted(x)) for x in sources)


def style_terms(options, style, strength):
    """Log unary scores and log boundary weights of the v0.1.3 sampler."""
    if not 0 <= strength <= 4:
        raise ValueError('style must be in [0,4]')
    pc, motion, rhythm = (np.log(a) for a in style[:3])
    starts, ends, score = [], [], []
    for x in options:
        ids = np.flatnonzero((x > 0) & (x <= 88))
        pitches = x[ids] + 20
        lengths = np.diff(ids).clip(max=16)
        starts.append(pitches[0])
        ends.append(pitches[-1])
        logp = pc[pitches % 12].mean()
        if len(lengths):
            logp += (motion[np.diff(pitches) + 87] + rhythm[lengths]).mean()
        score.append(logp)
    bridge = strength * motion[np.subtract.outer(starts, ends).T + 87]
    return strength * np.asarray(score), bridge


@dataclass(frozen=True)
class Plan:
    """A normalized mixture of conditional kernels with deterministic source weights.

    local[t-1] and recall[t-1] both predict slot t. The suffix message in
    these kernels integrates the *local chain* only. The final law is a
    product of normalized mixtures, not the Gibbs law of a graph with loops.
    """
    local: np.ndarray
    recall: np.ndarray
    sources: tuple
    mix: float

    def _advance(self, t, previous, history):
        near = previous @ self.local[t - 1]
        src = self.sources[t]
        if not src or not self.mix:
            return near
        past = history[list(src)].mean(axis=0)
        return (1 - self.mix) * near + self.mix * (past @ self.recall[t - 1])

    def probabilities(self, prefix):
        """P(Y_t | prefix) for a concrete, zero-based path starting at candidate 0."""
        k = self.local.shape[-1]
        t = len(prefix)
        if not (1 <= t < len(self.sources) and prefix[0] == 0 and
                all(isinstance(i, (int, np.integer)) and 0 <= i < k for i in prefix)):
            raise ValueError('invalid prefix')
        history = np.eye(k)[list(prefix)]
        return self._advance(t, history[-1], history)

    def influence(self, slot, a, b):
        """Exact future marginal TV after substituting a for b in one free slot.

        Both prefixes are identical before slot. A difference of marginals
        propagates linearly even for overlapping or crossing recall links.
        """
        n, k = len(self.sources), self.local.shape[-1]
        if not (all(type(v) is int for v in (slot, a, b)) and
                1 <= slot < n and 0 <= a < k and 0 <= b < k):
            raise ValueError('invalid slot or candidate')
        delta = np.zeros((n, k))
        delta[slot, a] += 1.0
        delta[slot, b] -= 1.0
        for t in range(slot + 1, n):
            delta[t] = self._advance(t, delta[t - 1], delta)
        return np.minimum(1., 0.5 * np.abs(delta[slot + 1:]).sum(axis=1))

    def draw(self, rng):
        """Record the same conditional used to sample each realized variation."""
        path, reports = [0], []
        for t in range(1, len(self.sources)):
            p = self.probabilities(path)
            choice = int(rng.choice(len(p), p=p))
            alt = int(np.argmax(np.where(np.arange(len(p)) == choice, -1., p)))
            distances = self.influence(t, choice, alt)
            reports.append(dict(slot=t, choice=choice, alternative=alt,
                                surprise_bits=-math.log2(p[choice]),
                                probability=float(p[choice]),
                                alternative_probability=float(p[alt]),
                                tv_by_future_slot=distances.tolist(),
                                tv_sum=float(distances.sum())))
            path.append(choice)
        return path, reports


def make_plan(prior, unary, bridge, affinity, sources, echo_mix=0.25, continuity=0.65):
    """Backward lookahead, then one local and one retrieval kernel per free slot."""
    if not 0 <= echo_mix <= 1 or not 0 <= continuity <= 4:
        raise ValueError('echo_mix must be in [0,1] and continuity in [0,4]')
    n, k = prior.shape
    if len(sources) != n or np.any(prior[1:] <= 0):
        raise ValueError('expected a source list per slot and positive free priors')
    local = np.empty((n - 1, k, k))
    recall = np.empty_like(local)
    pair = bridge + continuity * affinity
    suffix = np.zeros(k)
    for t in range(n - 1, 0, -1):
        field = np.log(prior[t]) + unary + suffix
        logits = pair + field
        local[t - 1] = softmax(logits)
        recall[t - 1] = softmax(3.0 * affinity + field)
        suffix = np.logaddexp.reduce(logits, axis=1)
        suffix -= suffix.max()
    return Plan(local, recall, sources, echo_mix)
