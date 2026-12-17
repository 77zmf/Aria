"""Reconsider a complete two-staff draft in composition time, one edit per pass."""
import numpy as np
from model import BOS, SPAN, WINDOW, actions, mx, nn


def draft_cost(reader, draft, options, slot, blocks):
    """Mean upper-action NLL for each alternative under a common visible draft."""
    k, width = options.shape
    start = slot * width
    stop = start + width
    left = max(0, stop - WINDOW)
    context = draft[left:start]
    # Last observed column, followed by the known prefix and each candidate.
    prev = np.zeros((k, stop - left, 2), np.int32)
    prev[:, 0] = draft[left-1] if left else BOS
    prev[:, 1:1+len(context)] = context
    prev[:, 1+len(context):, 0] = options[:, :-1]
    # Both staves are excluded from the global state over the entire edited slot.
    scene = reader.exchange(*blocks, mx.array([start // SPAN]), mx.array([stop // SPAN]), True)
    local = reader.local_features(mx.array(prev))[:, -width:]
    h = reader.condition(local, scene)
    logits = reader.net.top(h)
    loss = nn.losses.cross_entropy(logits, mx.array(actions(options)))
    return np.asarray(loss.mean(axis=1)).astype('f8')


def path_logprob(plan, path, start):
    return sum(np.log(plan.probabilities(path[:t])[path[t]]) for t in range(start, len(path)))


def reconsider(reader, score, options, plan, path, realize, passes, margin):
    """Greedy, bounded editing. Always freeze the original upper motif."""
    path = list(path)
    changes = []
    for turn in range(passes):
        data = mx.array(score[None, :, :])
        blocks = reader.blocks(data, mx.ones(data.shape[:2], dtype=mx.bool_))
        mx.eval(*blocks)
        ranked = []
        for t in range(1, len(path)):
            prob = plan.probabilities(path[:t])
            entropy = float(-np.dot(prob, np.log2(prob)))
            alt = int(np.argmax(np.where(np.arange(len(prob)) == path[t], -1., prob)))
            impact = float(plan.influence(t, path[t], alt).sum())
            ranked.append((entropy * (1. + impact), t, entropy, impact))
        # At most four open positions per pass. Rebuild after an accepted edit.
        best = None
        for _, t, entropy, impact in sorted(ranked, reverse=True)[:4]:
            costs = draft_cost(reader, score, options, t, blocks)
            # Include all later transitions affected by substituting this candidate.
            logprior = np.array([path_logprob(plan, path[:t]+[j]+path[t+1:], t)
                                 for j in range(len(options))])
            utility = logprior - 2. * costs
            if not np.isfinite(utility).all():
                raise ArithmeticError('nonfinite edit utility')
            choice = int(utility.argmax())
            gain = float(utility[choice] - utility[path[t]])
            if gain > margin and (best is None or gain > best['gain']):
                best = dict(turn=turn+1, slot=t, before=path[t], after=choice, gain=gain,
                            entropy_bits=entropy, impact=impact,
                            before_cost=float(costs[path[t]]), after_cost=float(costs[choice]))
        if best is None:
            break
        path[best['slot']] = best['after']
        changes.append(best)
        score = realize(path)
    return score, path, changes
