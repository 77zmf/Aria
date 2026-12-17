"""Small exhaustive oracles for the structural planner. NumPy only."""
from itertools import product
import unittest
import numpy as np
from numpy.testing import assert_allclose
from planner import (make_plan, position_graph, recall_sources, shape_affinity,
                     softmax, spread, style_terms)


def tokens(keys, durations=(4, 4, 4, 4)):
    return [p - 20 + 88 * (t > 0) for p, d in zip(keys, durations) for t in range(d)]


def enumerate_future(plan, prefix):
    """Sum over paths, independently of the linear influence recurrence."""
    n = len(plan.sources)
    k = plan.local.shape[-1]
    out = np.zeros((n - len(prefix), k))
    for rest in product(range(k), repeat=len(out)):
        path = list(prefix)
        prob = 1.
        for j in rest:
            prob *= plan.probabilities(path)[j]
            path.append(j)
        for t, j in enumerate(rest):
            out[t, j] += prob
    assert_allclose(out.sum(1), 1., atol=1e-13)
    return out


class TestPlanner(unittest.TestCase):
    def setUp(self):
        self.opts = np.array([tokens([60, 62, 64, 60]), tokens([60, 62, 65, 60]),
                              tokens([62, 64, 66, 62])])
        self.aff = shape_affinity(self.opts)
        rng = np.random.default_rng(16)
        self.p = softmax(rng.normal(size=(7, 3)))
        self.p[0] = [1., 0., 0.]
        style = tuple(softmax(rng.normal(size=k)) for k in (12, 175, 17))
        self.u, self.b = style_terms(self.opts, style, 1.0)
        self.links = [(1, 4), (2, 5), (1, 5), (4, 6), (3, 6)]
        self.src = recall_sources(7, self.links, None)

    def plan(self, mix=0.25, continuity=0.65):
        return make_plan(self.p, self.u, self.b, self.aff, self.src, mix, continuity)

    def test_relative_pitch_and_timing(self):
        self.assertEqual(self.aff[0, 2], 1.)
        self.assertLess(self.aff[0, 1], 1.)
        moved = tokens([60, 62, 64, 60], (3, 5, 4, 4))
        self.assertLess(shape_affinity(np.array([self.opts[0], moved]))[0, 1], 1.)
        with self.assertRaises(ValueError):
            shape_affinity(np.zeros((2, 16)))

    def test_spread_and_anchor(self):
        graph = position_graph(7, self.links)
        sim = softmax(self.aff * 3)
        p = spread(graph, sim)
        assert_allclose(p[0], [1, 0, 0])
        assert_allclose(p.sum(1), 1.)
        self.assertTrue(np.all(p[1:] > 0))
        self.assertFalse(np.allclose(p, spread(graph, sim, activation=0.)))
        self.assertFalse(np.allclose(p, spread(graph, sim, inhibition=0.)))
        walk = np.full_like(p, 1 / 3)
        walk[0] = p[0]
        for _ in range(14):
            walk[1:] = 0.5 * (walk + graph @ walk @ sim)[1:]
        assert_allclose(spread(graph, sim, 0, 0), walk, atol=1e-14)

    def test_local_chain_against_exact_path_law(self):
        plan = self.plan(0., 0.)
        weights, forward = [], []
        for rest in product(range(3), repeat=6):
            path = (0,) + rest
            weight, prob = 1., 1.
            for t in range(1, 7):
                i, j = path[t-1:t+1]
                weight *= self.p[t, j] * np.exp(self.u[j] + self.b[i, j])
                prob *= plan.probabilities(path[:t])[j]
            weights.append(weight)
            forward.append(prob)
        assert_allclose(forward, weights / np.sum(weights), rtol=1e-12, atol=1e-15)

    def test_direct_and_delayed_response(self):
        # Identical endpoints. Holding local shape feedback at zero isolates recall.
        assert_allclose(self.plan(0., 0.).influence(1, 0, 1), 0., atol=1e-14)
        self.assertGreater(self.plan(0.).influence(1, 0, 1)[0], 1e-4)
        response = self.plan(0.25, 0.).influence(1, 0, 1)
        assert_allclose(response[:2], 0., atol=1e-14)
        self.assertGreater(response[2], 1e-3)
        self.assertGreater(response[4], 1e-3)

    def test_exact_tv_under_crossing_echoes(self):
        for mix in (0., 0.25, 1.):
            plan = self.plan(mix)
            for prefix in ([0], [0, 2, 1], [0, 0, 0]):
                a = enumerate_future(plan, prefix + [0])
                b = enumerate_future(plan, prefix + [1])
                tv = np.abs(a - b).sum(axis=1) / 2
                assert_allclose(plan.influence(len(prefix), 0, 1), tv, atol=1e-13)
            assert_allclose(plan.influence(2, 1, 1), 0.)
            self.assertEqual(plan.influence(6, 1, 2).size, 0)

    def test_path_diagnostics(self):
        plan = self.plan()
        path, records = plan.draw(np.random.default_rng(99))
        self.assertEqual((path, records), plan.draw(np.random.default_rng(99)))
        self.assertEqual(path[0], 0)
        for t, r in enumerate(records, 1):
            p = plan.probabilities(path[:t])
            self.assertAlmostEqual(-np.log2(p[path[t]]), r['surprise_bits'])
            self.assertNotEqual(r['alternative'], path[t])
            self.assertEqual(len(r['tv_by_future_slot']), 6 - t)
            self.assertAlmostEqual(sum(r['tv_by_future_slot']), r['tv_sum'])

    def test_sources_and_errors(self):
        self.assertEqual(recall_sources(4, [], None)[3], (0, 1))
        self.assertEqual(recall_sources(4, [(3, 1), (1, 3)], None)[3], (1,))
        self.assertEqual(recall_sources(4, [(0, 3)], [])[3], ())
        for pair in [(1, 2), (2, 0), (-1, 3), (0, 4), (0.5, 3)]:
            with self.assertRaises(ValueError):
                recall_sources(4, [], [pair])
        with self.assertRaises(ValueError):
            position_graph(5, [[1, 5]])
        for value in (-1., 1.1, float('nan')):
            with self.assertRaises(ValueError):
                self.plan(value)
        with self.assertRaises(ValueError):
            self.plan().influence(0, 1, 2)
        with self.assertRaises(ValueError):
            self.plan().influence(2, 1, 4)

    def test_full_size(self):
        n, k = 64, 28
        p = spread(position_graph(n, []), softmax(np.eye(k) * 5))
        plan = make_plan(p, np.linspace(-150, 0, k), np.eye(k) * 36, np.eye(k),
                         recall_sources(n, [], None))
        path, diag = plan.draw(np.random.default_rng(0))
        self.assertEqual(len(path), n)
        self.assertTrue(all(np.isfinite(r['surprise_bits'] + r['tv_sum']) for r in diag))


if __name__ == '__main__':
    unittest.main()
