"""Tests for ose-lab: exact identities from arXiv:2612.30508v1, Section 4."""

import math
import unittest
from fractions import Fraction as F
from itertools import permutations

from ose_lab.core import (
    all_same_answer_probability, answer_distribution, conditional,
    diversity, flattened_conditional, headline_joint, iota, make_joint,
    margin_stats, order_distribution, padding_canvas, parallel_distribution,
    pass_at_n, pl_rank_law, sampler_distribution, truncated_probability,
    tv_distance, vote_probability, weighted_vote_probability,
    zero_gradient_probability,
)

J = headline_joint()
ANS = lambda s: sum(s)  # noqa: E731
CORRECT = 3


def ad_of(e=3, r=F(0), **kw):
    out, _ = sampler_distribution(J, e=e, r=r, **kw)
    return answer_distribution(out, ANS)


class TestOrderConsistency(unittest.TestCase):
    def test_perfect_model_any_order_equals_joint(self):
        for order in permutations(range(4)):
            self.assertEqual(order_distribution(J, order, e=1), J)

    def test_perfect_model_mixture_equals_joint_all_r(self):
        for r in (F(0), F(1, 10), F(1, 3), F(1)):
            out, _ = sampler_distribution(J, e=1, r=r)
            self.assertEqual(out, J)

    def test_sharpened_conditionals_break_invariance(self):
        tvs = [tv_distance(order_distribution(J, o, e=3), J)
               for o in permutations(range(4))]
        self.assertTrue(all(t > F(1, 4) for t in tvs))
        self.assertGreater(max(tvs) - min(tvs), F(1, 10))

    def test_temperature_moves_perfect_model(self):
        # flattening (T>1 analogue) strictly increases TV from the joint
        tvs = []
        for a in (F(0), F(1, 4), F(1, 2), F(1)):
            states = {frozenset(): F(1)}
            for pos in range(4):
                new = {}
                for st, p in states.items():
                    c = flattened_conditional(J, dict(st), pos, a)
                    for t, q in c.items():
                        ns = frozenset({**dict(st), pos: t}.items())
                        new[ns] = new.get(ns, F(0)) + p * q
                states = new
            d = {tuple(dict(st)[i] for i in range(4)): p
                 for st, p in states.items()}
            tvs.append(tv_distance(d, J))
        self.assertEqual(tvs[0], 0)
        self.assertTrue(all(x < y for x, y in zip(tvs, tvs[1:])))

    def test_conditional_normalised(self):
        c = conditional(J, {0: 1, 2: 0}, 1, e=3)
        self.assertEqual(sum(c.values()), 1)


class TestSampler(unittest.TestCase):
    def test_r0_nearly_left_to_right(self):
        # confidence ranking is canvas-dependent, but the realised
        # default order is left-to-right with probability > 99%
        # (cf. Dream: 98.1% of commits at the leftmost masked position)
        _, od = sampler_distribution(J, e=3, r=F(0))
        self.assertEqual(sum(od.values()), 1)
        self.assertGreater(od[(0, 1, 2, 3)], F(99, 100))

    def test_r1_uniform_orders(self):
        # confidence ranking recomputed per canvas, so order distribution
        # at r=1 is uniform over the 24 orders only if every ranking is a
        # permutation of masked positions -- which it is.
        _, od = sampler_distribution(J, e=3, r=F(1))
        self.assertEqual(len(od), 24)
        self.assertTrue(all(p == F(1, 24) for p in od.values()))

    def test_pl_rank_law_geometric(self):
        law = pl_rank_law(8, F(1, 3))
        self.assertEqual(sum(law), 1)
        # P(rank1) = (1-r)/(1-r^8), close to paper's 1-exp(-1/lambda)=2/3
        self.assertAlmostEqual(float(law[0]), 2 / 3, places=3)
        mean_rank = sum((k + 1) * p for k, p in enumerate(law))
        self.assertAlmostEqual(float(mean_rank), 1.5, places=2)

    def test_greedy_default_deterministic(self):
        ad = ad_of(r=F(0), greedy=True)
        self.assertEqual(ad, {CORRECT: F(1)})
        self.assertEqual(diversity(ad), 0)

    def test_greedy_ose_splits_answers(self):
        ad = ad_of(r=F(1, 3), greedy=True)
        self.assertEqual(set(ad), {2, 3})
        self.assertGreater(ad[3], ad[2])
        ad_uniform = ad_of(r=F(1), greedy=True)
        self.assertEqual(ad_uniform[2], ad_uniform[3])


class TestMarginAndVote(unittest.TestCase):
    def test_default_margin_near_zero(self):
        _, _, m = margin_stats(ad_of(r=F(0)), CORRECT)
        self.assertLess(abs(m), F(1, 100))

    def test_ose_opens_margin_by_spreading_wrong(self):
        base = ad_of(r=F(0))
        ad = ad_of(r=F(1, 3))
        p0, w0, m0 = margin_stats(base, CORRECT)
        p1, w1, m1 = margin_stats(ad, CORRECT)
        self.assertGreater(m1, m0 + F(1, 20))
        # mechanism of Section 4.3: w falls much more than p* moves
        self.assertGreater(w0 - w1, 5 * abs(p1 - p0))

    def test_uniform_order_margin_negative(self):
        _, _, m = margin_stats(ad_of(r=F(1)), CORRECT)
        self.assertLess(m, 0)

    def test_vote_improves_then_degrades(self):
        v0 = vote_probability(ad_of(r=F(0)), CORRECT, 16)
        v_mid = vote_probability(ad_of(r=F(1, 5)), CORRECT, 16)
        v_unif = vote_probability(ad_of(r=F(1)), CORRECT, 16)
        self.assertGreater(v_mid, v0)
        self.assertLess(v_unif, v0)

    def test_vote_probability_bruteforce_small(self):
        ad = {3: F(1, 2), 2: F(1, 3), 4: F(1, 6)}
        # N=1: vote is the single draw
        self.assertEqual(vote_probability(ad, 3, 1), F(1, 2))
        # N=2: correct needs both draws (ties count wrong)
        self.assertEqual(vote_probability(ad, 3, 2), F(1, 4))

    def test_pass_at_n(self):
        ad = ad_of(r=F(1, 3))
        self.assertEqual(pass_at_n(ad, CORRECT, 1), ad[CORRECT])
        self.assertGreater(pass_at_n(ad, CORRECT, 16), F(999, 1000))

    def test_hoeffding_bound_vacuous_at_toy_margins(self):
        ad = ad_of(r=F(1, 3))
        _, _, m = margin_stats(ad, CORRECT)
        bound = len(ad) * math.exp(-16 * float(m) ** 2 / 2)
        self.assertGreater(bound, 1)  # bound says nothing at N=16
        exact_wrong = 1 - vote_probability(ad, CORRECT, 16)
        self.assertLess(float(exact_wrong), bound)


class TestIota(unittest.TestCase):
    def test_iota_zero_iff_consistent(self):
        self.assertAlmostEqual(iota(J, 1, F(1, 3)), 0.0, places=12)
        self.assertGreater(iota(J, 3, F(1, 3)), 0.04)

    def test_iota_grows_with_sharpening(self):
        vals = [iota(J, e, F(1, 3)) for e in (1, 2, 3, 4)]
        self.assertTrue(all(x < y for x, y in zip(vals, vals[1:])))

    def test_diversity_cost_bound_holds(self):
        from ose_lab.core import reward_expectation
        io = iota(J, 3, F(1, 3))
        mix, od = sampler_distribution(J, e=3, r=F(1, 3))
        acc_mix = reward_expectation(mix, ANS, CORRECT)
        dev = sum(float(po) * abs(float(reward_expectation(
            order_distribution(J, o, 3), ANS, CORRECT) - acc_mix))
            for o, po in od.items())
        self.assertLessEqual(dev, math.sqrt(2 * io))


class TestParallelAndBlocks(unittest.TestCase):
    def test_singleton_blocks_equal_sequential(self):
        d = parallel_distribution(J, [(0,), (1,), (2,), (3,)], e=3)
        self.assertEqual(d, order_distribution(J, (0, 1, 2, 3), e=3))

    def test_parallel_block_error_large(self):
        seq = order_distribution(J, (0, 1, 2, 3), e=3)
        d = parallel_distribution(J, [(0, 1), (2, 3)], e=3)
        self.assertGreater(tv_distance(d, seq), F(1, 4))

    def test_block_ose_margin_between(self):
        _, _, m_global = margin_stats(ad_of(r=F(1, 3)), CORRECT)
        _, _, m_block = margin_stats(
            ad_of(r=F(1, 3), blocks=[(0, 1), (2, 3)]), CORRECT)
        _, _, m_default = margin_stats(ad_of(r=F(0)), CORRECT)
        self.assertLess(m_default, m_block)
        self.assertLess(m_block, m_global)


class TestPaddingTail(unittest.TestCase):
    def test_nucleus_tie_cliff(self):
        # below the cliff the padding tail is most confident: truncated
        self.assertEqual(
            truncated_probability(padding_canvas(4, "default")), 1)
        # at published sharpening all scores tie at 0, leftmost wins
        self.assertEqual(
            truncated_probability(padding_canvas(6, "default")), 0)

    def test_score_perturbation_commits_tail(self):
        p_score = truncated_probability(padding_canvas(6, "score"))
        p_ose = truncated_probability(padding_canvas(6, "ose"))
        self.assertEqual(p_score, F(9, 10))
        self.assertLess(p_ose, p_score)
        self.assertGreater(p_ose, 0)  # rank locality is not free either


class TestGRPOAndWeightedVote(unittest.TestCase):
    def test_zero_gradient_greedy(self):
        ad0 = ad_of(r=F(0), greedy=True)
        self.assertEqual(zero_gradient_probability(ad0, CORRECT, 8), 1)
        ad1 = ad_of(r=F(1, 3), greedy=True)
        self.assertLess(zero_gradient_probability(ad1, CORRECT, 8),
                        F(1, 20))
        self.assertEqual(all_same_answer_probability(ad0, 8), 1)

    def test_weighted_vote_breaks_ties(self):
        # two answers, equal shares; correct draws carry weight 2
        draws = [(3, F(2), F(1, 2)), (2, F(1), F(1, 2))]
        # N=2 plurality: need both correct = 1/4; weighted: any correct
        # draw wins (2 > 1, 4 > 0) = 3/4
        self.assertEqual(weighted_vote_probability(draws, 3, 2), F(3, 4))
        ad = {3: F(1, 2), 2: F(1, 2)}
        self.assertEqual(vote_probability(ad, 3, 2), F(1, 4))


class TestOtherJoints(unittest.TestCase):
    def test_invariance_holds_for_other_joint(self):
        j2 = make_joint(5, F(3), [F(2), F(1), F(1, 2), F(1), F(3)])
        out, _ = sampler_distribution(j2, e=1, r=F(1, 3))
        self.assertEqual(out, j2)


if __name__ == "__main__":
    unittest.main()
