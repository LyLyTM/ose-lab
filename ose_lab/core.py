"""Exact small-scale laboratory for Order-Space Exploration (OSE).

Reference: Hashemzadeh, Huang, Chandar & Cote, "Sample the Order, Not the
Token: Test-Time Scaling for Masked Diffusion Language Models"
(arXiv:2612.30508v1, submitted 18 Dec 2026).

Everything here is exact rational arithmetic (``Fraction``) over fully
enumerated distributions -- no sampling anywhere.  The toy canvas has
``n <= 5`` binary positions.  A joint distribution ``P`` over sequences is
built from adjacent-agreement and per-position bias weights.  The model
conditional at a masked position is the true conditional of ``P`` given the
revealed canvas, optionally *sharpened* by an integer exponent ``e >= 1``
(the rational analogue of temperature ``T = 1/e``; the paper's published
setting ``T = 0.1`` sharpens, which is exactly why tempered conditionals
are not the conditionals of any joint -- Example C.4 of the paper).

Declared analogues, stated plainly:

* ``e`` integer sharpening replaces temperature division of logits.
* The Plackett-Luce order perturbation of eq. (1), weights
  ``exp(-rank/lambda)``, is parametrised by the rational ratio
  ``r = exp(-1/lambda)`` so weights are ``r**(rank-1)`` exactly.
  ``r = 1/3`` corresponds to ``lambda = 1/ln 3 ~= 0.91``, close to the
  paper's fixed ``lambda = 1`` (``r = e**-1 ~= 0.368``).  ``r = 0`` is the
  default sampler, ``r = 1`` a uniform random order.
* Confidence ranking: positions ranked by the probability of their most
  likely token (the LLaDA/d1 rule; Dream's negative-entropy rule is
  monotone-equivalent on binary positions), ties to the leftmost.
* The answer of a sequence is a deterministic canonicalisation map;
  the headline model uses ``answer = sum(seq)`` with correct answer 3.
"""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import permutations, product

F = Fraction


# --------------------------------------------------------------------------
# Joint distribution and conditionals
# --------------------------------------------------------------------------

def make_joint(n, adj, biases):
    """Joint over {0,1}^n: weight adj per agreeing adjacent pair, bias_i
    per 1 at position i.  Returns dict seq -> Fraction, normalised."""
    joint = {}
    for seq in product((0, 1), repeat=n):
        w = F(1)
        for i in range(n - 1):
            if seq[i] == seq[i + 1]:
                w *= adj
        for i, b in enumerate(biases):
            if seq[i] == 1:
                w *= b
        joint[seq] = w
    total = sum(joint.values())
    return {k: v / total for k, v in joint.items()}


def headline_joint():
    """The headline toy: n=4, adj=2, biases (4, 2, 1, 1/2).

    Answer = sum(seq), correct answer 3 (the mode of the joint answer
    distribution).  At sharpening e=3 the default confidence order gives
    correct share 0.395 against top-wrong 0.391 (margin ~0), while the
    Plackett-Luce mixture at r=1/3 spreads the wrong mass and opens the
    margin to ~0.089 at a single-draw cost of ~1.4 points.
    """
    return make_joint(4, F(2), [F(4), F(2), F(1), F(1, 2)])


def conditional(joint, revealed, pos, e=1):
    """Model conditional p(y_pos | revealed canvas), sharpened by e.

    ``revealed`` is a dict pos -> token.  e=1 gives the true conditional
    of the joint (order-consistent); e>1 sharpens (temperature < 1)."""
    tot = {}
    for seq, w in joint.items():
        if all(seq[p] == t for p, t in revealed.items()):
            tot[seq[pos]] = tot.get(seq[pos], F(0)) + w
    s = sum(tot.values())
    c = {t: v / s for t, v in tot.items()}
    if e != 1:
        c = {t: v ** e for t, v in c.items()}
        s = sum(c.values())
        c = {t: v / s for t, v in c.items()}
    return c


def flattened_conditional(joint, revealed, pos, a):
    """Conditional mixed towards uniform: (1-a)*p + a/2.  Rational
    analogue of temperature > 1 (flattening)."""
    c = conditional(joint, revealed, pos, 1)
    return {t: (1 - a) * c.get(t, F(0)) + a * F(1, 2) for t in (0, 1)}


# --------------------------------------------------------------------------
# Fixed-order factorisation (eq. 2, one member of the mixture)
# --------------------------------------------------------------------------

def order_distribution(joint, order, e=1, greedy=False):
    """Exact output distribution p_theta(y | sigma) for one commit order,
    one position per step.  ``greedy`` commits the argmax token."""
    n = len(order)
    states = {frozenset(): F(1)}
    for pos in order:
        new = {}
        for st, p in states.items():
            rev = dict(st)
            c = conditional(joint, rev, pos, e)
            if greedy:
                t = max(sorted(c), key=lambda t: c[t])
                c = {t: F(1)}
            for t, q in c.items():
                ns = frozenset({**rev, pos: t}.items())
                new[ns] = new.get(ns, F(0)) + p * q
        states = new
    return {tuple(dict(st)[i] for i in range(n)): p
            for st, p in states.items()}


def parallel_distribution(joint, blocks, e=1):
    """Output distribution when each block's positions are committed in
    parallel: tokens drawn independently given the canvas before the
    block (Remark 4.1 / Appendix C.5 parallel-decoding error)."""
    n = sum(len(b) for b in blocks)
    states = {frozenset(): F(1)}
    for block in blocks:
        new = {}
        for st, p in states.items():
            rev = dict(st)
            conds = [conditional(joint, rev, pos, e) for pos in block]
            for toks in product((0, 1), repeat=len(block)):
                q = p
                for c, t in zip(conds, toks):
                    q *= c.get(t, F(0))
                if q == 0:
                    continue
                ns = frozenset({**rev, **dict(zip(block, toks))}.items())
                new[ns] = new.get(ns, F(0)) + q
        states = new
    return {tuple(dict(st)[i] for i in range(n)): p
            for st, p in states.items()}


# --------------------------------------------------------------------------
# The sampler: confidence ranking + Plackett-Luce perturbation (eq. 1)
# --------------------------------------------------------------------------

def confidence_ranking(joint, revealed, masked, e):
    """Masked positions sorted by max-token probability, ties leftmost."""
    scores = {i: max(conditional(joint, revealed, i, e).values())
              for i in masked}
    return sorted(masked, key=lambda i: (-scores[i], i)), scores


def sampler_distribution(joint, e=3, r=F(1, 3), greedy=False,
                         blocks=None, score_noise=None):
    """Exact output distribution of the (perturbed) sampler.

    At each step the masked positions are confidence-ranked; the next
    commit position is drawn with Plackett-Luce weights r**(rank-1)
    (r=0: default sampler; r=1: uniform order).  ``blocks`` restricts the
    ranking/perturbation to within left-to-right blocks (block decoder
    analogue).  ``score_noise`` is an alternative perturbation: weights
    proportional to score**score_noise (perturbing scores, not ranks --
    Appendix C.3 warns this commits the padding tail early).
    Returns (output_dist, order_dist) with exact Fractions.
    """
    n = len(next(iter(joint)))
    if blocks is None:
        blocks = [tuple(range(n))]
    block_of = {}
    for bi, b in enumerate(blocks):
        for i in b:
            block_of[i] = bi
    # state: (frozenset revealed items, order tuple so far)
    states = {(frozenset(), ()): F(1)}
    for _step in range(n):
        new = {}
        for (st, order), p in states.items():
            rev = dict(st)
            masked = [i for i in range(n) if i not in rev]
            cur_block = min(block_of[i] for i in masked)
            cand = [i for i in masked if block_of[i] == cur_block]
            ranking, scores = confidence_ranking(joint, rev, cand, e)
            if score_noise is not None:
                ws = [scores[i] ** score_noise for i in ranking]
            elif r == 0:
                ws = [F(1)] + [F(0)] * (len(ranking) - 1)
            else:
                ws = [r ** k for k in range(len(ranking))]
            s = sum(ws)
            for pos, w in zip(ranking, ws):
                if w == 0:
                    continue
                c = conditional(joint, rev, pos, e)
                if greedy:
                    t = max(sorted(c), key=lambda t: c[t])
                    c = {t: F(1)}
                for t, q in c.items():
                    key = (frozenset({**rev, pos: t}.items()),
                           order + (pos,))
                    new[key] = new.get(key, F(0)) + p * (w / s) * q
        states = new
    out, ord_dist = {}, {}
    for (st, order), p in states.items():
        seq = tuple(dict(st)[i] for i in range(n))
        out[seq] = out.get(seq, F(0)) + p
        ord_dist[order] = ord_dist.get(order, F(0)) + p
    return out, ord_dist


def pl_rank_law(m, r):
    """Distribution of the rank committed at one step with m masked
    positions under Plackett-Luce weights r**(rank-1) (Appendix C.2)."""
    ws = [r ** k for k in range(m)]
    s = sum(ws)
    return [w / s for w in ws]


# --------------------------------------------------------------------------
# Answers, diversity, voting (Section 4.3)
# --------------------------------------------------------------------------

def answer_distribution(out_dist, answer_fn):
    ad = {}
    for seq, p in out_dist.items():
        a = answer_fn(seq)
        ad[a] = ad.get(a, F(0)) + p
    return ad


def diversity(ad):
    """Gini-Simpson index 1 - sum p(a)^2 (exact)."""
    return 1 - sum(p * p for p in ad.values())


def margin_stats(ad, correct):
    p_star = ad.get(correct, F(0))
    w = max([p for a, p in ad.items() if a != correct], default=F(0))
    return p_star, w, p_star - w


def vote_probability(ad, correct, n_draws):
    """Exact probability that the plurality vote over n_draws iid draws
    returns ``correct``.  Ties count as wrong (Proposition 4.5 setup);
    a None answer (unparsable) never wins but consumes draws."""
    p_correct = ad.get(correct, F(0))
    wrong = [p for a, p in ad.items() if a != correct]
    # Integer DP over a common denominator (exact, and far faster than
    # Fraction DP): state = (correct count, wrong counts in fixed order).
    from math import gcd
    den = 1
    for p in [p_correct] + wrong:
        den = den * p.denominator // gcd(den, p.denominator)
    w_correct = int(p_correct * den)
    w_wrong = [int(p * den) for p in wrong]
    states = {(0, tuple([0] * len(wrong))): 1}
    for _ in range(n_draws):
        new = {}
        for (c, wc), p in states.items():
            key = (c + 1, wc)
            new[key] = new.get(key, 0) + p * w_correct
            for j, w in enumerate(w_wrong):
                lst = list(wc)
                lst[j] += 1
                key = (c, tuple(lst))
                new[key] = new.get(key, 0) + p * w
        states = new
    good = sum(p for (c, wc), p in states.items()
               if all(c > x for x in wc))
    return F(good, den ** n_draws)


def pass_at_n(ad, correct, n_draws):
    """Probability at least one of n draws is correct."""
    return 1 - (1 - ad.get(correct, F(0))) ** n_draws


def weighted_vote_probability(draws, correct, n_draws):
    """Exact success probability of the likelihood-weighted vote
    (eq. 17 analogue): each draw carries a weight; an answer's score is
    the sum of weights of draws giving it; ties count as wrong.
    ``draws`` is a list of (answer, weight, probability) for one draw."""
    total = F(0)
    for combo in product(range(len(draws)), repeat=n_draws):
        p = F(1)
        scores = {}
        for idx in combo:
            a, w, q = draws[idx]
            p *= q
            scores[a] = scores.get(a, F(0)) + w
        best = scores.get(correct, F(0))
        if all(best > s for a, s in scores.items() if a != correct):
            total += p
    return total


# --------------------------------------------------------------------------
# Inconsistency iota and the diversity-cost bound (eqs. 3-4)
# --------------------------------------------------------------------------

def tv_distance(d1, d2):
    keys = set(d1) | set(d2)
    return sum(abs(d1.get(k, F(0)) - d2.get(k, F(0))) for k in keys) / 2


def kl_float(p, q):
    return sum(float(v) * math.log(float(v) / float(q[k]))
               for k, v in p.items() if v > 0)


def iota(joint, e, r):
    """Factorization inconsistency I(sigma; y) in nats (float, from exact
    distributions): E_sigma KL(p(.|sigma) || p_lambda)."""
    mixture, ord_dist = sampler_distribution(joint, e=e, r=r)
    total = 0.0
    for order, po in ord_dist.items():
        member = order_distribution(joint, order, e)
        total += float(po) * kl_float(member, mixture)
    return total


def reward_expectation(out_dist, answer_fn, correct):
    return sum(p for seq, p in out_dist.items()
               if answer_fn(seq) == correct)


# --------------------------------------------------------------------------
# GRPO zero-gradient groups (Section 4.4)
# --------------------------------------------------------------------------

def zero_gradient_probability(ad, correct, group):
    """P(all rewards in a group equal) = p*^G + (1-p*)^G for binary
    reward -- the fraction of GRPO steps carrying no gradient."""
    p = ad.get(correct, F(0))
    return p ** group + (1 - p) ** group


def all_same_answer_probability(ad, group):
    return sum(p ** group for p in ad.values())


# --------------------------------------------------------------------------
# Padding-tail canvas (Section 3, fact 4; Appendix C.3)
# --------------------------------------------------------------------------

def padding_canvas(e, rule="rank", r=F(1, 3)):
    """Canvas of 3 reasoning positions + 2 padding positions.

    Declared analogue of Dream's failure: reasoning positions have
    max-token probability 3/5 before sharpening, padding positions
    99/100.  The sampler scores by negative entropy after a nucleus cut
    at top-p 0.9: if the top token already holds >= 9/10 of the mass the
    nucleus is a single token and the score is exactly 0.  At the
    published sharpening (large e) every position scores 0 and the
    leftmost tie-break commits reasoning first; as e falls towards 1
    (temperature raised) the padding tail becomes strictly most
    confident and is committed before the reasoning, truncating it.

    ``rule``: "default" (rank, r=0), "ose" (rank perturbation),
    "score" (perturb scores instead of ranks).  Returns exact
    distribution over commit orders (tuples of position indices;
    positions 3,4 are padding).  Token draws are irrelevant to the
    order mechanism here and are not modelled.
    """
    base_max = [F(3, 5)] * 3 + [F(99, 100)] * 2

    def sharpened_max(p, e):
        return p ** e / (p ** e + (1 - p) ** e)

    def score(i):
        mp = sharpened_max(base_max[i], e)
        if mp >= F(9, 10):
            return F(0)  # nucleus holds one token: entropy exactly 0
        # negative entropy (<= 0), float only for ordering distinct values
        x = float(mp)
        return F(x * math.log(x) + (1 - x) * math.log(1 - x)
                 ).limit_denominator(10 ** 9)

    states = {(frozenset(), ()): F(1)}
    for _ in range(5):
        new = {}
        for (st, order), p in states.items():
            masked = [i for i in range(5) if i not in st]
            ranking = sorted(masked, key=lambda i: (-score(i), i))
            if rule == "default":
                ws = [F(1)] + [F(0)] * (len(ranking) - 1)
            elif rule == "ose":
                ws = [r ** k for k in range(len(ranking))]
            elif rule == "score":
                # Perturbing scores instead of ranks: sampling weights
                # from the scores themselves, w = 1/(1 + 8*H) with H the
                # entropy.  When every score ties at 0 (published
                # sharpening) the weights are all equal and the order is
                # uniform -- the padding tail is committed early with
                # high probability, exactly the Appendix C.3 failure.
                ws = [1 / (1 - 8 * score(i)) for i in ranking]
            else:
                raise ValueError(rule)
            s = sum(ws)
            for pos, w in zip(ranking, ws):
                if w == 0:
                    continue
                key = (frozenset(set(st) | {pos}), order + (pos,))
                new[key] = new.get(key, F(0)) + p * w / s
        states = new
    return {order: p for (st, order), p in states.items()}


def truncated_probability(order_dist, n_reasoning=3):
    """P(a padding position is committed before all reasoning positions
    are committed) -- the answer is cut short."""
    total = F(0)
    for order, p in order_dist.items():
        first_pad = min(order.index(i) for i in range(n_reasoning, 5))
        if first_pad < n_reasoning:
            total += p
    return total
