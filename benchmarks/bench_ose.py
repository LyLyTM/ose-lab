"""Benchmark tables for ose-lab.  Run: python3 benchmarks/bench_ose.py

All numbers are exact Fractions printed as decimals; no sampling.
Reference: arXiv:2612.30508v1 (Order-Space Exploration).
"""

import math
import sys
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ose_lab.core import (  # noqa: E402
    all_same_answer_probability, answer_distribution, conditional,
    diversity, flattened_conditional, headline_joint, iota, kl_float,
    make_joint, margin_stats, order_distribution, padding_canvas,
    parallel_distribution, pass_at_n, pl_rank_law, reward_expectation,
    sampler_distribution, truncated_probability, tv_distance,
    vote_probability, weighted_vote_probability, zero_gradient_probability,
)

J = headline_joint()
ANS = lambda s: sum(s)  # noqa: E731
CORRECT = 3


def fmt(x, nd=3):
    return f"{float(x):.{nd}f}"


def ad_of(e=3, r=F(0), **kw):
    out, _ = sampler_distribution(J, e=e, r=r, **kw)
    return answer_distribution(out, ANS)


print("== Table 1: order invariance, perfect vs sharpened model (Prop 4.3) ==")
print("e   TV(member, joint) min/max over 24 orders   acc range   TV(mixture r=1/3, joint)")
for e in (1, 2, 3, 4, 6):
    tvs, accs = [], []
    for order in permutations(range(4)):
        d = order_distribution(J, order, e)
        tvs.append(tv_distance(d, J))
        accs.append(answer_distribution(d, ANS)[CORRECT])
    mix, _ = sampler_distribution(J, e=e, r=F(1, 3))
    print(f"{e}   {fmt(min(tvs))} / {fmt(max(tvs))}   "
          f"{fmt(min(accs))}..{fmt(max(accs))}   {fmt(tv_distance(mix, J))}")

print("\n== Table 2: temperature degrades even a perfect model (Prop 4.3) ==")
print("flatten a (=T>1 analogue)   acc   TV vs joint     sharpen e (=T<1)   acc   TV")
for a, e in zip((F(0), F(1, 4), F(1, 2), F(3, 4), F(1)), (1, 2, 3, 4, 6)):
    states = {frozenset(): F(1)}
    for pos in range(4):
        new = {}
        for st, p in states.items():
            c = flattened_conditional(J, dict(st), pos, a)
            for t, q in c.items():
                ns = frozenset({**dict(st), pos: t}.items())
                new[ns] = new.get(ns, F(0)) + p * q
        states = new
    d = {tuple(dict(st)[i] for i in range(4)): p for st, p in states.items()}
    ad = answer_distribution(d, ANS)
    d2 = order_distribution(J, (0, 1, 2, 3), e)
    ad2 = answer_distribution(d2, ANS)
    print(f"a={str(a):>4}   {fmt(ad[CORRECT])}   {fmt(tv_distance(d, J))}"
          f"        e={e}   {fmt(ad2[CORRECT])}   {fmt(tv_distance(d2, J))}")

print("\n== Table 3: default sampler is deterministic under greedy tokens ==")
for r in (F(0), F(1, 10), F(1, 3), F(1)):
    out, od = sampler_distribution(J, e=3, r=r, greedy=True)
    ad = answer_distribution(out, ANS)
    print(f"r={str(r):>4}  orders={len(od):2d}  answers="
          f"{ {k: fmt(v) for k, v in sorted(ad.items())} }  "
          f"diversity={fmt(diversity(ad))}  vote@16={fmt(vote_probability(ad, CORRECT, 16))}")

print("\n== Table 4: Plackett-Luce rank law (Appendix C.2), m=8 masked ==")
print("r      lambda=1/ln(1/r)  P(rank1)  paper 1-exp(-1/lambda)  mean rank  P(rank>4)")
for r in (F(1, 10), F(1, 5), F(1, 3), F(1, 2), F(2, 3), F(1)):
    law = pl_rank_law(8, r)
    lam = 1 / math.log(1 / float(r)) if r < 1 else float("inf")
    mean_rank = sum((k + 1) * p for k, p in enumerate(law))
    print(f"{str(r):>4}   {lam:6.2f}          {fmt(law[0])}     "
          f"{1 - math.exp(-1 / lam) if r < 1 else 0:.3f}                  "
          f"{fmt(mean_rank, 2)}     {fmt(sum(law[4:]))}")

print("\n== Table 5: OSE sweep r (e=3): single-draw, diversity, vote ==")
print("r      p*     w      margin  diversity  vote@4  vote@8  vote@16  pass@16")
for r in (F(0), F(1, 20), F(1, 10), F(1, 5), F(1, 3), F(1, 2), F(2, 3), F(1)):
    ad = ad_of(r=r)
    p_star, w, m = margin_stats(ad, CORRECT)
    print(f"{str(r):>4}   {fmt(p_star)}  {fmt(w)}  {fmt(m)}   {fmt(diversity(ad))}     "
          f"{fmt(vote_probability(ad, CORRECT, 4))}   {fmt(vote_probability(ad, CORRECT, 8))}   "
          f"{fmt(vote_probability(ad, CORRECT, 16))}    {fmt(pass_at_n(ad, CORRECT, 16))}")

print("\n== Table 6: where the margin comes from -- wrong mass spreads ==")
base = ad_of(r=F(0))
for r in (F(1, 10), F(1, 5), F(1, 3), F(1)):
    ad = ad_of(r=r)
    print(f"r={str(r):>4}  dp*={fmt(ad[CORRECT] - base[CORRECT], 3):>7}  "
          f"dw={fmt(margin_stats(ad, CORRECT)[1] - margin_stats(base, CORRECT)[1], 3):>7}  "
          f"answers={ {k: fmt(v) for k, v in sorted(ad.items())} }")

print("\n== Table 7: vote condition and Hoeffding bound (Prop 4.5) ==")
print("r      margin  N   exact P(vote wrong)   bound K exp(-N m^2/2)")
for r in (F(0), F(1, 5), F(1, 3), F(1)):
    ad = ad_of(r=r)
    _, _, m = margin_stats(ad, CORRECT)
    for n in (8, 16, 32):
        exact = 1 - vote_probability(ad, CORRECT, n)
        bound = len(ad) * math.exp(-n * float(m) ** 2 / 2) if m > 0 \
            else math.exp(-n * float(m) ** 2 / 2)
        print(f"{str(r):>4}   {fmt(m)}   {n:3d}   {fmt(exact)}              {bound:.3f}")

print("\n== Table 8: iota = I(order; output) and diversity-cost bound (eqs 3-4) ==")
print("e   r      iota(nats)  sqrt(2 iota)  E_sigma|acc_sigma - acc_mix|  |acc_default - acc_mix|")
for e in (1, 2, 3, 4):
    for r in (F(1, 5), F(1, 3)):
        io = iota(J, e, r)
        mix, od = sampler_distribution(J, e=e, r=r)
        acc_mix = reward_expectation(mix, ANS, CORRECT)
        dev = sum(float(po) * abs(float(reward_expectation(
            order_distribution(J, order, e), ANS, CORRECT) - acc_mix))
            for order, po in od.items())
        default, _ = sampler_distribution(J, e=e, r=F(0))
        acc_def = reward_expectation(default, ANS, CORRECT)
        print(f"{e}   {str(r):>4}   {io:.4f}      {math.sqrt(2 * io):.3f}        "
              f"{dev:.3f}                        {fmt(abs(acc_def - acc_mix))}")

print("\n== Table 9: parallel commits (Remark 4.1): independent tokens per block ==")
seq = order_distribution(J, (0, 1, 2, 3), 3)
for blocks in ([(0,), (1,), (2,), (3,)], [(0, 1), (2, 3)],
               [(0, 1, 2, 3)], [(3, 2), (1, 0)], [(0, 3), (1, 2)]):
    d = parallel_distribution(J, blocks, e=3)
    ad = answer_distribution(d, ANS)
    print(f"blocks={blocks}  TV vs sequential={fmt(tv_distance(d, seq))}  "
          f"acc={fmt(ad[CORRECT])}  answers={ {k: fmt(v) for k, v in sorted(ad.items())} }")

print("\n== Table 10: padding tail -- nucleus tie cliff (Section 3, App C.3) ==")
print("e (sharpening; T=1/e)   P(truncated) default / OSE r=1/3 / score-perturbation")
for e in (1, 2, 3, 4, 5, 6, 10):
    row = [truncated_probability(padding_canvas(e, rule))
           for rule in ("default", "ose", "score")]
    print(f"e={e:2d}   {fmt(row[0])} / {fmt(row[1])} / {fmt(row[2])}")

print("\n== Table 11: block decoder -- perturbation only inside blocks ==")
for blocks in ([(0, 1, 2, 3)], [(0, 1), (2, 3)], [(0,), (1, 2), (3,)]):
    ad = ad_of(r=F(1, 3), blocks=blocks)
    p_star, w, m = margin_stats(ad, CORRECT)
    print(f"blocks={blocks}  p*={fmt(p_star)} w={fmt(w)} margin={fmt(m)} "
          f"vote@16={fmt(vote_probability(ad, CORRECT, 16))}")

print("\n== Table 12: GRPO zero-gradient groups (Section 4.4) ==")
print("sampler          p*     P(zero-grad) G=4/8/16      P(all same answer) G=8")
for name, ad in (("default r=0", ad_of(r=F(0))),
                 ("OSE r=1/5", ad_of(r=F(1, 5))),
                 ("OSE r=1/3", ad_of(r=F(1, 3))),
                 ("greedy r=0", ad_of(r=F(0), greedy=True)),
                 ("greedy r=1/3", ad_of(r=F(1, 3), greedy=True))):
    zg = [zero_gradient_probability(ad, CORRECT, g) for g in (4, 8, 16)]
    print(f"{name:16s} {fmt(ad[CORRECT])}  "
          f"{fmt(zg[0])} / {fmt(zg[1])} / {fmt(zg[2])}      "
          f"{fmt(all_same_answer_probability(ad, 8))}")

print("\n== Table 13: canonicalisation and unparsable draws ==")
# raw surface forms: answer = sum, but seqs with sum 2 split into two
# surface forms by first token; seq 0000 is unparsable (None).
def raw(s):
    if s == (0, 0, 0, 0):
        return None
    if sum(s) == 2:
        return f"2{'a' if s[0] else 'b'}"
    return str(sum(s))

out, _ = sampler_distribution(J, e=3, r=F(1, 3))
ad_raw = answer_distribution(out, raw)
ad_can = answer_distribution(out, ANS)
print(f"raw answers={ {str(k): fmt(v) for k, v in sorted(ad_raw.items(), key=lambda kv: str(kv[0]))} }")
print(f"vote@8 canonical={fmt(vote_probability(ad_can, CORRECT, 8))}  "
      f"raw={fmt(vote_probability(ad_raw, '3', 8))}  "
      f"P(None)={fmt(ad_raw[None])}")

print("\n== Table 14: likelihood-weighted vote vs plurality, small N (eq 17) ==")
# each draw: answer with a confidence weight = max-token prob product
# analogue: weight 2 for draws whose sequence is the greedy output of
# its order, else 1.  Enumerated exactly over (answer, weight) types.
out, od = sampler_distribution(J, e=3, r=F(1, 3))
types = {}
for seq, p in out.items():
    w = F(2) if seq in ((1, 1, 1, 0), (1, 1, 0, 0)) else F(1)
    key = (ANS(seq), w)
    types[key] = types.get(key, F(0)) + p
draws = [(a, w, p) for (a, w), p in sorted(types.items())]
ad = ad_of(r=F(1, 3))
for n in (2, 3, 4, 5):
    print(f"N={n}  plurality={fmt(vote_probability(ad, CORRECT, n))}  "
          f"weighted={fmt(weighted_vote_probability(draws, CORRECT, n))}")

print("\n== Table 15: exploration efficiency eta = dD/dA (Section 4.3) ==")
def member_error(ad):
    return 2 * (1 - ad[CORRECT])

print("axis        step            dDiversity   dMemberError   eta")
prev = None
for r in (F(0), F(1, 20), F(1, 10), F(1, 5), F(1, 3), F(1, 2), F(1)):
    ad = ad_of(r=r)
    cur = (diversity(ad), member_error(ad))
    if prev is not None:
        dD, dA = cur[0] - prev[0], cur[1] - prev[1]
        eta = fmt(dD / dA, 2) if dA != 0 else "inf"
        print(f"order r     -> {str(r):>4}        {fmt(dD):>7}      {fmt(dA):>7}      {eta}")
    prev = cur
prev = None
for e in (3, 2, 1):
    ad = ad_of(e=e, r=F(0))
    cur = (diversity(ad), member_error(ad))
    if prev is not None:
        dD, dA = cur[0] - prev[0], cur[1] - prev[1]
        eta = fmt(dD / dA, 2) if dA != 0 else "inf"
        print(f"temp e      -> {e}            {fmt(dD):>7}      {fmt(dA):>7}      {eta}")
    prev = cur
# flattening axis from the perfect model
prev = None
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
    d = {tuple(dict(st)[i] for i in range(4)): p for st, p in states.items()}
    ad = answer_distribution(d, ANS)
    cur = (diversity(ad), member_error(ad))
    if prev is not None:
        dD, dA = cur[0] - prev[0], cur[1] - prev[1]
        eta = fmt(dD / dA, 2) if dA != 0 else "inf"
        print(f"flatten a   -> {str(a):>4}        {fmt(dD):>7}      {fmt(dA):>7}      {eta}")
    prev = cur
