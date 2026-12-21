"""ose-lab: exact small-scale laboratory for Order-Space Exploration."""

from .core import (  # noqa: F401
    answer_distribution, conditional, diversity, headline_joint, iota,
    make_joint, margin_stats, order_distribution, padding_canvas,
    parallel_distribution, pl_rank_law, sampler_distribution,
    truncated_probability, tv_distance, vote_probability,
)

__version__ = "0.1.0"
