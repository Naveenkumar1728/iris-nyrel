"""Emotion Applied Logic — clustering, pattern match, and the applied blend (§8)."""

from nyrel.eal.access_tree import AccessNode, AccessTree
from nyrel.eal.clustering import Cluster, ClusterSpace, cosine_distance
from nyrel.eal.encoding import (
    ContentEncoder,
    ESVCEncoder,
    HashingContentEncoder,
    make_content_encoder,
)
from nyrel.eal.instance import AppliedEmotion, EALInstance
from nyrel.eal.matching import Match, match, novelty_emotion

__all__ = [
    "AccessNode",
    "AccessTree",
    "AppliedEmotion",
    "Cluster",
    "ClusterSpace",
    "ContentEncoder",
    "EALInstance",
    "ESVCEncoder",
    "HashingContentEncoder",
    "make_content_encoder",
    "Match",
    "cosine_distance",
    "match",
    "novelty_emotion",
]
