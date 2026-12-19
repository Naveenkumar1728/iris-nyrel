"""The Emotional Access Tree (§8).

**Built from discovered clusters only.** The base paper's Core/Social/Self-aware
families are human-named categories and stay annotation — given to the tree as
fixed levels they would cap the emotional space at the families a human thought
of in advance, reintroducing discretisation through the back door. The tree here
is agglomerative structure over whatever DBSCAN actually found, so its shape is
a consequence of the instance's history rather than of a taxonomy.

**Honest note on what it is currently for.** `matching` uses exhaustive
nearest-centroid search, which at prototype scale is both exact and cheaper than
descending. This tree is not on the hot path.

**Descent is measurably approximate, and worse than "near boundaries" implies.**
Greedy descent compares a query against *averaged* subtree centroids, and the
mean of two well-separated centroids sits near neither — so the comparison
carries little information about which leaf is actually closest. Measured over
uniformly random queries against four separated clusters it disagrees with
exhaustive nearest on about 19% of them, with excess distance reaching nearly
half the cosine range, and roughly half those disagreements occur where the
correct answer was unambiguous. Pinned by test rather than left as a caveat.

The consequence worth stating plainly: switching matching onto this tree would
be a **behaviour change, not an optimisation**. Making it a usable index would
require exact branch-and-bound with per-node radii, and a valid bound needs
angular distance rather than cosine distance, since cosine distance does not
satisfy the triangle inequality. That is a decision, not a refactor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import linkage, to_tree

from nyrel.eal.clustering import Cluster, cosine_distance


@dataclass(frozen=True)
class AccessNode:
    """One node. Leaves carry a cluster; internal nodes carry only a centroid."""

    centroid: np.ndarray
    children: tuple["AccessNode", ...] = ()
    cluster: Cluster | None = None

    @property
    def is_leaf(self) -> bool:
        return self.cluster is not None

    def leaves(self) -> list[Cluster]:
        if self.is_leaf:
            return [self.cluster]
        return [leaf for child in self.children for leaf in child.leaves()]


class AccessTree:
    """Coarse-to-fine structure over discovered clusters."""

    def __init__(self, root: AccessNode | None) -> None:
        self._root = root

    @property
    def root(self) -> AccessNode | None:
        return self._root

    def __len__(self) -> int:
        return 0 if self._root is None else len(self._root.leaves())

    @classmethod
    def build(cls, clusters: list[Cluster]) -> "AccessTree":
        """Average-linkage hierarchy over cluster centroids, by cosine distance.

        Zero clusters gives an empty tree and one cluster gives a bare leaf.
        Those are structural facts about how many things there are to organise,
        not thresholds — a binary tree over fewer than two nodes has no
        branching to describe.
        """
        usable = [c for c in clusters if c.centroid is not None]
        if not usable:
            return cls(None)
        if len(usable) == 1:
            only = usable[0]
            return cls(AccessNode(centroid=only.centroid, cluster=only))

        centroids = np.vstack([c.centroid for c in usable])
        hierarchy = to_tree(linkage(centroids, method="average", metric="cosine"))

        def convert(node) -> AccessNode:
            if node.is_leaf():
                cluster = usable[node.get_id()]
                return AccessNode(centroid=cluster.centroid, cluster=cluster)
            children = (convert(node.get_left()), convert(node.get_right()))
            centroid = np.mean([child.centroid for child in children], axis=0)
            return AccessNode(centroid=centroid, children=children)

        return cls(convert(hierarchy))

    def descend(self, vector: np.ndarray) -> Cluster | None:
        """Walk down, taking the nearer child at each level.

        **Deliberately not used for retrieval, and not dead code.** §8 and
        §18.17 record the decision: greedy descent over averaged subtree
        centroids disagreed with exhaustive nearest-centroid on 19.2% of random
        queries, so the tree's role was changed to a human-readable view of the
        emotional families an instance has developed, and matching stays on
        exhaustive search. This method is what produced that measurement and is
        what any future re-measurement would use; it has no caller in `nyrel/`
        by design rather than by omission.
        """
        node = self._root
        if node is None:
            return None
        while not node.is_leaf:
            node = min(
                node.children, key=lambda child: cosine_distance(vector, child.centroid)
            )
        return node.cluster
