# ==============================================================================
# VOS ENGINE: normalization, layout and clustering as in VOSviewer
# ------------------------------------------------------------------------------
# Python port of networkanalysis 1.3.0 (https://github.com/CWTSLeiden/networkanalysis),
# the CWTS library behind the layout and clustering of VOSviewer. VOSviewer
# Online runs a TypeScript version of the same library. The port keeps the
# operation order of the Java code and reproduces java.util.Random (the
# algorithm specified in the Java API documentation), so for the same network
# and seed it aims to reproduce the Java implementation. Only the bundled
# reference fixture is independently exercised by this distribution.
# Default parameter values follow VOSviewer Online.
#
# This cell is a modified copy of networkanalysis and keeps its license:
#
# MIT License
#
# Copyright (c) 2018 Centre for Science and Technology Studies (CWTS), Leiden University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# ==============================================================================

import numpy as np

try:
    from numba import njit  # compiles the loops below (available on Kaggle and Colab)
    NUMBA_AVAILABLE = True
except ImportError:  # same results without numba, but minutes instead of seconds
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f


# ------------------------------------------------------------------------------
# java.util.Random (48-bit linear congruential generator)
# ------------------------------------------------------------------------------
def java_random_state(seed):
    """State array for a Java Random seeded like `new Random(seed)`."""
    return np.array([(int(seed) ^ 0x5DEECE66D) & ((1 << 48) - 1)], dtype=np.int64)


@njit
def _jr_next(state, bits):
    s = (int(state[0]) * 25214903917 + 11) & 281474976710655
    state[0] = s
    r = s >> (48 - bits)
    if r >= 2147483648:
        r -= 4294967296
    return r


@njit
def _jr_next_int(state, bound):
    r = _jr_next(state, 31)
    m = bound - 1
    if (bound & m) == 0:
        return (bound * r) >> 31
    u = r
    r = u % bound
    while u - r + m >= 2147483648:
        u = _jr_next(state, 31)
        r = u % bound
    return r


@njit
def _jr_next_double(state):
    a = _jr_next(state, 26)
    b = _jr_next(state, 27)
    return ((a << 27) + b) * 1.1102230246251565e-16


@njit
def _random_permutation(n, state):
    perm = np.arange(n)
    for i in range(n):
        j = _jr_next_int(state, n)
        k = perm[i]
        perm[i] = perm[j]
        perm[j] = k
    return perm


@njit
def _fast_pow(base, exponent):
    if exponent > 0:
        power = base
        for _ in range(1, exponent):
            power *= base
    elif exponent < 0:
        power = 1.0 / base
        for _ in range(-1, exponent, -1):
            power /= base
    else:
        power = 1.0
    return power


@njit
def _fast_exp(x):
    x = float(x)  # plain float: overflow to inf without numpy warnings
    if x < -256.0:
        return 0.0
    x = 1.0 + x / 256.0
    x *= x
    x *= x
    x *= x
    x *= x
    x *= x
    x *= x
    x *= x
    x *= x
    return x


# ------------------------------------------------------------------------------
# Network in compressed sparse row form (Network.java)
# ------------------------------------------------------------------------------
class VOSNetwork:
    """Undirected weighted network: node weights, CSR neighbours, edge weights."""

    def __init__(self, node_weights, first, neighbors, edge_weights, self_link_weight=0.0):
        self.node_weights = np.asarray(node_weights, dtype=np.float64)
        self.first = np.asarray(first, dtype=np.int64)
        self.neighbors = np.asarray(neighbors, dtype=np.int64)
        self.edge_weights = np.asarray(edge_weights, dtype=np.float64)
        self.self_link_weight = float(self_link_weight)

    @property
    def n_nodes(self):
        return len(self.node_weights)

    @property
    def n_edges(self):
        return len(self.neighbors) // 2

    def arrays(self):
        return self.node_weights, self.first, self.neighbors, self.edge_weights

    @classmethod
    def from_edge_list(cls, n_nodes, source, target, weight, node_weights=None):
        """Builds the network from undirected edges given once (source != target).

        Node weights default to the total edge weight of each node, as in
        VOSviewer (`setNodeWeightsToTotalEdgeWeights = true`).
        """
        source = np.asarray(source, dtype=np.int64)
        target = np.asarray(target, dtype=np.int64)
        weight = np.asarray(weight, dtype=np.float64)
        rows = np.concatenate([source, target])
        cols = np.concatenate([target, source])
        w = np.concatenate([weight, weight])
        order = np.lexsort((cols, rows))
        rows, cols, w = rows[order], cols[order], w[order]
        first = np.zeros(n_nodes + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=n_nodes), out=first[1:])
        if node_weights is None:
            node_weights = _row_sums(n_nodes, first, w)
        return cls(node_weights, first, cols, w)


@njit
def _row_sums(n, first, ew):
    out = np.zeros(n)
    for i in range(n):
        s = 0.0
        for k in range(first[i], first[i + 1]):
            s += ew[k]
        out[i] = s
    return out


@njit
def _seq_sum(values):
    s = 0.0
    for v in values:
        s += v
    return s


@njit
def _assoc_strength_weights(n, nw, first, nbrs, ew):
    total_node_weight = _seq_sum(nw)
    out = ew.copy()
    for i in range(n):
        for k in range(first[i], first[i + 1]):
            out[k] = out[k] / ((nw[i] * nw[nbrs[k]]) / total_node_weight)
    return out


@njit
def _fractionalization_weights(n, nw, first, nbrs, ew):
    out = ew.copy()
    for i in range(n):
        for k in range(first[i], first[i + 1]):
            out[k] = out[k] / (2.0 / (n / nw[i] + n / nw[nbrs[k]]))
    return out


def normalize_network(network, method="association_strength"):
    """Normalizes link weights (Network.java). Node weights become 1."""
    n = network.n_nodes
    nw, first, nbrs, ew = network.arrays()
    ones = np.ones(n)
    if method == "association_strength":
        return VOSNetwork(ones, first, nbrs, _assoc_strength_weights(n, nw, first, nbrs, ew))
    if method == "fractionalization":
        return VOSNetwork(ones, first, nbrs, _fractionalization_weights(n, nw, first, nbrs, ew))
    if method == "none":
        return VOSNetwork(ones, first, nbrs, ew.copy(), network.self_link_weight)
    raise ValueError("method must be 'association_strength', 'fractionalization' or 'none'")


# ------------------------------------------------------------------------------
# Clustering helpers (Clustering.java, ComponentsAlgorithm.java)
# ------------------------------------------------------------------------------
@njit
def _remove_empty_clusters(clusters, n_clusters):
    non_empty = np.zeros(n_clusters, dtype=np.bool_)
    for c in clusters:
        non_empty[c] = True
    new_label = np.zeros(n_clusters, dtype=np.int64)
    i = 0
    for j in range(n_clusters):
        if non_empty[j]:
            new_label[j] = i
            i += 1
    for v in range(len(clusters)):
        clusters[v] = new_label[clusters[v]]
    return i


def order_clusters_by_weight(clusters, n_clusters, node_weights):
    """Clustering.orderClustersByWeight(): heaviest cluster first, stable ties."""
    weights = np.zeros(n_clusters)
    for v in range(len(clusters)):
        weights[clusters[v]] += node_weights[v]
    order = sorted(range(n_clusters), key=lambda c: -weights[c])
    new_label = np.zeros(n_clusters, dtype=np.int64)
    i = 0
    while True:
        new_label[order[i]] = i
        i += 1
        if not (i < n_clusters and weights[order[i]] > 0):
            break
    return new_label[clusters], i


def order_clusters_by_n_nodes(clusters, n_clusters):
    return order_clusters_by_weight(clusters, n_clusters, np.ones(len(clusters)))


@njit
def _components(n, first, nbrs):
    clusters = np.zeros(n, dtype=np.int64)
    visited = np.zeros(n, dtype=np.bool_)
    nodes = np.zeros(n, dtype=np.int64)
    n_clusters = 0
    for i in range(n):
        if not visited[i]:
            clusters[i] = n_clusters
            visited[i] = True
            nodes[0] = i
            j = 1
            k = 0
            while True:
                v0 = nodes[k]
                for e in range(first[v0], first[v0 + 1]):
                    v = nbrs[e]
                    if not visited[v]:
                        clusters[v] = n_clusters
                        visited[v] = True
                        nodes[j] = v
                        j += 1
                k += 1
                if k >= j:
                    break
            n_clusters += 1
    return clusters, n_clusters


def identify_components(network):
    """Connected components, largest first (component 0 = largest)."""
    clusters, n_clusters = _components(network.n_nodes, network.first, network.neighbors)
    return order_clusters_by_n_nodes(clusters, n_clusters)


# ------------------------------------------------------------------------------
# Leiden algorithm for the CPM quality function (LeidenAlgorithm.java,
# FastLocalMovingAlgorithm.java, LocalMergingAlgorithm.java)
# ------------------------------------------------------------------------------
@njit
def _fast_local_moving(n, nw, first, nbrs, ew, clusters, n_clusters, resolution, state):
    if n == 1:
        return False, n_clusters
    update = False
    cluster_weights = np.zeros(n)
    n_nodes_per_cluster = np.zeros(n, dtype=np.int64)
    for i in range(n):
        cluster_weights[clusters[i]] += nw[i]
        n_nodes_per_cluster[clusters[i]] += 1
    n_unused = 0
    unused = np.zeros(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        if n_nodes_per_cluster[i] == 0:
            unused[n_unused] = i
            n_unused += 1
    node_order = _random_permutation(n, state)
    ewpc = np.zeros(n)
    nbr_clusters = np.zeros(n, dtype=np.int64)
    stable = np.zeros(n, dtype=np.bool_)
    n_unstable = n
    i = 0
    while True:
        j = node_order[i]
        current = clusters[j]
        cluster_weights[current] -= nw[j]
        n_nodes_per_cluster[current] -= 1
        if n_nodes_per_cluster[current] == 0:
            unused[n_unused] = current
            n_unused += 1
        nbr_clusters[0] = unused[n_unused - 1]
        n_nbr = 1
        for k in range(first[j], first[j + 1]):
            l = clusters[nbrs[k]]
            if ewpc[l] == 0:
                nbr_clusters[n_nbr] = l
                n_nbr += 1
            ewpc[l] += ew[k]
        best = current
        max_inc = ewpc[current] - nw[j] * cluster_weights[current] * resolution
        for m in range(n_nbr):
            l = nbr_clusters[m]
            inc = ewpc[l] - nw[j] * cluster_weights[l] * resolution
            if inc > max_inc:
                best = l
                max_inc = inc
            ewpc[l] = 0.0
        cluster_weights[best] += nw[j]
        n_nodes_per_cluster[best] += 1
        if best == unused[n_unused - 1]:
            n_unused -= 1
        stable[j] = True
        n_unstable -= 1
        if best != current:
            clusters[j] = best
            if best >= n_clusters:
                n_clusters = best + 1
            for k in range(first[j], first[j + 1]):
                v = nbrs[k]
                if stable[v] and clusters[v] != best:
                    stable[v] = False
                    n_unstable += 1
                    idx = i + n_unstable
                    if idx >= n:
                        idx -= n
                    node_order[idx] = v
            update = True
        i = i + 1 if i < n - 1 else 0
        if n_unstable <= 0:
            break
    if update:
        n_clusters = _remove_empty_clusters(clusters, n_clusters)
    return update, n_clusters


@njit
def _local_merging(n, nw, first, nbrs, ew, resolution, randomness, state):
    clusters = np.arange(n)
    if n == 1:
        return clusters, 1
    update = False
    total_node_weight = _seq_sum(nw)
    cluster_weights = nw.copy()
    non_singleton = np.zeros(n, dtype=np.bool_)
    external = _row_sums(n, first, ew)
    node_order = _random_permutation(n, state)
    ewpc = np.zeros(n)
    nbr_clusters = np.zeros(n, dtype=np.int64)
    cum = np.zeros(n + 1)
    for i in range(n):
        j = node_order[i]
        if (not non_singleton[j]) and (external[j] >= cluster_weights[j] * (total_node_weight - cluster_weights[j]) * resolution):
            cluster_weights[j] = 0.0
            external[j] = 0.0
            nbr_clusters[0] = j
            n_nbr = 1
            for k in range(first[j], first[j + 1]):
                l = clusters[nbrs[k]]
                if ewpc[l] == 0:
                    nbr_clusters[n_nbr] = l
                    n_nbr += 1
                ewpc[l] += ew[k]
            best = j
            max_inc = 0.0
            total_t = 0.0
            for m in range(n_nbr):
                l = nbr_clusters[m]
                if external[l] >= cluster_weights[l] * (total_node_weight - cluster_weights[l]) * resolution:
                    inc = ewpc[l] - nw[j] * cluster_weights[l] * resolution
                    if inc > max_inc:
                        best = l
                        max_inc = inc
                    if inc >= 0:
                        total_t += _fast_exp(inc / randomness)
                cum[m] = total_t
                ewpc[l] = 0.0
            if total_t < np.inf:
                r = total_t * _jr_next_double(state)
                min_idx = -1
                max_idx = n_nbr + 1
                while min_idx < max_idx - 1:
                    mid = (min_idx + max_idx) // 2
                    if cum[mid] >= r:
                        max_idx = mid
                    else:
                        min_idx = mid
                chosen = nbr_clusters[max_idx]
            else:
                chosen = best
            cluster_weights[chosen] += nw[j]
            for k in range(first[j], first[j + 1]):
                if clusters[nbrs[k]] == chosen:
                    external[chosen] -= ew[k]
                else:
                    external[chosen] += ew[k]
            if chosen != j:
                clusters[j] = chosen
                non_singleton[chosen] = True
                update = True
    n_clusters = n
    if update:
        n_clusters = _remove_empty_clusters(clusters, n)
    return clusters, n_clusters


@njit
def _nodes_per_cluster(clusters, n_clusters):
    counts = np.zeros(n_clusters + 1, dtype=np.int64)
    for c in clusters:
        counts[c + 1] += 1
    start = np.cumsum(counts)
    fill = start[:-1].copy()
    order = np.zeros(len(clusters), dtype=np.int64)
    for v in range(len(clusters)):
        c = clusters[v]
        order[fill[c]] = v
        fill[c] += 1
    return start, order


@njit
def _refine(n, nw, first, nbrs, ew, clusters, n_clusters, resolution, randomness, state):
    start, members = _nodes_per_cluster(clusters, n_clusters)
    refinement = np.zeros(n, dtype=np.int64)
    n_refined = 0
    index = np.zeros(n, dtype=np.int64)
    for c in range(n_clusters):
        size = start[c + 1] - start[c]
        sub_nw = np.zeros(size)
        sub_first = np.zeros(size + 1, dtype=np.int64)
        for a in range(size):
            index[members[start[c] + a]] = a
        n_sub_edges = 0
        for a in range(size):
            v = members[start[c] + a]
            for k in range(first[v], first[v + 1]):
                if clusters[nbrs[k]] == c:
                    n_sub_edges += 1
        sub_nbrs = np.zeros(n_sub_edges, dtype=np.int64)
        sub_ew = np.zeros(n_sub_edges)
        e = 0
        for a in range(size):
            v = members[start[c] + a]
            sub_nw[a] = nw[v]
            if size > 1:
                for k in range(first[v], first[v + 1]):
                    if clusters[nbrs[k]] == c:
                        sub_nbrs[e] = index[nbrs[k]]
                        sub_ew[e] = ew[k]
                        e += 1
            sub_first[a + 1] = e
        sub_clusters, sub_n = _local_merging(size, sub_nw, sub_first, sub_nbrs, sub_ew, resolution, randomness, state)
        for a in range(size):
            refinement[members[start[c] + a]] = n_refined + sub_clusters[a]
        n_refined += sub_n
    return refinement, n_refined


@njit
def _reduced_network(n, nw, first, nbrs, ew, self_w, clusters, n_clusters):
    start, members = _nodes_per_cluster(clusters, n_clusters)
    r_nw = np.zeros(n_clusters)
    r_first = np.zeros(n_clusters + 1, dtype=np.int64)
    r_nbrs = np.zeros(len(nbrs), dtype=np.int64)
    r_ew = np.zeros(len(nbrs))
    nbrs2 = np.zeros(n_clusters, dtype=np.int64)
    ew2 = np.zeros(n_clusters)
    r_self = self_w
    n_edges = 0
    for i in range(n_clusters):
        j = 0
        for a in range(start[i], start[i + 1]):
            v = members[a]
            r_nw[i] += nw[v]
            for k in range(first[v], first[v + 1]):
                c = clusters[nbrs[k]]
                if c != i:
                    if ew2[c] == 0:
                        nbrs2[j] = c
                        j += 1
                    ew2[c] += ew[k]
                else:
                    r_self += ew[k]
        for kk in range(j):
            r_nbrs[n_edges + kk] = nbrs2[kk]
            r_ew[n_edges + kk] = ew2[nbrs2[kk]]
            ew2[nbrs2[kk]] = 0.0
        n_edges += j
        r_first[i + 1] = n_edges
    return r_nw, r_first, r_nbrs[:n_edges].copy(), r_ew[:n_edges].copy(), r_self


@njit
def _cpm_quality(n, nw, first, nbrs, ew, self_w, clusters, n_clusters, resolution):
    q = 0.0
    for i in range(n):
        j = clusters[i]
        for k in range(first[i], first[i + 1]):
            if clusters[nbrs[k]] == j:
                q += ew[k]
    q += self_w
    cw = np.zeros(n_clusters)
    for i in range(n):
        cw[clusters[i]] += nw[i]
    for c in range(n_clusters):
        q -= cw[c] * cw[c] * resolution
    total_edge_weight = _seq_sum(ew) / 2
    q /= 2 * total_edge_weight + self_w
    return q


def _leiden_iteration(net, clusters, n_clusters, resolution, randomness, state):
    """LeidenAlgorithm.improveClusteringOneIteration(), recursion unrolled."""
    nw, first, nbrs, ew = net.arrays()
    self_w = net.self_link_weight
    n = len(nw)
    levels = []
    update = False
    while True:
        upd, n_clusters = _fast_local_moving(n, nw, first, nbrs, ew, clusters, n_clusters, resolution, state)
        update = update or upd
        if n_clusters >= n:
            break
        refinement, n_refined = _refine(n, nw, first, nbrs, ew, clusters, n_clusters, resolution, randomness, state)
        if n_refined < n:
            reduced = _reduced_network(n, nw, first, nbrs, ew, self_w, refinement, n_refined)
            clusters_reduced = np.zeros(n_refined, dtype=np.int64)
            clusters_reduced[refinement] = clusters
            n_clusters_reduced = n_clusters
            levels.append(refinement)
        else:
            reduced = _reduced_network(n, nw, first, nbrs, ew, self_w, clusters, n_clusters)
            clusters_reduced = np.arange(n_clusters, dtype=np.int64)
            n_clusters_reduced = n_clusters
            levels.append(clusters)
        nw, first, nbrs, ew, self_w = reduced
        n = len(nw)
        clusters, n_clusters = clusters_reduced, n_clusters_reduced
    for level in reversed(levels):
        clusters = clusters[level]
    return update, clusters, n_clusters


def cpm_quality(net, clusters, n_clusters, resolution):
    nw, first, nbrs, ew = net.arrays()
    return _cpm_quality(len(nw), nw, first, nbrs, ew, net.self_link_weight,
                        np.asarray(clusters, dtype=np.int64), int(n_clusters), float(resolution))


def _remove_cluster(net, clusters, n_clusters, cluster):
    """CPMClusteringAlgorithm.removeCluster(). Returns (target, n_clusters)."""
    nw, first, nbrs, ew = net.arrays()
    cluster_weights = np.zeros(n_clusters)
    for v in range(len(clusters)):
        cluster_weights[clusters[v]] += nw[v]
    edge_weight_per_cluster = np.zeros(n_clusters)
    for v in range(len(clusters)):
        if clusters[v] == cluster:
            for k in range(first[v], first[v + 1]):
                edge_weight_per_cluster[clusters[nbrs[k]]] += ew[k]
    target, best_value = -1, 0.0
    for c in range(n_clusters):
        if c != cluster and cluster_weights[c] > 0:
            value = edge_weight_per_cluster[c] / cluster_weights[c]
            if value > best_value:
                target, best_value = c, value
    if target >= 0:
        clusters[clusters == cluster] = target
        if cluster == n_clusters - 1:
            n_clusters = int(clusters.max()) + 1
    return target, n_clusters


def remove_small_clusters_based_on_n_nodes(net, clusters, n_clusters, min_n_nodes):
    """CPMClusteringAlgorithm.removeSmallClustersBasedOnNNodes()."""
    nw, first, nbrs, ew = net.arrays()
    r = _reduced_network(len(nw), nw, first, nbrs, ew, net.self_link_weight, clusters, n_clusters)
    reduced = VOSNetwork(r[0], r[1], r[2], r[3], r[4])
    clusters_reduced = np.arange(reduced.n_nodes, dtype=np.int64)
    n_clusters_reduced = reduced.n_nodes
    n_nodes_per_cluster = np.bincount(clusters, minlength=n_clusters)
    while True:
        smallest, size = -1, min_n_nodes
        for c in range(n_clusters):
            if 0 < n_nodes_per_cluster[c] < size:
                smallest, size = c, n_nodes_per_cluster[c]
        if smallest < 0:
            break
        target, n_clusters_reduced = _remove_cluster(reduced, clusters_reduced, n_clusters_reduced, smallest)
        if target >= 0:
            n_nodes_per_cluster[target] += n_nodes_per_cluster[smallest]
        n_nodes_per_cluster[smallest] = 0
    return clusters_reduced[clusters], n_clusters_reduced


def run_leiden(net, resolution=1.0, n_iterations=10, randomness=0.01,
               n_random_starts=10, seed=0, min_cluster_size=1, merge_small_clusters=True):
    """ClusteringCreator (VOSviewer Online): best of n random starts, cluster 0 = largest.

    With merging enabled, try joining small clusters to linked neighbors.
    Mark any cluster still below the minimum as -1 (no cluster).
    """
    if not isinstance(n_random_starts, (int, np.integer)) or n_random_starts < 1:
        raise ValueError("clustering random starts must be a positive integer")
    state = java_random_state(seed)
    best, best_q = None, -np.inf
    for _ in range(n_random_starts):
        clusters = np.arange(net.n_nodes, dtype=np.int64)
        n_clusters = net.n_nodes
        if n_iterations > 0:
            for _ in range(n_iterations):
                _, clusters, n_clusters = _leiden_iteration(net, clusters, n_clusters, resolution, randomness, state)
        else:
            while True:
                upd, clusters, n_clusters = _leiden_iteration(net, clusters, n_clusters, resolution, randomness, state)
                if not upd:
                    break
        q = cpm_quality(net, clusters, n_clusters, resolution)
        if best is None or q > best_q:
            best, best_q = (clusters.copy(), n_clusters), q
    clusters, n_clusters = best
    if merge_small_clusters:
        clusters, n_clusters = remove_small_clusters_based_on_n_nodes(net, clusters, n_clusters, min_cluster_size)
    clusters, n_clusters = order_clusters_by_n_nodes(clusters, n_clusters)
    if min_cluster_size > 1:
        sizes = np.bincount(clusters, minlength=n_clusters)
        clusters = np.where(sizes[clusters] >= min_cluster_size, clusters, -1)
    # Discarding small clusters changes the number of displayed clusters.
    retained_count = len(np.unique(clusters[clusters >= 0]))
    return clusters, retained_count, best_q


# ------------------------------------------------------------------------------
# VOS layout (VOSLayoutAlgorithm.java, GradientDescentVOSLayoutAlgorithm.java,
# Layout.java)
# ------------------------------------------------------------------------------
@njit
def _improve_layout(n, nw, first, nbrs, ew, x, y, attraction, repulsion, edge_weight_increment,
                    max_n_iterations, initial_step_size, min_step_size, step_size_reduction,
                    required_n_improvements, state):
    node_order = _random_permutation(n, state)
    step_size = initial_step_size
    quality = np.inf
    n_improvements = 0
    visited = np.zeros(n, dtype=np.bool_)
    it = 0
    while it < max_n_iterations and step_size >= min_step_size:
        old_quality = quality
        quality = 0.0
        visited[:] = False
        for jj in range(n):
            k = node_order[jj]
            g1 = 0.0
            g2 = 0.0
            for e in range(first[k], first[k + 1]):
                d1 = x[k] - x[nbrs[e]]
                d2 = y[k] - y[nbrs[e]]
                sq = d1 * d1 + d2 * d2
                dist = np.sqrt(sq)
                a = _fast_pow(dist, attraction)
                if sq > 0:
                    b = ew[e] * a / sq
                    g1 += b * d1
                    g2 += b * d2
                if not visited[nbrs[e]]:
                    if attraction != 0:
                        quality += ew[e] * a / attraction
                    else:
                        quality += ew[e] * np.log(dist)
            for l in range(n):
                if l != k:
                    d1 = x[k] - x[l]
                    d2 = y[k] - y[l]
                    sq = d1 * d1 + d2 * d2
                    dist = np.sqrt(sq)
                    a = _fast_pow(dist, repulsion)
                    if sq > 0:
                        b = nw[k] * nw[l] * a / sq
                        g1 -= b * d1
                        g2 -= b * d2
                    if not visited[l]:
                        if repulsion != 0:
                            quality -= nw[k] * nw[l] * a / repulsion
                        else:
                            quality -= nw[k] * nw[l] * np.log(dist)
                    if edge_weight_increment > 0:
                        a = _fast_pow(dist, attraction)
                        if sq > 0:
                            b = edge_weight_increment * a / sq
                            g1 += b * d1
                            g2 += b * d2
                        if not visited[l]:
                            if attraction != 0:
                                quality += edge_weight_increment * a / attraction
                            else:
                                quality += edge_weight_increment * np.log(dist)
            g_len = np.sqrt(g1 * g1 + g2 * g2)
            x[k] -= step_size * g1 / g_len
            y[k] -= step_size * g2 / g_len
            visited[k] = True
        if quality < old_quality:
            n_improvements += 1
            if n_improvements >= required_n_improvements:
                step_size /= step_size_reduction
                n_improvements = 0
        else:
            step_size *= step_size_reduction
            n_improvements = 0
        it += 1
    return it


@njit
def _layout_quality(n, nw, first, nbrs, ew, x, y, attraction, repulsion, edge_weight_increment):
    quality = 0.0
    for i in range(n):
        for k in range(first[i], first[i + 1]):
            if nbrs[k] < i:
                d1 = x[i] - x[nbrs[k]]
                d2 = y[i] - y[nbrs[k]]
                dist = np.sqrt(d1 * d1 + d2 * d2)
                if attraction != 0:
                    quality += ew[k] * _fast_pow(dist, attraction) / attraction
                else:
                    quality += ew[k] * np.log(dist)
    for i in range(n):
        for j in range(i):
            d1 = x[i] - x[j]
            d2 = y[i] - y[j]
            dist = np.sqrt(d1 * d1 + d2 * d2)
            if repulsion != 0:
                quality -= nw[i] * nw[j] * _fast_pow(dist, repulsion) / repulsion
            else:
                quality -= nw[i] * nw[j] * np.log(dist)
            if edge_weight_increment > 0:
                if attraction != 0:
                    quality += edge_weight_increment * _fast_pow(dist, attraction) / attraction
                else:
                    quality += edge_weight_increment * np.log(dist)
    return quality


@njit
def _average_distance(x, y):
    n = len(x)
    total = 0.0
    for i in range(n):
        for j in range(i):
            d1 = x[i] - x[j]
            d2 = y[i] - y[j]
            total += np.sqrt(d1 * d1 + d2 * d2)
    return total / (n * (n - 1) // 2)


def _median(values):
    s = np.sort(values)
    m = len(s)
    return s[(m - 1) // 2] if m % 2 == 1 else (s[m // 2 - 1] + s[m // 2]) / 2


def standardize_layout(x, y, standardize_distances=True):
    """Layout.standardize(): center, rotate (max variance on x), reflect, rescale."""
    x = np.array(x, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    n = len(x)
    x -= _seq_sum(x) / n
    y -= _seq_sum(y) / n
    v1 = _seq_sum(x * x) / n
    v2 = _seq_sum(y * y) / n
    cov = _seq_sum(x * y) / n
    disc = v1 * v1 + v2 * v2 - 2 * v1 * v2 + 4 * cov * cov
    e1 = (v1 + v2 - np.sqrt(disc)) / 2
    e2 = (v1 + v2 + np.sqrt(disc)) / 2
    a11, a12 = v1 + cov - e1, v2 + cov - e1
    a21, a22 = v1 + cov - e2, v2 + cov - e2
    l1 = np.sqrt(a11 * a11 + a12 * a12)
    l2 = np.sqrt(a21 * a21 + a22 * a22)
    if l1 > 0 and l2 > 0:  # skipped only for a perfectly isotropic layout
        a11, a12, a21, a22 = a11 / l1, a12 / l1, a21 / l2, a22 / l2
        x, y = a11 * x + a12 * y, a21 * x + a22 * y
    if _median(x) > 0:
        x = -x
    if _median(y) > 0:
        y = -y
    if standardize_distances and n > 1:
        d = _average_distance(x, y)
        x, y = x / d, y / d
    return x, y


def run_vos_layout(net, attraction=2, repulsion=1, n_random_starts=1, max_n_iterations=1000,
                   initial_step_size=1.0, min_step_size=0.001, step_size_reduction=0.75,
                   required_n_improvements=5, seed=0, edge_weight_increment=None,
                   initial_coordinates=None):
    """LayoutCreator (VOSviewer Online): best of n random starts, then standardization."""
    if not isinstance(n_random_starts, (int, np.integer)) or n_random_starts < 1:
        raise ValueError("layout random starts must be a positive integer")
    if attraction <= repulsion:
        raise ValueError("attraction must be greater than repulsion")
    nw, first, nbrs, ew = net.arrays()
    n = net.n_nodes
    if edge_weight_increment is None:
        _, n_components = identify_components(net)
        edge_weight_increment = 0.01 if n_components > 1 else 0.0
    state = java_random_state(seed)
    best, best_q = None, np.inf
    for _ in range(n_random_starts):
        if initial_coordinates is None:
            xy = np.array([2 * _jr_next_double(state) - 1 for _ in range(2 * n)])
            x, y = xy[0::2].copy(), xy[1::2].copy()
        else:
            x = np.array(initial_coordinates[0], dtype=np.float64)
            y = np.array(initial_coordinates[1], dtype=np.float64)
        _improve_layout(n, nw, first, nbrs, ew, x, y, int(attraction), int(repulsion),
                        float(edge_weight_increment), int(max_n_iterations), float(initial_step_size),
                        float(min_step_size), float(step_size_reduction), int(required_n_improvements), state)
        q = _layout_quality(n, nw, first, nbrs, ew, x, y, int(attraction), int(repulsion),
                            float(edge_weight_increment))
        if best is None or q < best_q:
            best, best_q = (x, y), q
    x, y = standardize_layout(best[0], best[1], True)
    return x, y, best_q


# ------------------------------------------------------------------------------
# Self-check against the Java reference implementation
# ------------------------------------------------------------------------------
def vos_engine_self_check():
    """Zachary karate club (34 nodes, 78 links), association strength, seed 0.

    Expected values come from networkanalysis 1.3.0 (RunNetworkLayout and
    RunNetworkClustering with -n AssociationStrength --seed 0, 10 random starts
    and 10 iterations for clustering). The first call also compiles the engine.
    """
    import networkx as nx
    edges = np.array(sorted((min(u, v), max(u, v)) for u, v in nx.karate_club_graph().edges()))
    net = normalize_network(VOSNetwork.from_edge_list(34, edges[:, 0], edges[:, 1], np.ones(len(edges))))
    x, y, layout_q = run_vos_layout(net, seed=0)
    clusters, _, cluster_q = run_leiden(net, seed=0)
    expected_xy = [0.7463466822342498, -4.5521152775105804e-4, 0.3784436338724684, 0.01986316100128596]
    expected_clusters = [2, 2, 1, 1, 4, 4, 4, 1, 6, 1, 4, 2, 1, 1, 0, 0, 4, 2, 0, 2, 0, 2, 0, 3,
                         3, 3, 5, 3, 3, 5, 6, 3, 0, 0]
    return (abs(layout_q + 4469.592815922506) < 1e-6
            and np.allclose([x[0], y[0], x[1], y[1]], expected_xy, rtol=0, atol=1e-9)
            and clusters.tolist() == expected_clusters
            and abs(cluster_q - 0.5460921231115067) < 1e-12)
