import networkx as nx
import numpy as np

try:
    import community as community_louvain
except ImportError:
    community_louvain = None


def build_graph(emb, sim_threshold=0.5, entities=None, titles=None):
    E = np.asarray(emb, dtype=float)
    E = E / np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-12, None)
    S = E @ E.T
    n = E.shape[0]
    g = nx.Graph()
    for i in range(n):
        g.add_node(i, title=titles[i] if titles else str(i))
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(S[i, j])
            shared = entities is not None and bool(entities[i] & entities[j])
            if sim >= sim_threshold or shared:
                g.add_edge(i, j, weight=max(sim, 1e-6))
    return g


def features(g, q_nodes=None, resolution=1.0):
    n = g.number_of_nodes()
    f = {
        "n_nodes": n,
        "n_edges": g.number_of_edges(),
        "density": nx.density(g) if n > 1 else 0.0,
        "n_components": nx.number_connected_components(g) if n else 0,
        "mean_clustering": nx.average_clustering(g) if n > 1 else 0.0,
    }
    f["largest_cc_frac"] = (max((len(c) for c in nx.connected_components(g)), default=0) / n) if n else 0.0
    if community_louvain and g.number_of_edges():
        part = community_louvain.best_partition(g, resolution=resolution, random_state=0)
        f["n_communities"] = len(set(part.values()))
        f["modularity"] = community_louvain.modularity(part, g)
    else:
        f["n_communities"] = f["n_components"]
        f["modularity"] = 0.0
    qn = [v for v in (q_nodes or []) if v in g]
    f["n_q_nodes"] = len(qn)
    dists, bridge = [], 0.0
    for i in range(len(qn)):
        for j in range(i + 1, len(qn)):
            if nx.has_path(g, qn[i], qn[j]):
                d = nx.shortest_path_length(g, qn[i], qn[j])
                dists.append(d)
                if d == 2:
                    bridge = 1.0
    f["q_connected"] = 1.0 if dists else 0.0
    f["q_mean_dist"] = float(np.mean(dists)) if dists else float(n)
    f["q_bridge"] = bridge
    return f
