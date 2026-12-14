"""Communication graphs and client roles of the experiments.

Each topology has ten clients. L-clients hold labeled data only, M-clients labeled and unlabeled
data, U-clients unlabeled data only. The adjacency matrix includes self-loops.
"""
import numpy as np

# Graph of the main experiments (Tables III and IV) and of topology 3.
_GRAPH_1 = np.array([
    [1, 0, 1, 0, 0, 0, 1, 1, 1, 0],
    [0, 1, 0, 1, 1, 1, 0, 0, 0, 1],
    [1, 0, 1, 0, 1, 0, 0, 1, 1, 0],
    [0, 1, 0, 1, 1, 1, 0, 1, 0, 0],
    [0, 1, 1, 1, 1, 0, 0, 0, 0, 1],
    [0, 1, 0, 1, 0, 1, 1, 0, 1, 0],
    [1, 0, 0, 0, 0, 1, 1, 1, 0, 1],
    [1, 0, 1, 1, 0, 0, 1, 1, 0, 0],
    [1, 0, 1, 0, 0, 1, 0, 0, 1, 1],
    [0, 1, 0, 0, 1, 0, 1, 0, 1, 1],
])

# Double star: L-clients 0 and 1 are the hubs; M/U-clients are leaves (client 2 hangs on hub 1,
# client 3 on hub 0), so the M/U subgraph has no edge.
_GRAPH_4 = np.array([
    [1, 1, 0, 1, 1, 1, 1, 0, 0, 0],
    [1, 1, 1, 0, 0, 0, 0, 1, 1, 1],
    [0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
])

# Ring 0-3-6-1-4-7-2-5-8-9-0.
_GRAPH_5 = np.array([
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 1],
    [0, 1, 0, 0, 1, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0, 1, 0, 1, 0, 0],
    [1, 0, 0, 1, 0, 0, 1, 0, 0, 0],
    [0, 1, 0, 0, 1, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
    [0, 1, 0, 1, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, 1, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 1, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 1, 1],
])

# id: (adjacency, L-clients, M-clients, U-clients)
_TOPOLOGIES = {
    1: (_GRAPH_1, [0, 1], [2, 3], [4, 5, 6, 7, 8, 9]),
    3: (_GRAPH_1, [0], [1, 2, 3], [4, 5, 6, 7, 8, 9]),
    4: (_GRAPH_4, [0, 1], [2, 3], [4, 5, 6, 7, 8, 9]),
    5: (_GRAPH_5, [0, 1, 2], [3, 4, 5], [6, 7, 8, 9]),
}


def get_topology(topology_id):
    """Return (number of clients, L ids, M ids, U ids, adjacency matrix)."""
    adjacency, l_ids, m_ids, u_ids = _TOPOLOGIES[int(topology_id)]
    return len(adjacency), list(l_ids), list(m_ids), list(u_ids), adjacency.copy()
