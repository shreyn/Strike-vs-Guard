import numpy as np


class Graph: #adjacency matrix representation
    def __init__(self, adjacent, edge_feature, node_feature):
        self.adjacent = adjacent        #bool: edge exists if drone j is within R of i
        self.edge_feature = edge_feature #relative position: p[j] - p[i]
        self.node_feature = node_feature #vector to goal: goals[i]-p[i]

"""
Ex: p = np.array([[0.0, 0.0], # drone 0 at (x=0, y=0)
              [1.0, 0.0], # drone 1 at (1, 0)
              [5.0, 0.0]]) # drone 2 at (5, 0)
"""
def build_graph(p, goals, R) -> Graph:
    N = p.shape[0]
    diff = p[None, :, :] - p[:, None, :] #diff[i,j] = p[j]-p[i]
    dist = np.linalg.norm(diff, axis=-1)
    adjacent = (dist < R) & ~np.eye(N, dtype=bool) #within R, and not diagonal
    node_feature = goals - p
    return Graph(adjacent, diff, node_feature)

