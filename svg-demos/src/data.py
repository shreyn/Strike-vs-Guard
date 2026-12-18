import numpy as np
import random as rand

#box = (x1, x2, y1, y2)
def sample_positions(N, box):
    points = []
    x1, x2, y1, y2 = box
    for i in range(N):
        points.append([rand.uniform(x1, x2), rand.uniform(y1, y2)])
    return np.array(points) #(N,2)


def make_labels(g, r, margin):
    dist = np.linalg.norm(g.edge_feature, axis=-1)
    np.fill_diagonal(dist, np.inf) #dist[i,i] = 0, so before taking min, set diag to inf
    nearest = dist.min(axis=1)
    labels = np.zeros(len(nearest)) #0 = ignore 
    labels[nearest < 2*r] = -1  #unsafe: collision
    labels[nearest > 2*r + margin] = 1  #safe: apart by margin
    return labels


