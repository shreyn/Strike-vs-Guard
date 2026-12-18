## Graph
**graph.py:**
- build_graph: adjacency matrix
	- adjacent$[i][j]$ is true when drone ${}j{}$ is within ${}R{}$ of drone ${}i{}$
	- edge_feature${}[i, j] = p[j] - p[i]{}$: relative position
	- node_feature: arrow to goal
## Data
**data.py:**
- sample_positions: makes random points within 2d box
- make_labels: labels each drone by its nearest neighbor: 
	- -1 (unsafe): closer than 2r
	- +1 (safe): farther than 2r + margin
	- 0 (ignored): in between
## Network for h
**networks.py:**
1. message MLP: reads each neighbors arrow, converts to 32 numbers
2. masked sum: adds messages from neighbors only
3. output MLP: turns sum into one ${}h{}$ per drone
Key finding: