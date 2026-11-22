import numpy as np
import scipy.sparse as sp
import json
from scipy.sparse.csgraph import connected_components


#################################################
#### Function that return P: Transition Matrix ##
#################################################

# dense only: small tests, A must be a NumPy array

def transition_matrix(A):
    # Divide each column of A by its out-degree; dangling columns stay zero
    out = A.sum(axis=0)
    P =  np.divide(A, out, out=np.zeros_like(A), where=out > 0)
    return P


##############################################
### Function that return G: Google Matrix  ###
##############################################

# dense only: small tests, A must be a NumPy array

def google_matrix_dense(A, alpha=0.85, v=None):
    # Dense G, only for small tests. alpha=1 gives the surfer without teleportation
    n = A.shape[0]
    if v is None:
        v = np.ones(n) / n
    dangling = (A.sum(axis=0) == 0)
    P_fixed = transition_matrix(A) + np.outer(v, dangling)
    G = alpha * P_fixed + (1 - alpha) * np.outer(v, np.ones(n))
    return G

###########################################
#### Function that return The PageRank ####
###########################################

def pagerank_eig(G):
    # Reference PageRank (dense eigen-decomposition, small tests only).
    # np.linalg.eig(G) computes ALL the eigenvalues and eigenvectors of G, so it works only for small graphs.
    # w: the n eigenvalues of G. V: a matrix whose column k is the eigenvector of w[k].
    w, V = np.linalg.eig(G)

    # Index of the largest eigenvalue: for G it is 1, and its eigenvector is the PageRank.
    i = np.argmax(w.real)

    # V[:, i] is the eigenvector of that eigenvalue; .real drops the (zero) imaginary part.
    # np.abs fixes the sign: an eigenvector is defined up to a factor, so it can come out all negative.
    x = np.abs(V[:, i].real)

    # eig returns a vector of length 1 in the 2-norm, NOT with sum 1.
    # Dividing by the sum makes the entries sum to 1, so it is a probability distribution like our x.
    return x / x.sum()



##########################################################################################################
### The function describe(A) allows us to know the graph before the use, it summarizes the information ###
##########################################################################################################


def describe(A, name="graph"):

    print(f"\n[{name}]")
    # the matrix A is a sparse adjacency matrix nxn with A[j, i] = 1 for the edge i -> j.

    n = A.shape[0]                              # number of NODES
    n_edges = A.nnz                             # number of NON-zero entries = number of EDGES

    # Out-degrees: SUM of each column. For a sparse matrix .sum() returns NumPy "matrix" of shape (1, n);
    out_deg = np.asarray(A.sum(axis=0)).ravel()

    # incoming edges or in-degrees
    in_deg = np.asarray(A.sum(axis=1)).ravel()

    #mask for finding the 0 in the out_degree and find if P has columns with 0
    mk_out = (out_deg == 0)
    mk_in = (in_deg == 0)

    n_dangling = int((mk_out).sum())      # number of nodes with NO outgoing links (dangling) (sum how many 0 are in the out_deg)
    n_no_in = int((mk_in).sum())          # number of nodes that nobody links to (NO incoming links)



    # Strongly connected components (scc): groups of nodes where every node can reach every other.
    # labels[i] = index of the component that contains node i.

    n_scc, labels = connected_components(A, directed=True, connection="strong")  # It splits a graph into groups of nodes that are connected to each other,
                                                                                 # and it tells you which group each node belongs to

    sizes = np.bincount(labels)                                                  # number of nodes in each component, with bincount i can count how many times there is a number in a list
                                                                                 # for example [3, 1, 1] component 0 has 3 nodes, component 1 has 1, component 2 has 1
    sizes_list = sorted(sizes.tolist(), reverse=True)                            # .tolist() from vect Numpy to a Python list and reverse true is descent order -->  (largest component first)



    print("\nNodes:",n,
          "\nEdges:", n_edges,
          "\nDangling nodes (out-degree 0):", n_dangling,
          "\nNodes with NO incoming links:",n_no_in,
          "\nStrongly connected components (scc):", n_scc,
          "\nsizes:", sizes_list[:5])           # first 5



##################################################
## Function that Build the Adjacency matrix A ####
##################################################
def build_adjacency(edges, n):

    # edges: list of directed edges (i, j), a link from page i to page j, and n: number of nodes
    # Returns the SPARSE adjacency matrix A with A[j, i] = 1 for each edge i -> j.

    # Step 1: keep each edge Only once and ignore self-loops [like (2,2) or (1,1) ]
    clean_edges = set()                 # a set() CANNOT contain the SAME ELEMENT twice
    for edge in edges:
        i = edge[0]                     # source: where the link starts --> i
        j = edge[1]                     # destination: where the link ends/arrives --> j
        if i != j:                      # skip self-loops (page linking to itself)
            clean_edges.add((i, j))     # adding an edge already present does nothing

    # Step 2: SPLIT the edges (without self-loops)
    src = []                            # SOURCE of each edge  -> column index of A
    dst = []                            # DESTINATION of each edge -> row index of A
    for edge in clean_edges:
        i = edge[0]
        j = edge[1]
        src.append(i)
        dst.append(j)

    # Step 3: one "1" for every edge. --> it creates a vector of 1 for every edges, could be every length
    data = np.ones(len(clean_edges))

    # Step 4: csr_matrix build the sparse matrix. Entry (row, column) = (dst, src), so column i holds the out-links of node i.
    # shape=(n, n) --> dimension; data are the values to put in the A matrix;  (dst, src) is a tuple that contains 2 lists
    A = sp.csr_matrix((data, (dst, src)), shape=(n, n))

    return A



###########################
#### Ex of n = 5 nodes ####
###########################

# Directed edge (i, j): a link FROM page i TO page j. (i-->j)
# Direction matters: (0, 2) and (2, 0) are two DIFFERENT edges.
# edges i -> j if a  node  has no outgoing links it is called dangling


edges = [(0, 1), (0, 2), (1, 2), (2, 0), (3, 2), (3, 4)]

n = 5                        # number of nodes

A = np.zeros((n,n))          ## Adiancy matrix nxn --> it describes the graph. --> it says if the link exist or not

for i, j in edges:
    A[j, i] = 1              # read the column means -->  col 0 = [0, 1, 1, 0, 0] means node 0 LINK nodes 1 and 2 : (0, 1), (0, 2) --> out link
                             # read the rows means --> row 0 =  [0, 0, 1, 0, 0] means node 0 RECIVE link frome node 2 : (2, 0) --> in link
                             # A[j, i] = 1  is a convention

print("\n Position of the edges to A: \n",A)

G = google_matrix_dense(A, alpha=0.85)
assert np.allclose(G.sum(axis=0), 1)               # G must be column-stochastic
print("PageRank (reference):", pagerank_eig(G))    # [0.35017836 0.1884167  0.36539702 0.03959089 0.05641702]



##############################
####### Ex:RANK SINK #########
##############################

# Nodes 0, 1, 2 form the "main" part; nodes 3 and 4 form the sink.
# The SINK only links to itself: 3 -> 4 and 4 -> 3. There is one way in: 2 -> 3.

edges_sink = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 3)]
n_sink = 5                                   # number of nodes (not edges)
A_sink = build_adjacency(edges_sink, n_sink)

A = A_sink.toarray()                          # Save A_sink in A ## is a dense copy only for the test
print("\nA_sink as a dense array:\n", A)

out = A.sum(axis=0)
print("\nout:\n",out)

P = transition_matrix(A)
print("\nP:\n",P)



# Consider a surfer WITHOUT teleportation, that is alpha = 1 --> G = 1 * P + 0 * v e^T = P. --> G = P_fixed (NO dangling)

# Start from the uniform distribution: 1/n for each of the n nodes.
x = np.ones(n_sink) / n_sink
print("start:", x, "\n")

# Now apply P repeatedly. x[i] = probability that the surfer is on page i.
for k in range(1, 201):
    x = P @ x                                    # one step of the random surfer
    if k in (1, 3, 10, 50, 199, 200):
        print(k, np.round(x, 4), round(x.sum(), 6))   # the total probability must stay 1



##############################
####### COMMUNITIES #########
##############################

# Community 1: nodes 0, 1, 2. Community 2: nodes 3, 4, 5.
# Inside each community every node links to the other two nodes (dense block).
# Between the 2 communities there is ONLY ONE link in each direction.

edges_comm = [
    (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1),      # community 1: nodes 0, 1, 2
    (3, 4), (3, 5), (4, 3), (4, 5), (5, 3), (5, 4),      # community 2: nodes 3, 4, 5
    (2, 3), (5, 0),                                      # the few links between communities
]

n_comm = 6                                   # number of nodes (not edges)
A_comm = build_adjacency(edges_comm, n_comm)
A = A_comm.toarray()                         # dense copy, only for this small test
print("\nA_comm:\n", A)

out = A.sum(axis=0)                          # out-degrees: links leaving each node, i.e. in how many parts
print("\nout:\n", out)                       # each node splits its PageRank

# Nodes 2 and 5 have out-degree 3 because, besides the 2 links inside their own community, each has one link to the other community: (2, 3) and (5, 0).

# Transition matrix: P[j, i] = 1 / out[i] IF there is an edge i -> j, so each row of P
# contains the coefficients 1/2 or 1/3 that each node passes to the nodes it links.

P = transition_matrix(A)
print("\nP:\n", P, "\n")                            # No out-degree is 0, so there are no dangling nodes: P is already column-stochastic (every column sums to 1).

alpha = 0.85                                          # Damping factor
G = google_matrix_dense(A, alpha=alpha)               # no dangling nodes here, so P_fixed = P

# Surfer WITH teleportation: apply G repeatedly from the uniform distribution
x = np.ones(n_comm) / n_comm
for k in range(1, 201):
    x = G @ x
    if k in (1, 3, 10, 50, 199, 200):
        print(k, np.round(x, 4), round(x.sum(), 6))

# Check against the reference PageRank (dense eigen-decomposition, small tests only)
x_ref = pagerank_eig(G)

print("\neig:      ", np.round(x_ref, 4))
print("iteration:", np.round(x, 4))
print("same result?", np.allclose(x, x_ref))



##############################################
####### REAL GRAPH: Wikipedia 15K ############
##############################################

# Same goal as before (build the sparse adjacency matrix A, now the edges come from a real dataset: graph.json stores pages as TITLES, not as numbers.
# So we need 3 steps:
#   1) load the JSON file (nodes and edges written with titles)
#   2) give every title an integer index (page 0 -> row/column 0 of A, ...)
#   3) turn the edges into (source, destination) numbers and build the sparse matrix A_wiki


## ## ## ## ## ## ## ## ## ## 
# Step 1: load the JSON file #
## ## ## ## ## ## ## ## ## ## 

# graph.json is a dict with two keys: "nodes" (list of {"id": title}) and "edges" (list of {"source": title, "target": title}).
with open("graph.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("Keys:", data.keys())             # dict_keys(['nodes', 'edges'])


nodes = data["nodes"]                    # list of dict with 1 key
edges_json = data["edges"]                    # list of dict with 2 keys

print("\nnodes:", len(nodes))            # Num of nodes --> 1042924
print("edges:", len(edges_json))            # Num of edges --> 5370660
print(nodes[:2])                       # first 2 nodes --> {'id': 'Vuk Branković'}, {'id': 'Family in early modern Scotland'}
print(edges_json[:3])                       # first 3 edges --> [{'source': 'The Loner (TV series)', 'target': '20th Century-Fox Television'},
                                       #                    {'source': 'The Loner (TV series)', 'target': 'Al Checco'},
                                       #                    {'source': 'The Loner (TV series)', 'target': 'Alan Baxter (actor)'}]



## ## ## ## ## ## ## ## ## ## ## ## ## ## 
# Step 2: from titles to integer indices #
## ## ## ## ## ## ## ## ## ## ## ## ## ##
node_index = {}

for node_i in nodes:
    title = node_i["id"]                    # title is stored under the key "id"
    if title not in node_index:             # keep only one title
        node_index[title] = len(node_index)

print("Node index len --> ",len(node_index))                 # 1042924 --> there are 1042924 pages with 1042924 different titles
print("Node index: ",list(node_index.items())[:3])    # first 3 pairs: title -> index
                                                      # [('Vuk Branković', 0), ('Family in early modern Scotland', 1), ('Şağlaser', 2)].
                                                      # the page 'Vuk Branković' is the page n° 0, 'Family in early modern Scotland' is page n° 1
                                                      # we've to do this because we can understand where we can put the pages in the A matrix page 0 --> row 0 etc

## ## ## ## ## ## ## ## ## ## ## ## ## ## ## ## ## ## 
# Step 3: build the sparse adjacency matrix A_wiki #
## ## ## ## ## ## ## ## ## ## ## ## ## ## ## ## ## ## 

edges_int = []                         # edges written as (integer, integer) instead of source,title
                                       # for example:  a = number of 'The Loner (TV series)' and  b = number of '20th Century-Fox Television'

for edge in edges_json:
    i = node_index[edge["source"]]     # num of tha page where the link STARTS
    j = node_index[edge["target"]]     # num of tha page where the link ENDS
    edges_int.append((i, j))

print(len(edges_int),                   # 5370660
      "\n Edges (first 3):",edges_int[:3]) # [(253267, 556137), (253267, 381791), (253267, 552477)]


n = len(node_index)                     # num of pages/nodes


# Now convert the edges that there arc
# e list of numbers into a Numpy array with 2 columns: (source,destination) from source to destination
edges_arr = np.array((edges_int)) # (5370660, 2)

src = edges_arr[:,0]                # where the edge starts and it is the column of matrix A
dst = edges_arr[:,1]                #  where the edge ends and it is the row of matrix A

# Remove self loops like 2-->2 or (2,2)
mk_keep = (src != dst)
src = src[mk_keep]
dst = dst[mk_keep]

# Remember that: Sparse matrix with A[j, i] = 1 for the edge i -> j. we recall sp.csr_matrix
# len(src) is the num og edges and i create a vector 1D of ones in the matrix; rows --> dst and col --> src
# sp.csr_matrix((values, (rows, cols)), shape)
A_wiki = sp.csr_matrix( (np.ones(len(src)) , (dst, src) ) , shape=(n, n))


## now if the position appears 2 times for ex. (0,1) appears 2 times, SciPy sums the values and i get A[1,0] = 2 not 1
## using the slicing I can fix it. Recalling that .data gives --> the array with the stored non-zero values
A_wiki.data[:] = 1.0

print("Shape:", A_wiki.shape,   #(1042924, 1042924)
       "\n Stored entries:", A_wiki.nnz)    #5369897


# I will use the describe(A) to this real graph

describe(A_wiki, "Wikipedia 15K")

# Crawled pages are the nodes with AT LEAST 1 out-link
# A_wiki.sum(axis=0) sum the column and i get the out degree and with np.asarray(...).ravel() --> I get the vector not a matrix
out_deg = np.asarray(A_wiki.sum(axis=0)).ravel()
mk_keep2 = out_deg > 0

# np.where(mk_keep2) gives a tuple with 1 only element for each dim of the array and mk_keep2 is 1D vector
keep = np.where(mk_keep2)[0]            # expected: 15,318 nodes

# it is a subgraph: keep only rows AND columns of the CRAWLED pages like page A --> page B and not viceversa
A_B = A_wiki[keep][:, keep]

describe(A_B, "Wikipedia 15K induced")