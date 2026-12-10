# Build A_wiki (full graph) and A_B (induced subgraph on the crawled pages) from graph.json
# without loading the whole JSON in memory: the file is read line by line (the VM has only 3 GB of RAM)
import json, sys, time
import numpy as np, scipy.sparse as sp
from array import array

# usage: python build_graph.py graph.json out_dir [suffix]
#   writes out_dir/A_wiki<suffix>.npz (full graph) and out_dir/A_B<suffix>.npz (subgraph of the crawled pages)
path, out_dir = sys.argv[1], sys.argv[2]
suffix = sys.argv[3] if len(sys.argv) > 3 else ""
t0 = time.time()

def value(line):
    # line looks like:   "id": "Title",   -> decode the JSON string after the first colon
    raw = line.split(":", 1)[1].strip().rstrip(",")
    return json.loads(raw) if "\\" in raw else raw[1:-1]       # fast path when there are no escapes

node_index = {}
src, dst = array("i"), array("i")
section, last_source = None, None

with open(path, "r", encoding="utf-8") as f:
    for line in f:
        s = line.strip()
        if s.startswith('"nodes"'):
            section = "nodes"
        elif s.startswith('"edges"'):
            section = "edges"
            print("nodes read:", len(node_index), f"({time.time()-t0:.0f}s)", flush=True)
        elif section == "nodes" and s.startswith('"id"'):
            title = value(s)
            if title not in node_index:
                node_index[title] = len(node_index)
        elif section == "edges" and s.startswith('"source"'):
            last_source = node_index[value(s)]
        elif section == "edges" and s.startswith('"target"'):
            src.append(last_source)
            dst.append(node_index[value(s)])

n = len(node_index)
src, dst = np.frombuffer(src, dtype=np.int32), np.frombuffer(dst, dtype=np.int32)
print("nodes:", n, "| raw edges:", len(src), f"({time.time()-t0:.0f}s)", flush=True)

keep = src != dst                                            # drop self-loops
A_wiki = sp.csr_matrix((np.ones(keep.sum()), (dst[keep], src[keep])), shape=(n, n))
A_wiki.data[:] = 1.0                                         # duplicates were summed: reset to 1
print("A_wiki:", A_wiki.shape, "stored entries:", A_wiki.nnz, flush=True)

out_deg = np.asarray(A_wiki.sum(axis=0)).ravel()
crawled = np.where(out_deg > 0)[0]                           # pages with at least one out-link
A_B = A_wiki[crawled][:, crawled]
print("A_B:", A_B.shape, "stored entries:", A_B.nnz, flush=True)

sp.save_npz(f"{out_dir}/A_wiki{suffix}.npz", A_wiki)
sp.save_npz(f"{out_dir}/A_B{suffix}.npz", A_B)
print("saved in", out_dir, f"({time.time()-t0:.0f}s)", flush=True)
