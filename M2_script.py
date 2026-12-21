# Preprocessing Data
import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import numpy as np
from scipy import sparse
from pathlib import Path


def build_transition():
    """Build the Wikipedia link graph from the CSV files and keep it in memory.

    A is the 0/1 adjacency, with A[j, i] = 1 for a link i -> j. Self-loops are
    kept: they are links in the CSV. S is the same graph with each column
    divided by its out-degree. A dangling column of S is zero. dangling marks
    those columns, and v is the uniform vector 1/n.
    The column-stochastic matrix P = S + v d^T is not assembled.
    Nothing is written to disk.
    """
    data_dir = Path("raw_data")
    data_dir.mkdir(parents=True, exist_ok=True)

    pages_path = data_dir / "pages_export.csv"
    links_path = data_dir / "links_export.csv"

    if not pages_path.exists():
        pages = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "kutayahin/wikipedia-link-graph-100k",
            "pages_export.csv",
        )
        pages.to_csv(pages_path, index=False)

    if not links_path.exists():
        links = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "kutayahin/wikipedia-link-graph-100k",
            "links_export.csv",
        )
        links.to_csv(links_path, index=False)

    pages = pd.read_csv(pages_path, usecols=["title"])
    if pages["title"].duplicated().any():
        raise ValueError("pages_export.csv contains duplicate titles")

    n = len(pages)
    page_index = pd.Series(np.arange(n, dtype=np.int32), index=pages["title"].to_numpy())

    source_parts = []
    target_parts = []
    total_links = 0
    valid_links = 0
    unmatched_source = 0
    unmatched_target = 0

    reader = pd.read_csv(
        links_path,
        usecols=["source_title", "target_title"],
        chunksize=100000,
    )

    for i, chunk in enumerate(reader, start=1):
        source_idx = chunk["source_title"].map(page_index)
        target_idx = chunk["target_title"].map(page_index)
        unmatched_source += int(source_idx.isna().sum())
        unmatched_target += int(target_idx.isna().sum())
        valid = source_idx.notna() & target_idx.notna()

        source = source_idx[valid].to_numpy(dtype=np.int32)
        target = target_idx[valid].to_numpy(dtype=np.int32)

        if len(source) > 0:
            source_parts.append(source)
            target_parts.append(target)

        total_links += len(chunk)
        valid_links += len(source)

        if i == 1 or i % 10 == 0:
            print(f"Chunk {i} total={total_links:,} valid={valid_links:,}")

    print("Total rows processed:", total_links)
    print("Valid link records:", valid_links)
    print("Unmatched source titles:", unmatched_source)
    print("Unmatched target titles:", unmatched_target)

    source_all = np.concatenate(source_parts)
    target_all = np.concatenate(target_parts)
    data = np.ones(len(source_all), dtype=np.int32)

    A = sparse.csr_matrix((data, (target_all, source_all)), shape=(n, n))
    A.sum_duplicates()
    A.data[:] = 1
    A.eliminate_zeros()

    print("Matrix shape:", A.shape)
    print("Unique internal edges:", A.nnz)
    print("Self-loops kept:", int(np.count_nonzero(A.diagonal())))

    out_degree = np.asarray(A.sum(axis=0)).ravel()
    dangling = out_degree == 0

    print("Number of nodes:", n)
    print("Total edges:", int(out_degree.sum()))
    print("Average out-degree:", out_degree.mean())
    print("Maximum out-degree:", int(out_degree.max()))
    print("Dangling nodes:", int(dangling.sum()))
    print("Dangling ratio:", dangling.mean())

    inv_degree = np.zeros(n, dtype=np.float64)
    np.divide(1.0, out_degree, out=inv_degree, where=(out_degree != 0))

    # S has the link probabilities. Dangling columns stay zero.
    S = A @ sparse.diags(inv_degree, format="csr")
    v = np.full(n, 1.0 / n)

    # Column sums of the corrected P = S + v d^T, without forming P.
    col_sums_P = np.asarray(S.sum(axis=0)).ravel() + dangling.astype(np.float64)
    print("All columns of P sum to 1:", np.allclose(col_sums_P, 1.0))
    print("Maximum column-sum error:", np.max(np.abs(col_sums_P - 1.0)))

    x = np.full(n, 1.0 / n)
    y = S @ x + x[dangling].sum() * v
    print("Input probability sum:", x.sum())
    print("Output probability sum:", y.sum())
    print("Minimum output value:", y.min())

    return A, S, dangling, v
