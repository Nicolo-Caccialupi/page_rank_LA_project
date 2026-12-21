import numpy as np

def find_probability_distibution(S, d, r=None, t=1e-3, max_i=1e3, a=0.8, x0=None):
    """Return the PageRank distribution of the column-stochastic walk.

    The teleportation vector r may be any probability vector. None means the
    uniform vector 1/n. G is never formed:

        Gx = a S x + a r (d^T x) + (1 - a) r (1^T x)

    Parameters
    - S: column-substochastic matrix. A dangling column is zero.
    - d: dangling mask, 1 where the column of S is zero and 0 otherwise.
    - r: dangling-refill and teleportation distribution. None means uniform 1/n.
    - t: stop when the 1-norm change between successive vectors falls below t.
    - max_i: maximum number of iterations.
    - a: damping factor. Must lie in (0, 1).
    - x0: starting vector. None means start from r.

    Returns
    - x: probability vector, positive and summing to 1.
    - history: 1-norm change between successive vectors, after rescaling to sum 1.
    - n_iter: number of iterations performed.
    """

    if a >= 1 or a <= 0:
        raise ValueError("invalid alfa")

    n = S.shape[0]
    if r is None:
        r = np.full(n, 1.0 / n)
    else:
        r = np.asarray(r, dtype=float)

    if x0 is None:
        x = np.array(r, dtype=float, copy=True)
    else:
        x = np.array(x0, dtype=float, copy=True)

    history = []
    i = 0

    while i < max_i:
        dangling_mass = a * np.dot(d, x) * r
        teleport = (1 - a) * np.sum(x) * r
        # Scale the product, without storing a second copy of S.
        v = a * S.dot(x) + dangling_mass + teleport
        v = v / np.sum(v)

        history.append(np.abs(v - x).sum())
        x = v
        i += 1

        if history[-1] < t:
            if not np.all(x > 0) or not np.allclose(np.sum(x), 1.0):
                raise ValueError("PageRank vector is not a positive probability distribution")
            return x, history, i

    raise ValueError("max iteration number has been reached")
