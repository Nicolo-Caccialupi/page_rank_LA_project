import numpy as np

def find_probability_distibution(S, d, r=None, t=1e-3, max_i=1e3, a=0.8, x0=None):
    """Return the PageRank distribution of the column-stochastic walk.

    The teleportation vector r may be any probability vector. None means the
    uniform vector 1/n. G is never formed:

        next_x = a S x + a r (d^T x) + (1 - a) r

    The residual of the current x is next_x - x. The iteration stops when the
    2-norm of that residual is at most tau2 = (1 - a) * t / sqrt(n). Here t is
    the requested bound on the 1-norm error.

    Parameters
    - S: column-substochastic matrix. A dangling column is zero.
    - d: dangling mask, 1 where the column of S is zero and 0 otherwise.
    - r: dangling-refill and teleportation distribution. None means uniform 1/n.
    - t: requested bound on the 1-norm error. Default 1e-3.
    - max_i: maximum number of iterations.
    - a: damping factor. Must lie in (0, 1).
    - x0: starting vector. None means start from r.

    Returns
    - x: the vector whose residual passed the stop, positive and summing to 1.
    - history: 2-norm residual of each iteration.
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

    tau2 = (1 - a) * t / np.sqrt(n)

    history = []
    i = 0

    while i < max_i:
        dangling_mass = a * np.dot(d, x) * r
        teleport = (1 - a) * r
        # Scale the product, without storing a second copy of S.
        next_x = a * S.dot(x) + dangling_mass + teleport

        residual = next_x - x
        history.append(np.linalg.norm(residual))
        i += 1

        if history[-1] <= tau2:
            if not np.all(x > 0) or not np.allclose(np.sum(x), 1.0):
                raise ValueError("PageRank vector is not a positive probability distribution")
            return x, history, i

        x = next_x

    raise ValueError("max iteration number has been reached")
