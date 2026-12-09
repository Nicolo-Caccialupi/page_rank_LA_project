import numpy as np

def find_probability_distibution(S,d,r,t=1e-3,max_i=1e3,a=0.8):
    """Return the PageRank distribution of the column-stochastic walk.

    Parameters
    - S: column-substochastic matrix. A dangling column is zero.
    - d: dangling mask, 1 where the column of S is zero and 0 otherwise.
    - r: uniform vector 1/n. Refills dangling columns and is the teleportation distribution.
    - t: stop when the 1-norm change between successive vectors falls below t.
    - max_i: maximum number of iterations.
    - a: damping factor. Must lie in (0, 1).

    Returns
    - x: probability vector, positive and summing to 1. Each step applies
      x <- a S x + a r (d^T x) + (1-a) r without forming the dense Google matrix,
      then rescales x to sum to 1.
    """

    if a >= 1 or a<=0:
        raise ValueError("invalid alfa")

    x = np.array(r)

    i=0

    #αP = aS + a*v*dᵀ

    aS= a*S

    while(i<max_i):

        aDMx= a * np.dot(d, x) * r

        rce= (1-a)*r.dot(x)

        v = aS.dot(x) + aDMx + rce

        v = v/np.sum(v)

        if np.abs(v-x).sum()<t:

            x = v

            if not np.all(x > 0) and np.allclose(np.sum(x), 1.0):
                raise ValueError("PageRank vector is not a positive probability distribution")
            
            return x

        x = v

        i+=1

    raise ValueError("max iteration number has been reached")


