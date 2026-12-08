import numpy as np

def find_probability_distibution(S,d,r,t=1e-3,max_i=1e3,a=0.8):

    while(a >= 1 or a<=0):
        a= float(input("choose a valid alfa (0<a<1): "))

    x = np.array(r)

    i=0

    #αP = aS + a*v*dᵀ

    aS= a*S

    while(i<max_i):

        aDMx= a * np.dot(d, x) * r

        rce= (1-a)*r.dot(x)

        v = aS.dot(x) + aDMx + np.full(shape=x.shape,fill_value=rce)

        v = v/np.sum(v)

        if np.abs(v-x).sum()<t:
            x = v
            break

        x = v

        i+=1

    if not (np.all(x > 0) and np.allclose(np.sum(x), 1.0) and np.min(x) >= (1 - a) / x.size):
        raise ValueError("PageRank vector is not a positive probability distribution")

    return x

