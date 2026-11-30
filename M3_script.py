from M2_script import build_transition
from scipy import sparse as sp
import numpy as np

def find_probability_distibution(S,d,r,t=1e-3,max_i=1e3,a=0.9):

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

    return x

def main():
    S, d, v = build_transition()

    x = find_probability_distibution(S, d, v, 1e-4)

    res = np.argsort(x)[::-1]
    
    for i in range(10):
        print("index: ",res[i],"\nprobability: ",x[res[i]]*100," %")

    print(np.sum(x))

    return 0


main()