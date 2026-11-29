from M2_script import build_transition
from scipy import sparse
import numpy as np

def find_probability_distibution(S,d,v,t,a=1):

    x= np.array(v)

    return x

def main():
    S, d, v = build_transition()

    x = find_probability_distibution(S, d, v, 1e-4)
    
    for i in range(10):
        print(x[i])
    


    return 0


main()