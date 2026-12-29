import os
import sys
import time

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)


import numpy as np
import matplotlib.pyplot as plt
from src.comparisons import Experiment
from src.comparisons import opt_for_alpha
from src.modelPrior import GaussianPrior, GaussianModel



#problem set up
m_prior = 0
var_prior = 2
var_noise = 0.5
seed = np.random.randint(0, 10_000_000)
d = 0

myprior = GaussianPrior(m_prior,var_prior)
mymodel = GaussianModel


alpha = .5
N = 100
M = 1000


exp = Experiment(myprior, mymodel, var_noise, seed)
d = 1.5
util = exp.util_post_var(N, M, d)
#print(util.shape)
#print(util[0:100])
sq_post_var = opt_for_alpha(util, alpha)
print(sq_post_var)
sq_post_var2 = exp.SQ_post_variance(alpha, N, M, d)
print(sq_post_var2)





        
     