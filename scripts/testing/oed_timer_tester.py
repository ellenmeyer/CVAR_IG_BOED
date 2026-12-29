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
from src.oed4 import Experiment
from src.oed4 import opt_for_alpha
from src.modelPrior import GaussianModel, GaussianPrior
from src.analyticals import analyticalEIG, analyticalSQ



#problem set up
m_prior = 0
var_prior = 2
var_noise = 0.5
seed = np.random.randint(0, 10_000_000)
d = 3

alpha = 0
num_samples = 10000

myprior = GaussianPrior(m_prior,var_prior)
mymodel = GaussianModel


exp = Experiment(myprior, mymodel, var_noise, seed, True)
# t1 = time.time()
# SQ_no_reuse = exp.SQ_no_reuse(alpha, num_samples, num_samples, num_samples,d)
# t2 = time.time()
# SQ_no_reuse2 = exp.SQ_no_reuse2(alpha, num_samples, num_samples, num_samples,d)
# t2half = time.time()
# SQ_some_reuse = exp.SQ_some_reuse(alpha, num_samples,num_samples,d)
# t3 = time.time()
# SQ_all_reuse = exp.SQ(alpha, num_samples,d)
# t4 = time.time()
# SQ_analytic = analyticalSQ(alpha, d, var_prior,var_noise)
# t5 = time.time()

# print("Analyical Solution: ", SQ_analytic, " Execution time: ", t5-t4, "seconds.")
# print("SQ no reuse: ", SQ_no_reuse, " Execution time: ", t2-t1, "seconds.")
# print("SQ no reuse2: ", SQ_no_reuse2, " Execution time: ", t2half-t2, "seconds.")
# print("SQ some reuse: ", SQ_some_reuse, " Execution time: ", t3-t2half, "seconds.")
# print("SQ all reuse: ", SQ_all_reuse, " Execution time: ", t4-t3, "seconds.")



y1, util_reuse = exp.utils_batched(num_samples, d)
y2, util_2N_reuse = exp.utils_2N_batched(num_samples, d)
y3,util_some_reuse = exp.utils_batched_some_reuse(num_samples, num_samples, d)
y4, util_no_reuse = exp.utils_batched_no_reuse_RATIO(num_samples, num_samples, num_samples, d)
y5, util_a = exp.utils_analytical(num_samples, d)
y6, util_no_reuse_stable = exp.utils_batched_no_reuse_RATIO_stable(num_samples, num_samples, num_samples, d, drop_overflow=True)

# print("Full Reuse:", opt_for_alpha(util_reuse, 0))
# print("Full 2N Reuse:", opt_for_alpha(util_2N_reuse, 0))
# print("Some Reuse:", opt_for_alpha(util_some_reuse, 0))
# print("No Reuse:", opt_for_alpha(util_no_reuse, 0))
# print("No Reuse Stable:", opt_for_alpha(util_no_reuse_stable, 0))
# print(analyticalEIG(d,var_prior, var_noise))

print(y1, y2, y3, y4, y5, y6)

        
     