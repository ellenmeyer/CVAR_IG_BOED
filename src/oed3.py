#for the bias and variance sections. Some modifications to address the instability of the no reuse estimator when alpha = 0.

import numpy as np
from scipy.stats import multivariate_normal, norm
from scipy.optimize import minimize
from scipy.special import logsumexp

def opt_for_alpha (utilities, alpha, subtract, no_reuse_flag):
    if no_reuse_flag:
        utilities = np.sort(utilities)[:-subtract]
    else: 
        utilities = utilities[:-subtract]
    #define funciton with gamma
    def fxn(gam):
        f = -gam - utilities
        f[f < 0] = 0
        return gam + (1 / (1 - alpha)) * np.sum(f) / utilities.size
    
    #optimize over gamma
    opt = minimize(fxn, -utilities[0])

    sq = opt.fun
    #print(sq)
    #print(opt.x)
    return -sq

def opt_for_alpha_ordered_stats(utilities, alpha, subtract, no_reuse_flag):
    if no_reuse_flag:
        utilities = np.sort(utilities)[:-subtract]
    else: 
        utilities = utilities[:-subtract]
    if alpha == 0:
        return np.average(utilities)
    N = utilities.size
    b = int(np.floor(N*(1-alpha)))
    util_sorted = np.sort(utilities)
    utils_lower_tail = util_sorted[0:b]
    sum_up = np.sum(utils_lower_tail)
    
    frac = (N*(1-alpha) - b) # should be (1-alpha) if N(1-alpha) is not an integer, 0 otherwise. 
    sum_up = sum_up + frac*util_sorted[b] #add a fractional portion of the next ordered sample. 
    sq = sum_up/(b+frac)
    return sq

class Experiment():
    def __init__(self,prior, eval_model, var_noise, seed):
        self.prior = prior
        self.eval_model = eval_model
        self.std_noise = var_noise**0.5
        self.var_noise = var_noise
        master_rng = np.random.default_rng(seed)
        self.seeds = master_rng.integers(0, 2**32, size=3) #one for theta, one for noise, and one for the interior loopings
    
    
    def utils_batched(self, N, d,subtract, batch_size = 128):
        N = N+subtract
        # generate samples from the prior
        theta = self.prior(N, self.seeds[0])
        G = self.eval_model(theta, d)
        y_dim = np.size(G, axis = 1)
        
        
        #generate noise samples
        noise_rng = np.random.default_rng(self.seeds[1])
        epsilon = noise_rng.normal(0,self.std_noise,size = (N, y_dim))
        #print("Epsilon",epsilon)
        
        Y = G + epsilon
        
        log_const = 0.5 * y_dim * np.log(2 * np.pi * self.var_noise)
        
        util = np.empty(N)
        
        #evaluate evidence
        for start in range(0, N, batch_size):
            stop = min(start + batch_size, N)

            Y_batch = Y[start:stop]            # shape (B, y_dim)

            # pairwise differences: (B, N, y_dim)
            diff = Y_batch[:, None, :] - G[None, :, :]

            # squared distances: (B, N)
            sqdist = np.sum(diff**2, axis=2)
            
            del diff

            # log p(y_i | theta_j, d)
            loglikes = -0.5 * sqdist / self.var_noise - log_const

            logsum = logsumexp(loglikes, axis=1)
            log_evidence = logsum - np.log(N)
            weights = np.exp(loglikes - logsum[:,None])
            term1 = np.sum(weights * loglikes, axis=1)

            # utility
            util[start:stop] = term1-log_evidence

        return util
    
    def utils_batched_some_reuse(self, N, M, d, subtract, batch_size =128):
        N = N+subtract
        snd_rng = np.random.default_rng(self.seeds[2])
        snd_seeds = snd_rng.integers(0, 2**32, size=N) #establish seperate seed for N insides
        
        # generate samples from the prior
        theta = self.prior(N, self.seeds[0])
        G = self.eval_model(theta, d)
        y_dim = np.size(G, axis = 1)
        
        
        #generate noise samples
        noise_rng = np.random.default_rng(self.seeds[1])
        epsilon = noise_rng.normal(0,self.std_noise,size = (N, y_dim))
        #print("Epsilon",epsilon)
        
        Y = G + epsilon
        
        log_const = 0.5 * y_dim * np.log(2 * np.pi * self.var_noise)
        
        util = np.empty(N)
        
        #evaluate evidence
        for start in range(0, N, batch_size):
            stop = min(start + batch_size, N)

            Y_batch = Y[start:stop]            # shape (B, y_dim)
            #Y_batch = Y_batch[:,None,:]
            #Y_stack = np.repeat(Y_batch, M, axis=1)
            B = stop-start
            GM=np.empty((B,M, y_dim))
            for i in np.arange(B):
                thetaM = self.prior(M,snd_seeds[start+i])
                GM[i,:,:] = self.eval_model(thetaM,d)
                
            diff = Y_batch[:,None, :] - GM

            # squared distances: (B, N)
            sqdist = np.sum(diff**2, axis=2)
            
            del diff, GM

            # log p(y_i | theta_j, d)
            loglikes = -0.5 * sqdist / self.var_noise - log_const

            logsum = logsumexp(loglikes, axis=1)
            log_evidence = logsum - np.log(M)
            weights = np.exp(loglikes - logsum[:,None])
            term1 = np.sum(weights * loglikes, axis=1)

            # utility
            util[start:stop] = term1-log_evidence

        return util
            
    def utils_batched_no_reuse_RATIO(self, N, M, L, d, subtract, batch_size =128):
        N = N+subtract
        snd_rng = np.random.default_rng(self.seeds[2])
        snd_seeds = snd_rng.integers(0, 2**32, size=N)
        thd_seeds = snd_rng.integers(0, 2**32, size=N) #establish seperate seed for N insides
                    
        # generate samples from the prior
        theta = self.prior(N, self.seeds[0])
        G = self.eval_model(theta, d)
        y_dim = np.size(G, axis = 1)
        
        
        #generate noise samples
        noise_rng = np.random.default_rng(self.seeds[1])
        epsilon = noise_rng.normal(0,self.std_noise,size = (N, y_dim))
        #print("Epsilon",epsilon)
        
        Y = G + epsilon
                    
        log_const = 0.5 * y_dim * np.log(2 * np.pi * self.var_noise)
        
        util = np.empty(N)
        
        #evaluate evidence
        for start in range(0, N, batch_size):
            stop = min(start + batch_size, N)

            Y_batch = Y[start:stop]            # shape (B, y_dim)
            B = stop-start
            GM=np.empty((B,M, y_dim))
            GL=np.empty((B,L, y_dim))
            for i in np.arange(B):
                thetaM = self.prior(M,snd_seeds[start+i])
                GM[i,:,:] = self.eval_model(thetaM,d)
            for i in np.arange(B):
                thetaL = self.prior(L,thd_seeds[start+i])
                GL[i,:,:] = self.eval_model(thetaL,d)
                
            # pairwise differences: (B, M, y_dim)
            #diff = Y_stack - GM
            diffM = Y_batch[:,None, :] - GM
            diffL = Y_batch[:,None, :] - GL

            # squared distances: (B, N)
            sqdistM = np.sum(diffM**2, axis=2)
            sqdistL = np.sum(diffL**2, axis=2)
            
            del diffM, diffL, GM, GL

            # log p(y_i | theta_j, d)
            loglikesM = -0.5 * sqdistM / self.var_noise - log_const
            loglikesL = -0.5 * sqdistL / self.var_noise - log_const
            #print("M", loglikesM)
            #print("L", loglikesL)
            
            logsumL = logsumexp(loglikesL, axis=1) #sum up
            log_evidenceL = logsumL - np.log(L) # this divides by L because there are L samples for evidence
            logsumM = logsumexp(loglikesM, axis=1) #sum up
            log_evidenceM = logsumM - np.log(M) # this divides by L because there are L samples for evidence
            
            weights = np.exp(loglikesM -logsumL[:, None])*(L/M) #this is dividing the likelihood terms by the evidence term. The L/M factor is necessary because we are summing over M
            term1 = np.sum(weights * loglikesM, axis = 1) #this multiplies the weights term by the log likelihood term and sums up. The 1/M factor is already included.
            
            # utility
            #print("hi", np.exp((log_evidenceM-log_evidenceL)))
            util[start:stop] = term1-log_evidenceL*np.exp(log_evidenceM-log_evidenceL)

        return util
    
    def utils_analytical(self, N, d,subtract):
        N = N+subtract
        # generate samples from the prior
        theta = self.prior(N, self.seeds[0])
        G = self.eval_model(theta, d)
        y_dim = np.size(G, axis = 1)
        
        
        #generate noise samples
        noise_rng = np.random.default_rng(self.seeds[1])
        epsilon = noise_rng.normal(0,self.std_noise,size = (N, y_dim))
        #print("Epsilon",epsilon)
        
        Y = G + epsilon
        
        var_prior = 2
        mu_prior = 0
        #a and b parameters 
        var_post = var_prior - (d**2 * var_prior**2)/(d**2 * var_prior + self.var_noise)
        b = d**2 * var_prior / (d**2 * var_prior + self.var_noise) /2
        c = 0.5 * np.log(var_prior/var_post) - d**2 * var_prior / (d**2 * var_prior + self.var_noise) /2
        
        util = b*(Y-d*mu_prior)**2/(d**2*var_prior + self.var_noise) + c

        return util
    
    def SQ(self, alpha, N, d, subtract):
        u = self.utils_batched(N,d, subtract)
        sq = opt_for_alpha(u, alpha, False)
        return sq
    def SQ_some_reuse(self, alpha, N,M, d, subtract):
        u = self.utils_batched_some_reuse(N,M,d, subtract)
        sq = opt_for_alpha(u, alpha, subtract, False)
        return sq
    def SQ_no_reuse(self, alpha, N,M,L, d, subtract):
        u = self.utils_batched_no_reuse_RATIO(N,M,L,d, subtract)
        sq = opt_for_alpha(u, alpha, subtract, True)
        return sq    
    def SQ_analytical(self, alpha, N, d, subtract):
        u = self.utils_analytical(N,d, subtract)
        sq = opt_for_alpha(u, alpha, subtract, False)
        return sq  
    
        
    