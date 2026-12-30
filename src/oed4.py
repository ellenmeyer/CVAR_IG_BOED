#for the bias and variance sections. Some modifications to address the instability of the no reuse estimator.
import numpy as np
from scipy.stats import multivariate_normal, norm
from scipy.optimize import minimize
from scipy.special import logsumexp

def opt_for_alpha(utilities, alpha):
    #define funciton with gamma
    def fxn(gam):
        f = -gam - utilities
        f[f < 0] = 0
        return gam + (1 / (1 - alpha)) * np.sum(f) / utilities.size
    
    #optimize over gamma
    opt = minimize(fxn, -utilities[0])

    sq = opt.fun
    #print(sq)
    return -sq

class Experiment():
    def __init__(self,prior, eval_model, var_noise, seed):
        self.prior = prior
        self.eval_model = eval_model
        self.std_noise = var_noise**0.5
        self.var_noise = var_noise
        master_rng = np.random.default_rng(seed)
        self.seeds = master_rng.integers(0, 2**32, size=3) #one for theta, one for noise, and one for the interior loopings
      
    def EIG_batched(self, N, d,batch_size=256):
        # generate samples from the prior
        theta = self.prior(N, self.seeds[0])
        # evaluate the model
        G = self.eval_model(theta, d)
        y_dim = np.size(G, axis = 1)
        
        #generate noise samples
        noise_rng = np.random.default_rng(self.seeds[1])
        epsilon = noise_rng.normal(0,self.std_noise,size = (N, y_dim))
        
        Y = G + epsilon
        
        # evaluate log likelihood
        log_const = 0.5 * y_dim * np.log(2*np.pi*self.var_noise)
        logpdf = -0.5*np.sum(epsilon**2, axis=1)/self.var_noise - log_const
        
        #evaluate evidence with batching 
        total = 0.0

        for start in range(0, N, batch_size):
            stop = min(start + batch_size, N)

            Y_batch = Y[start:stop]           # (B, y_dim)

            # pairwise differences only for batch
            diff = Y_batch[:, None, :] - G[None, :, :]   # (B, N, y_dim)

            sqdist = np.sum(diff**2, axis=2)             # (B, N)

            loglikes = -0.5 * sqdist / self.var_noise - log_const

            # log evidence = log(mean_j p(y_i | theta_j))
            log_evidence = logsumexp(loglikes, axis=1) - np.log(N)
            #print(log_evidence.shape)

            total += np.sum(logpdf[start:stop] - log_evidence)

        eig = total / N

        return eig
    
    def utils_batched(self, N, d,batch_size = 128):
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
    
    def utils_batched_for_util(self, N, d,batch_size = 128):
        # generate samples from the prior
        theta = self.prior(N, self.seeds[0])
        G = self.eval_model(theta, d)
        y_dim = np.size(G, axis = 1)
        
        #generate noise samples
        noise_rng = np.random.default_rng(self.seeds[1])
        epsilon = noise_rng.normal(0,self.std_noise,size = (N, y_dim))
        #print("Epsilon",epsilon)
        
        Y = G + epsilon
        # generate samples from the prior 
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
            
        return theta, Y, util
    
    def utils_2N_batched(self, N, d,batch_size = 128):
            # generate samples from the prior for outer loop
            theta_outer = self.prior(N, self.seeds[0])
            G_outer = self.eval_model(theta_outer, d)
            y_dim = np.size(G_outer, axis = 1)
            
            # generate samples from the prior for inner loop
            theta_inner = self.prior(N, self.seeds[2])
            G_inner = self.eval_model(theta_inner, d)
            
            
            #generate noise samples
            noise_rng = np.random.default_rng(self.seeds[1])
            epsilon = noise_rng.normal(0,self.std_noise,size = (N, y_dim))
            #print("Epsilon",epsilon)
            
            Y = G_outer + epsilon
            
            log_const = 0.5 * y_dim * np.log(2 * np.pi * self.var_noise)
            
            util = np.empty(N)
            
            #evaluate evidence
            for start in range(0, N, batch_size):
                stop = min(start + batch_size, N)
    
                Y_batch = Y[start:stop]            # shape (B, y_dim)
    
                # pairwise differences: (B, N, y_dim)
                diff = Y_batch[:, None, :] - G_inner[None, :, :]
    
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
    
    def utils_batched_some_reuse(self, N, M, d,batch_size =128):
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
    
    def utils_batched_some_reuse_for_util(self, Y, M, d,batch_size =128):
        N = np.size(Y, axis = 0)
        
        snd_rng = np.random.default_rng(self.seeds[2])
        snd_seeds = snd_rng.integers(0, 2**32, size=N) #establish seperate seed for N insides
        
        # generate samples from the prior
        y_dim = np.size(Y, axis = 1)
        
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
                    
              
    def utils_batched_no_reuse_RATIO(self, N, M, L, d, batch_size =128):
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

    def utils_batched_no_reuse_RATIO_stable(self, N, M, L, d,
                                            batch_size=128, return_log=False,
                                            clip_overflow=False,
                                            drop_overflow=False,
                                            nan_overflow=False):
        """Compute the no-reuse ratio utility without exponentiating large ratios.

        By default, return ``(valid, util)`` arrays in sample order. An
        overflowed utility has ``valid=0`` and ``util=0``; all other entries
        have ``valid=1``. With ``return_log=True``, return ``(sign, logabs)``
        arrays representing each utility as ``sign * exp(logabs)``.
        With ``clip_overflow=True``, return a float array and replace values
        outside float64 range with the largest finite float of the same sign.
        With ``drop_overflow=True``, return a float array with those values
        omitted. With ``nan_overflow=True``, keep their positions as NaN.
        These flags take precedence over ``return_log`` and cannot be combined.
        """
        if sum((clip_overflow, drop_overflow, nan_overflow)) > 1:
            raise ValueError("Choose only one overflow mode")
        inner_rng = np.random.default_rng(self.seeds[2])
        seeds_M = inner_rng.integers(0, 2**32, size=N)
        seeds_L = inner_rng.integers(0, 2**32, size=N)

        theta = self.prior(N, self.seeds[0])
        G = self.eval_model(theta, d)
        y_dim = np.size(G, axis=1)
        epsilon = np.random.default_rng(self.seeds[1]).normal(
            0, self.std_noise, size=(N, y_dim))
        Y = G + epsilon
        log_const = 0.5 * y_dim * np.log(2 * np.pi * self.var_noise)

        sign = np.empty(N, dtype=np.int8)
        logabs = np.empty(N)
        for start in range(0, N, batch_size):
            stop = min(start + batch_size, N)
            B = stop - start
            GM = np.empty((B, M, y_dim))
            GL = np.empty((B, L, y_dim))
            for i in range(B):
                GM[i] = self.eval_model(self.prior(M, seeds_M[start + i]), d)
                GL[i] = self.eval_model(self.prior(L, seeds_L[start + i]), d)

            loglikes_M = (-0.5 / self.var_noise) * np.sum(
                (Y[start:stop, None, :] - GM)**2, axis=2) - log_const
            loglikes_L = (-0.5 / self.var_noise) * np.sum(
                (Y[start:stop, None, :] - GL)**2, axis=2) - log_const
            logsum_M = logsumexp(loglikes_M, axis=1)
            logsum_L = logsumexp(loglikes_L, axis=1)
            log_evidence_M = logsum_M - np.log(M)
            log_evidence_L = logsum_L - np.log(L)
            weights_M = np.exp(loglikes_M - logsum_M[:, None])
            weighted_loglike = np.sum(weights_M * loglikes_M, axis=1)
            delta = weighted_loglike - log_evidence_L

            sign[start:stop] = np.sign(delta).astype(np.int8)
            with np.errstate(divide="ignore"):
                logabs[start:stop] = (log_evidence_M - log_evidence_L
                                      + np.log(np.abs(delta)))

        if np.isnan(logabs).any():
            raise ValueError("Utility log magnitude is NaN")
        largest_float = np.finfo(float).max
        overflow = (sign != 0) & (logabs > np.log(largest_float))
        if return_log and not (clip_overflow or drop_overflow or nan_overflow):
            return sign, logabs
        valid = (~overflow).astype(np.int8)
        util = np.zeros(N)
        within_range = (sign != 0) & ~overflow
        with np.errstate(under="ignore"):
            util[within_range] = sign[within_range] * np.exp(logabs[within_range])
        if drop_overflow:
            return util[~overflow]
        if nan_overflow:
            util[overflow] = np.nan
        elif clip_overflow:
            util[overflow] = sign[overflow] * largest_float
        if clip_overflow or nan_overflow:
            return util
        return valid, util

    def utils_batched_no_reuse_RATIO_stable_for_util(
            self, Y, M, L, d, batch_size=128):
        """Evaluate stable no-reuse utilities for supplied observations Y.

        Return ``(valid, util)`` arrays in Y order. An overflowed utility
        has ``valid=0`` and ``util=0``; all other entries have ``valid=1``.
        """
        Y = np.asarray(Y)
        if Y.ndim != 2:
            raise ValueError("Y must have shape (N, y_dim)")
        N = np.size(Y, axis=0)
        y_dim = np.size(Y, axis=1)

        inner_rng = np.random.default_rng(self.seeds[2])
        seeds_M = inner_rng.integers(0, 2**32, size=N)
        seeds_L = inner_rng.integers(0, 2**32, size=N)
        log_const = 0.5 * y_dim * np.log(2 * np.pi * self.var_noise)

        sign = np.empty(N, dtype=np.int8)
        logabs = np.empty(N)
        for start in range(0, N, batch_size):
            stop = min(start + batch_size, N)
            B = stop - start
            GM = np.empty((B, M, y_dim))
            GL = np.empty((B, L, y_dim))
            for i in range(B):
                GM[i] = self.eval_model(self.prior(M, seeds_M[start + i]), d)
                GL[i] = self.eval_model(self.prior(L, seeds_L[start + i]), d)

            loglikes_M = (-0.5 / self.var_noise) * np.sum(
                (Y[start:stop, None, :] - GM)**2, axis=2) - log_const
            loglikes_L = (-0.5 / self.var_noise) * np.sum(
                (Y[start:stop, None, :] - GL)**2, axis=2) - log_const
            logsum_M = logsumexp(loglikes_M, axis=1)
            logsum_L = logsumexp(loglikes_L, axis=1)
            log_evidence_M = logsum_M - np.log(M)
            log_evidence_L = logsum_L - np.log(L)
            weights_M = np.exp(loglikes_M - logsum_M[:, None])
            weighted_loglike = np.sum(weights_M * loglikes_M, axis=1)
            delta = weighted_loglike - log_evidence_L

            sign[start:stop] = np.sign(delta).astype(np.int8)
            with np.errstate(divide="ignore"):
                logabs[start:stop] = (log_evidence_M - log_evidence_L
                                      + np.log(np.abs(delta)))

        if np.isnan(logabs).any():
            raise ValueError("Utility log magnitude is NaN")
        largest_float = np.finfo(float).max
        overflow = (sign != 0) & (logabs > np.log(largest_float))
        valid = (~overflow).astype(np.int8)
        util = np.zeros(N)
        within_range = (sign != 0) & ~overflow
        with np.errstate(under="ignore"):
            util[within_range] = sign[within_range] * np.exp(logabs[within_range])
        return valid, util
    
    def utils_analytical(self, N, d):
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
    
    def SQ(self, alpha, N, d):
        u = self.utils_batched(N,d)
        sq = opt_for_alpha(u, alpha)
        return sq
    def SQ_2N(self, alpha, N, d):
        u = self.utils_2N_batched(N,d)
        sq = opt_for_alpha(u, alpha)
        return sq
    def SQ_some_reuse(self, alpha, N,M, d):
        u = self.utils_batched_some_reuse(N,M,d)
        sq = opt_for_alpha(u, alpha)
        return sq
    def SQ_no_reuse(self, alpha, N,M,L, d):
        u = self.utils_batched_no_reuse_RATIO(N,M,L,d)
        sq = opt_for_alpha(u, alpha)
        return sq
    def SQ_no_reuse_stable(self, alpha, N,M,L, d):
        valid, u = self.utils_batched_no_reuse_RATIO_stable(N,M,L,d)
        sq = opt_for_alpha(u[valid.astype(bool)], alpha)
        return sq   
    def SQ_analytical(self, alpha, N, d, subtract):
        u = self.utils_analytical(N,d, subtract)
        sq = opt_for_alpha(u, alpha, subtract, False)
        return sq  
     
    
        
    
