#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 19 16:17:33 2026

@author: benavoli
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import gpytorch
from gpytorch.models import ApproximateGP
import torch
import os
import pickle
from typing import Any, Dict
from gpytorch.distributions import MultivariateNormal, Distribution
from gpytorch.likelihoods import _OneDimensionalLikelihood
from gpytorch.constraints import GreaterThan
import torch
from torch import Tensor
import scipy.stats as scipyst
import numpy as np
from torch.distributions import Dirichlet
from gpytorch.priors.horseshoe_prior import HorseshoePrior
from gpytorch.priors import Prior, GammaPrior
from torch.distributions import Dirichlet

# 1. Define the missing DirichletPrior class
class DirichletPrior(Prior):
    def __init__(self, concentration, validate_args=None):
        # Wrap the native PyTorch Dirichlet distribution
        base_dist = Dirichlet(concentration=concentration, validate_args=validate_args)
        super().__init__(batch_shape=base_dist.batch_shape, event_shape=base_dist.event_shape)
        self.base_dist = base_dist

    def log_prob(self, parameter):
        return self.base_dist.log_prob(parameter)

    def sample(self, sample_shape=torch.Size()):
        return self.base_dist.sample(sample_shape)
    

from collections import defaultdict

def find_triplets(pairs,observed=True):
    # Create a set for fast lookup
    pair_set = set(pairs)
    
    triplets = []
    
    # Iterate over all pairs
    for (i, j) in pairs:
        for (k, _) in pairs:
            # Check if (i, j), (j, k), (i, k) are all present
            if i != j and j != k and i != k:  # Ensure unique elements
                if observed==False:
                    if (i, j) in pair_set and (j, k) in pair_set:
                        triplets.append((i, j, k))
                else:
                    if (i, j) in pair_set and (j, k) in pair_set and (i, k) in pair_set:
                        triplets.append((i, j, k))
        
    return triplets





class ChoiceLikelihood(_OneDimensionalLikelihood):
    
    def __init__(self, dim_a: int, num_choices: int, num_gp = 1,  omega=1e-2,
                 use_batches = False, alphas_prior=None,init_raw_alphas=None, *args: Any, **kwargs: Any) -> None:
        
        super().__init__(*args, **kwargs)
        self.dim_a = dim_a
        self.num_gp = num_gp
        self.eps = 1e-6
        self.use_batches = use_batches
        self.num_choices = num_choices
        self.num_comb = len(torch.combinations(torch.ones(dim_a), 2))
        self.omega=torch.tensor(omega, requires_grad=False)
        self.CAr = None
        self.RAr = None
        self.has_analytic_marginal = False
        self.fast_w = False
        if num_choices>500:
            self.fast_w=True
        #if alphas_prior is None:
        #    alphas_prior=HorseshoePrior(1.0) 
        #
        if init_raw_alphas is None:
            init_raw_alphas = torch.linspace(-1.0,-1.1,num_gp)*0.0-5.0
       
        # Unconstrained parameters
        alphas_constraint = GreaterThan(0)
        self.register_parameter(
            name="raw_alphas",
            parameter= torch.nn.Parameter(init_raw_alphas))
        self.register_constraint("raw_alphas", alphas_constraint)

        if alphas_prior is not None:
            self.register_prior("alphas_prior", alphas_prior, lambda m: m.alphas, lambda m, v: m._set_alphas(v))


        #self.raw_d = torch.nn.Parameter(torch.linspace(-1.0,-1.1,num_gp)*0.0)
        self.sdirichlet=torch.tensor(num_choices)
        #self.raw_d =  torch.zeros(num_gp)
        #self.raw_d.requires_grad = False
        #self.raw_d = torch.nn.Parameter(torch.log(torch.hstack([torch.ones(num_gp)/num_gp*0.9, torch.ones(1)*0.1])))
        #self.raw_scale = torch.nn.Parameter(torch.tensor(0.0))
            
    @property
    def alphas(self) -> Tensor:
        return self.raw_alphas_constraint.transform(self.raw_alphas)

    @alphas.setter
    def alphas(self, value: Tensor) -> None:
        self._set_alphas(value)

    def _set_alphas(self, value: Tensor) -> None:
        if not torch.is_tensor(value):
            value = torch.as_tensor(value).to(self.raw_alphas)
        self.initialize(raw_alphas=self.raw_alphas_constraint.inverse_transform(value))
        
    def make_CAr_RAr(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        CA = observations[0]
        RA = observations[1]
        
        CAr = CA        
        RAr = RA
        
        return CAr, RAr
        
    
   
        
    def log_prob_fun(self, function_samples: Tensor, CAr: Tensor, RAr: Tensor, wsamples) -> Tensor:
        
        if function_samples.dim() > 2:
            U = function_samples.transpose(1,2) if self.num_gp == function_samples.shape[2] else function_samples
        else:
            #asser num_gp == 1 ??
            U = function_samples
            U = U.reshape(U.shape[0], 1, U.shape[1])
            
            
        # Make differences non-negative and sum to 1
        #p= torch.exp(self.raw_d)   # d_i >= 0, sum d = 1
        # reverse cumulative sum to enforce monotonicity
        #p = torch.flip(torch.cumsum(torch.flip(d, dims=[0]), dim=0), dims=[0])
 
       # normalize to sum to 1
        #p =
        #p = p / p.sum()
       
        # Cumulative sum from the end
        #p = torch.flip(torch.cumsum(torch.flip(d, dims=[0]), dim=0), dims=[0])
        # Scale so sum(p) < 1
        #scale = torch.sigmoid(self.raw_scale)  # in (0,1)
        #p = d #scale * p
        #print(p)
        p=wsamples.view(wsamples.shape[0],wsamples.shape[1],1)
        deltaU = U[:,:,CAr[:,0]]-U[:,:,RAr].max(dim=-1).values
        deltaU = torch.sigmoid(deltaU/self.omega)
        #deltaU =(torch.clamp(deltaU/0.001, -1, 1)+1)/2
        deltaU = deltaU* p
        #deltaU = deltaU* p.view(1, deltaU.shape[1], 1)
        deltaU= deltaU.sum(dim=1)#+(1-p.sum())
        #print(self.omega)
        #return torch.log(deltaU+p[-1]+self.eps)
        return torch.log(deltaU+self.eps)
    
    '''
    def log_prob_component(self, CAr,RAr,function_samples) -> Tensor:
        
        if function_samples.dim() > 2:
            U = function_samples.transpose(1,2) if self.num_gp == function_samples.shape[2] else function_samples
        else:
            #asser num_gp == 1 ??
            U = function_samples
            U = U.reshape(U.shape[0], 1, U.shape[1])
            
            
        # Make differences non-negative and sum to 1
        #p = torch.exp(self.raw_d)   # d_i >= 0, sum d = 1
        # reverse cumulative sum to enforce monotonicity
        #p = torch.flip(torch.cumsum(torch.flip(d, dims=[0]), dim=0), dims=[0])
 
       # normalize to sum to 1
        #p = p / p.sum()
       
        # Cumulative sum from the end
        #p = torch.flip(torch.cumsum(torch.flip(d, dims=[0]), dim=0), dims=[0])
        # Scale so sum(p) < 1
        #scale = torch.sigmoid(self.raw_scale)  # in (0,1)
        #p = d #scale * p
        #print(p)
        deltaU = U[:,:,CAr[:,0]]-U[:,:,RAr].max(dim=-1).values
        deltaU = deltaU>0
        #deltaU =(torch.clamp(deltaU/0.001, -1, 1)+1)/2
        #deltaU = deltaU* p.view(1, deltaU.shape[1], 1)
        #deltaU = deltaU* p[0:-1].view(1, deltaU.shape[1], 1)
        #deltaU= deltaU.sum(dim=1)#+(1-p.sum())
        #print(self.omega)
        #return torch.log(deltaU+p[-1]+self.eps)
        return deltaU
        
        #return self.loglike_CA(U, CAr)+self.loglike_RA(U, RAr)
    '''    
    def comp_exp(self,CAr,RAr,function_dist,average=True, num_samples = 1000):
        def lambda_fun(function_samples,  wsamples):
            return self.log_prob_fun(function_samples, CAr, RAr, wsamples)

        
         # Adjust based on desired accuracy/variance tradeoff
        function_samples = function_dist.rsample(torch.Size((num_samples,)))
       

        # Define concentration parameters (alpha)
        # Higher values for a dimension make that category more likely
        alpha = self.alphas
        alpha = alpha / (alpha.sum()+1e-12)
        if self.fast_w==False:
            # Initialize the distribution
            dist = Dirichlet(self.sdirichlet*alpha)
            wsamples = dist.rsample([num_samples])            
        else:
            wsamples = alpha.view(1,alpha.shape[0])


        #torch.stack([self.log_prob_fun(fs, self.CAr, self.RAr) for fs in function_samples])
        if average==True:
            log_prob = lambda_fun(function_samples,wsamples).mean(dim=0)
        else:
            log_prob = lambda_fun(function_samples,wsamples)
        #log_prob = log_probs.mean(dim=0)  # Monte Carlo estimate: E[log p(f)]
        
        #self.quadrature.num_locs=40
        #self.quadrature.locations, self.quadrature.weights = self.quadrature._locs_and_weights(40)
        #self.quadrature.locations=self.quadrature.locations.to(function_dist.mean.device)
        #self.quadrature.weights=self.quadrature.weights.to(function_dist.mean.device)
        #log_prob = self.quadrature(lambda_fun, function_dist).mean(dim=0)
        return log_prob
    
    def forward(self, function_samples: Tensor, *args: Any, data: Dict[str, Tensor] = ..., **kwargs: Any) -> Distribution:
        return super().forward(function_samples, *args, data=data, **kwargs)
    
    def expected_log_prob(self, observations: Tensor, function_dist: MultivariateNormal, *args: Any, **kwargs: Any) -> Tensor:
        
        if self.use_batches:
            self.CAr, self.RAr = self.make_CAr_RAr(observations)
        else:
            if self.CAr is None or self.RAr is None:
                self.CAr, self.RAr = self.make_CAr_RAr(observations)
        
        log_prob = self.comp_exp(self.CAr,self.RAr,function_dist)
        
        return log_prob


class MultiChoiceGP(ApproximateGP):
    def __init__(self, num_tasks, inducing_points, VI_strategy="map", learn_inducing_locations=False,init_f=None,num_latents=None,kerneltype="SE"):

        # We have to mark the CholeskyVariationalDistribution as batch
        # so that we learn a variational distribution for each task
        if num_latents==None:
            num_latents=num_tasks
        if VI_strategy=="map":
            variational_distribution = gpytorch.variational.DeltaVariationalDistribution(#CholeskyVariationalDistribution
                inducing_points.size(-2), batch_shape=torch.Size([num_latents])
            )
        else:
            variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(#CholeskyVariationalDistribution
                inducing_points.size(-2), batch_shape=torch.Size([num_latents])
            )
        if len(init_f)!=0:
            #init_f = torch.randn(variational_distribution.variational_mean.shape)*0.01

            with torch.no_grad():
                variational_distribution.variational_mean.copy_(init_f)
    
        variational_strategy = gpytorch.variational.LMCVariationalStrategy( #LMCVariationalStrategy(
            gpytorch.variational.VariationalStrategy(
                self, inducing_points, variational_distribution, 
                learn_inducing_locations=learn_inducing_locations
            ),
            num_tasks=num_tasks,
            num_latents=num_latents,#
            latent_dim=-1
        )
        if len(init_f)!=0:
            variational_strategy.variational_params_initialized.fill_(1)
        super().__init__(variational_strategy)

        # The mean and covariance modules should be marked as batch
        # so we learn a different set of hyperparameters
        self.mean_module = gpytorch.means.ZeroMean(batch_shape=torch.Size([num_latents]))
        #self.covar_module = gpytorch.kernels.ScaleKernel(
        #    gpytorch.kernels.RBFKernel(ard_num_dims=inducing_points.shape[-1],batch_shape=torch.Size([num_tasks])),
        #    batch_shape=torch.Size([num_tasks])
        #)
        #self.covar_module.base_kernel.lengthscale= self.covar_module.base_kernel.lengthscale/6.0
        if kerneltype=="SE":
            #self.covar_module = gpytorch.kernels.RBFKernel(ard_num_dims=inducing_points.shape[-1],batch_shape=torch.Size([num_latents]))
            self.covar_module =  gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.RBFKernel(ard_num_dims=inducing_points.shape[-1],batch_shape=torch.Size([num_latents])),
                batch_shape=torch.Size([num_latents]))
        elif kerneltype=="Linear":
            self.covar_module = gpytorch.kernels.LinearKernel(ard_num_dims=inducing_points.shape[-1],batch_shape=torch.Size([num_latents]))
        elif kerneltype=="SE_Linear":
                #self.covar_module = gpytorch.kernels.RBFKernel(ard_num_dims=inducing_points.shape[-1],batch_shape=torch.Size([num_latents]))
                self.covar_module =  gpytorch.kernels.ScaleKernel(
                    gpytorch.kernels.RBFKernel(ard_num_dims=inducing_points.shape[-1],batch_shape=torch.Size([num_latents])),
                    batch_shape=torch.Size([num_latents]))+gpytorch.kernels.LinearKernel(ard_num_dims=inducing_points.shape[-1],batch_shape=torch.Size([num_latents]))
        #base_kernel =  gpytorch.kernels.RBFKernel(ard_num_dims=inducing_points.shape[-1])
        #base_kernel.lengthscale= base_kernel.lengthscale/6.0
        #self.covar_module = gpytorch.kernels.MultitaskKernel(
        #   base_kernel,  # Shared RBF kernel
        #    num_tasks=num_tasks  # Number of tasks (outputs)
        #)
        #self.mean_module = gpytorch.means.MultitaskMean(
        #    gpytorch.means.ZeroMean(), num_tasks=2
        #)
        #self.covar_module.lengthscale= self.covar_module.lengthscale/10.0
     
        
    def forward(self, x):
        # The forward function should be written as if we were dealing with each output
        # dimension in batch
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
    

class AbstractPrefGPtorch:

    def __init(self,num_gp,inducing_points, learn_inducing_locations=False, use_batches=False):
        # dimA, num_gp, num_choices, inducing_points, learn_inducing_locations=False, use_batches=False
        # num_gp, num_pref, inducing_points, learn_inducing_locations=False, use_batches=False
        self.num_gp = num_gp
        self.inducing_points = inducing_points
        self.learn_inducing_locations = learn_inducing_locations
        self.use_batches = use_batches
        self.device = 'cpu'
        self.num_target = None

        self.innermodel = None
        self.likelihood = None

    
    def optimize(self, x_train, observations, device, num_iterations=1000, lr=0.01,start_omega=1.0,end_omega=1.0):
        self.innermodel.train().to(device)
        self.likelihood.train().to(device)
        
        # Use the adam optimizer
        optimizer = torch.optim.Adam([
            {'params':self.innermodel.parameters()},
            {'params':self.likelihood.parameters()},
             ],lr=lr)
        # "Loss" for GPs - the marginal log likelihood
        # num_data refers to the number of training datapoints
        mll = gpytorch.mlls.VariationalELBO(self.likelihood, self.innermodel, self.num_target)
        

        
        for i in range(num_iterations):
            omega_value = self.linear_scheduler(i, start_omega, end_omega, num_iterations)
            #with gpytorch.settings.num_likelihood_samples(40):
            optimizer.zero_grad()
            self.likelihood.omega = omega_value
            output = self.innermodel(x_train)

            loss = -mll(output, observations)
            loss.backward()
            
            print(f'Iter {i+1}/{num_iterations} - Loss: {loss}')
            
            optimizer.step()
        self.loss=loss
        # Define the lambda function for a linear schedule on epsilon
    def linear_scheduler(self,epoch, start_value, end_value, num_epochs,perc=0.25):
        """Linear scheduler for epsilon."""
        div = int(perc*num_epochs)
        d = (start_value/end_value)**(perc)
        #esp = torch.remainder(torch.tensor(epoch),torch.tensor(div))
        #if esp==0:
        den=(d**int(epoch/div))
        return start_value /den

    def optimize_batches(self, dataloader, device, num_iterations=1000, lr=0.01,start_omega=1.0,end_omega=1.0,jitter=1e-6):
        self.innermodel.train().to(device)
        self.likelihood.train().to(device)
        
        # Use the adam optimizer
        #for name, param,_ in self.innermodel.parameters():
        #    print(f"Parameter name: {name}, Shape: {param.shape}, Value: {param.data}")
        optimizer = torch.optim.Adam([
            {'params':self.innermodel.parameters()},
            {'params':self.likelihood.parameters()},
             ],lr=lr)
        
        # "Loss" for GPs - the marginal log likelihood
        # num_data refers to the number of training datapoints
        mll = gpytorch.mlls.VariationalELBO(self.likelihood, self.innermodel, self.num_target)
        

        
        # Define scheduler parameters
        with gpytorch.settings.cholesky_jitter(jitter), gpytorch.settings.cholesky_max_tries(7):
            for i in range(num_iterations):
                step_loss = 0
                omega_value = self.linear_scheduler(i, start_omega, end_omega, num_iterations)
                #print(omega_value)
                for data, target in dataloader:
                    #with gpytorch.settings.num_likelihood_samples(40):
                    optimizer.zero_grad()
                    self.likelihood.omega = torch.tensor(omega_value).to(device)
                    # Get predictive output
                    output = self.innermodel(data)
                    # Calc loss and backprop gradients
                    loss = -mll(output, target)
                    loss.backward()
                    step_loss += loss
                    optimizer.step()
            
                print(f'Iter {i+1}/{num_iterations} - Loss: {step_loss/len(dataloader)}')
            self.loss=loss
    
    def predict(self, x_pred,covariance=True,jitter=1e-4):
        self.innermodel.eval()
        self.likelihood.eval()
        
        with gpytorch.settings.cholesky_jitter(jitter), gpytorch.settings.cholesky_max_tries(5), torch.no_grad():
            y_preds = self.innermodel(x_pred)
            lower, upper = y_preds.confidence_region()
        if covariance:    
            return y_preds.mean, y_preds.covariance_matrix, lower, upper
        else:
            return y_preds.mean, y_preds.variance, lower, upper
    def predict_proba(self,CAtest,RAtest,x_pred,num_samples=1000,average=True,jitter=1e-4):
        self.innermodel.eval()
        self.likelihood.eval()
        with gpytorch.settings.cholesky_jitter(jitter), gpytorch.settings.cholesky_max_tries(5), torch.no_grad():
            y_preds = self.innermodel(x_pred)
            LP=[]
            LP = self.likelihood.comp_exp(CAtest,RAtest,y_preds,num_samples=num_samples, average=average).T
            '''
            for i in range(len(CAtest)):
                CA=CAtest[[i]]
                RA=RAtest[[i]]
    
                log_prob = self.likelihood.comp_exp(CA,RA,y_preds,num_samples=num_samples, average=average).cpu().numpy()
                LP.append(log_prob)
                '''
        return LP
    

    def compare_utilities(self,CAtest,RAtest,x_pred,mc=300,jitter=1e-4):
        self.innermodel.eval()
        self.likelihood.eval()
        
    
        with gpytorch.settings.cholesky_jitter(jitter), gpytorch.settings.cholesky_max_tries(5), torch.no_grad():
            y_preds = self.innermodel(x_pred)
            function_samples = y_preds.rsample(torch.Size((mc,)))
            log_prob = self.likelihood.log_prob_component(CAtest,RAtest,function_samples).cpu().numpy()
            Mat = {}
            for i in range(y_preds.mean.shape[-1]):
                for j in range(i,y_preds.mean.shape[-1]):
                    Mat[i,j] =[]
            for i in range(y_preds.mean.shape[-1]):
                for j in range(i,y_preds.mean.shape[-1]):
                    for k in range(mc):
                        kend = scipyst.kendalltau(log_prob[k,i,:],log_prob[k,j,:]).statistic
                        Mat[i,j].append(kend)
                        
           
            return Mat
    def check_transitivity(self,CA,RA,X, alpha=0.95,eps=1e-5,mc=1000,observed=False):

        pairs=np.hstack([np.vstack(CA),np.vstack(RA)])
        inds = np.arange(pairs.shape[0]) #np.where(probs>0.5)[0]
        pairs=[tuple(pairs[i].tolist()) for i in inds]
        triplets = find_triplets(pairs,observed=observed)
        if len(triplets)>0:
            triplets =np.unique(np.vstack(triplets),axis=0).tolist()
            res = []
            for t in triplets:
                CAt=[t[0],t[1],t[0]]
                RAt=[t[1],t[2],t[2]]
                log_probt= self.predict_proba(np.vstack(CAt),np.vstack(RAt),X,average=False)
                log_probt = np.hstack(log_probt).T
                    
                    
                ind = np.where(np.min(log_probt[0:2,:],axis=0)>np.log(1/2))[0]
                if len(ind)>0:
                    vec = log_probt[2,ind]-np.min(log_probt[0:2][:,ind],axis=0)+eps
                    res.append(1-np.sum(vec<0)/log_probt.shape[1])
                else:
                    res.append(1)
    
                        
            return res
        else:
            return []
            
            
    def _load(self, location):

        with open(location+"/param_dict.pkl", 'rb') as handle:
            self.params_dict = pickle.load(handle)

    def _save(self, location):
        if not os.path.exists(location):
            print("Creating directory: "+location)
            os.mkdir(location)
        else:
            print("Directory "+location+" already exists. Overwriting the files.")

        # write the params dict to pickle
        with open(location+"/param_dict.pkl", 'wb') as handle:
            pickle.dump(self.params_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def save(self, location):

        self._save(location)

        # inner model state dict to save
        state_dict_to_save = self.innermodel.state_dict()

        # write inducing points to a pickle file
        with open(location+"/ind_pts.pkl", 'wb') as handle:
            pickle.dump(state_dict_to_save['variational_strategy.base_variational_strategy.inducing_points'], handle, protocol=pickle.HIGHEST_PROTOCOL)

        # Save gpytorch model
        torch.save(state_dict_to_save,location+"/gpytorch_model.pth")

    

class StochasticChoiceGPtorch(AbstractPrefGPtorch):
    
    def __init__(self, dimA, num_gp, num_choices, inducing_points,  VI_strategy="warmup",learn_inducing_locations=False, 
                 use_batches=False,init_f=[],init_raw_alphas=None, num_latents=None,kerneltype="SE"):

        self.num_gp = num_gp
        self.num_target = num_choices
        self.learn_inducing_locations = learn_inducing_locations
        self.use_batches = use_batches
        self.dimA = dimA
        self.loss=[]
        self.params_dict = {
            "num_gp": self.num_gp,
            "dimA": self.dimA,
            "learn_inducing_locations": self.learn_inducing_locations,
            "use_batches": self.use_batches,
            "num_target": self.num_target
        }  
        self.kerneltype = kerneltype
        self.innermodel = MultiChoiceGP(num_tasks=self.num_gp, inducing_points=inducing_points, VI_strategy=VI_strategy,
                                        learn_inducing_locations=self.learn_inducing_locations,init_f=init_f,num_latents=num_latents,
                                        kerneltype=kerneltype)
        self.likelihood = ChoiceLikelihood(dim_a=dimA, num_choices=self.num_target, num_gp=self.num_gp,
                                           use_batches=self.use_batches,init_raw_alphas=init_raw_alphas,
                                           #alphas_prior= GammaPrior(concentration=0.1, rate=1.0)
                                           )

                                           

    

    def load(self, location):

        # Load and initialize parameters
        self._load(location)

        self.learn_inducing_locations = self.params_dict['learn_inducing_locations']
        self.num_gp = self.params_dict['num_gp']
        self.dimA = self.params_dict['dimA']
        self.num_target = self.params_dict['num_target']
        self.use_batches = self.params_dict['use_batches']


        # Load and initialize inducing points
        with open(location+"/ind_pts.pkl", 'rb') as handle:
            inducing_points = pickle.load(handle)

            
        self.innermodel = MultiChoiceGP(num_tasks=self.num_gp, inducing_points=inducing_points, 
                                        learn_inducing_locations=self.learn_inducing_locations)
        self.likelihood = ChoiceLikelihood(dim_a=self.dimA, num_choices=self.num_target, 
                                           num_gp=self.num_gp, use_batches=self.use_batches)

        
        state_dict = torch.load(location+"/gpytorch_model.pth")
        self.innermodel.load_state_dict(state_dict)
  
   
  