#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar  1 09:41:28 2026

@author: benavoli
"""

import torch
import itertools
import gpytorch
import numpy as np
from properscoring import crps_ensemble
from sklearn.cluster import KMeans
#import sys,os
#sys.path.append('./prefGPtorchmodels/prefGP_github/')  
from prefGPtorchmodels.choiceGPytorch import PrefGPtorch

from choice_dataset import ChoiceDataset
from stochasticChoiceModel import StochasticChoiceGPtorch



def standard_preference_model(X_trasf_tr,X_trasf_te, CA_tr,RA_tr,CA_te,RA_te, device=torch.device("cpu"), dtype=torch.float32,
                              n_ind=500,dimA=2,   batch_size = 1000,num_iterations=2000,kerneltype="SE",learn_inducing_locations=True,
                              predlatents=False,asclassif=False):
    ###### Run standard preference model with Probit #############
    #this is just for the function 
    CAt = np.vstack(CA_tr)
    RAt = np.vstack(RA_tr)
    
    target = torch.stack((torch.tensor(CAt,device=device), torch.tensor(RAt,device=device))).type(torch.int32).to(device)
    Xtrain = torch.from_numpy(X_trasf_tr).type(dtype).to(device)#.squeeze()
   

    # Set inducing points
    #kmeans = KMeans(n_clusters=n_ind, random_state=42, n_init=10)
    #kmeans.fit(X_trasf_tr)    
    # Get cluster centers as inducing points 
    X_train_tmp = np.unique(X_trasf_tr,axis=0)
    n_ind = np.minimum(n_ind,X_train_tmp.shape[0])
    indx = np.random.choice(X_train_tmp.shape[0], n_ind, replace=False)
    inducing_points = X_train_tmp[indx,:] 
    inducing_points = inducing_points.astype(np.float32)
    inducing_points = torch.from_numpy(inducing_points).type(dtype).to(device)
    inducing_points = inducing_points.reshape(1,n_ind,Xtrain.shape[1])
    X_train_tmp=[]
    print(target.shape, Xtrain.shape ,inducing_points.shape)
        
    
    model = PrefGPtorch(dimA=dimA,num_gp=1,num_choices=target.shape[1],
                          inducing_points=inducing_points,
                          learn_inducing_locations=learn_inducing_locations,
                          use_batches=True,kerneltype=kerneltype,asclassif=asclassif)
    
    # batch learning to deal with the large number of preferences  
    dataset = ChoiceDataset(Xtrain, target[0], target[1])
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, collate_fn=dataset.collate_fn, shuffle=True)
        
    model.optimize_batches(dataloader, device, num_iterations=num_iterations, lr=0.001,jitter=1e-4)   
    loss = model.loss.cpu().detach().numpy()
    
    
    #predictions
    Xtest = torch.from_numpy(X_trasf_te).type(dtype).to(device)
    CA_te = torch.tensor(np.vstack(CA_te)).to(device)
    RA_te =torch.tensor(np.vstack(RA_te)).to(device)
    #log_prob= model.predict_proba(CA_te,RA_te,Xtest,average=False).cpu().numpy()
    
    if asclassif==True:# is classification
        classtrue=(torch.sign(CA_te[:,0]+1e-3)+1)/2
        CA_tep = torch.maximum(CA_te,RA_te)
        RA_tep=CA_tep
    else:#preference
        classtrue=torch.ones(CA_te.shape[0])
        CA_tep= CA_te
        RA_tep= RA_te
     
    CA_tep= CA_te
    RA_tep= RA_te
    log_prob= model.predict_proba(CA_tep,RA_tep,Xtest,average=False).cpu().numpy()
    classtrue = classtrue.cpu().numpy()
    
    Prob1 = np.clip(np.mean(np.exp(log_prob),axis=1),0,1)
    Acc1=(Prob1>0.5)==classtrue

    
    LogProb1 = np.log(Prob1+1e-10)*classtrue+np.log(1-Prob1+1e-10)*(1-classtrue)
    crps1 = crps_ensemble(classtrue, np.exp(log_prob))
    brier1 = (Prob1-classtrue)**2
    if predlatents:
        meanf,varf,lower,upper= model.predict(Xtest,covariance=True)
    else:
        meanf=[]
        varf=[] 
        lower=[] 
        upper=[]
    '''
    meanf,varf,lower,upper= model.predict(Xtest,covariance=True)
    varf=(varf+varf.T)/2

    mc=500
    samplesU=scipyst.multivariate_normal(meanf[:,0], varf+1e-2*np.eye(varf.shape[0])).rvs(mc).T
    
    Acc1=[]
    LogProb1=[]
    for i in range(len(CA_te)):
        diff =samplesU[CA_te[i],:]-samplesU[RA_te[i]]
        prob = 0.5 * (np.tanh(diff * 1.65 / 2) + 1)
        Acc1.append(np.mean(prob)>0.5)
        LogProb1.append(np.mean(np.log(0.5 * (np.tanh(diff * 1.65 / 2) + 1)+1e-3)))
    '''
    del model
    torch.cuda.empty_cache()

    return log_prob, Acc1, Prob1, LogProb1, brier1, crps1, loss, (meanf,varf,lower,upper)


def Stochastic_Choice_DPGP(Xtrain,Xtest, CA_tr,RA_tr, CA_te,RA_te, device=torch.device("cpu"), dtype=torch.float32,num_latents=10,
                           dimA = 2,n_ind=500,batch_size = 1000,map_iter=(3,300),num_iterations=3000,check_transitivty=False,
                           plot_samples=False,kerneltype="SE",learn_inducing_locations=True,
                           predlatents=False):
    torch.cuda.empty_cache()
    dimASCP = dimA
    CAt = np.vstack(CA_tr)
    RAt = np.vstack(RA_tr)
    if CAt.shape[1]<RAt.shape[1]:
        CAt = np.hstack([CAt,-np.ones((CAt.shape[0],RAt.shape[1]-CAt.shape[1]))])
        
    target = torch.stack((torch.tensor(CAt,device=device), torch.tensor(RAt,device=device))).type(torch.int32)

    
    # inducing points
    X_train_tmp = np.unique(Xtrain,axis=0)
    n_ind = np.minimum(n_ind,X_train_tmp.shape[0])
    #indx = np.random.choice(X_train_tmp.shape[0], n_ind, replace=False)
    #inducing_points = X_train_tmp[indx,:] 
    kmeans = KMeans(n_clusters=n_ind, random_state=42, n_init=10)
    kmeans.fit(X_train_tmp)    
    # Get cluster centers as inducing points 
    inducing_points = kmeans.cluster_centers_.astype(np.float32)
    #inducing_points = inducing_points.astype(np.float32)
    inducing_points = torch.from_numpy(inducing_points).to(device)
    inducing_points = inducing_points.reshape(1,n_ind,Xtrain.shape[1]).repeat(num_latents, 1, 1)
    X_train_tmp= []
    
    Xtrain = torch.from_numpy(Xtrain).type(dtype).to(device)
    Xtest = torch.from_numpy(Xtest).type(dtype).to(device)
    
    #batch learning    
    dataset = ChoiceDataset(Xtrain, target[0], target[1])
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, collate_fn=dataset.collate_fn, shuffle=True)
    
    ###RUN MAP for initialising VI ################
    bestloss=np.inf
    bestguess=[]
    for guess in range(map_iter[0]):
        model = StochasticChoiceGPtorch(dimA=dimASCP,num_gp=num_latents,num_choices=target.shape[1],
                              inducing_points=inducing_points,
                              VI_strategy="map",
                              learn_inducing_locations=True, #=learn_inducing_locations,
                              use_batches=True,kerneltype=kerneltype) #,init_f=meanf.T)
        model.optimize_batches(dataloader,device, num_iterations=np.maximum(5,map_iter[1]), lr=0.005,jitter=1e-3)#0.0005
                              # start_omega=1e-2,end_omega=1e-3,jitter=1e-4)
        loss = model.loss.cpu().detach().numpy()
        torch.cuda.empty_cache()
        if bestloss>loss:
            bestloss=loss
            bestguess=[]
            bestguess.append(model)
    model=bestguess[-1]      
    #bestguess=[]

    #initial parameters for VI
    init_f = model.innermodel.variational_strategy.variational_distribution.mean
    init_inducp = model.innermodel.variational_strategy.base_variational_strategy.inducing_points
    init_raw_alphas = model.likelihood.raw_alphas
    # RUN VI
    del model
    del bestguess
    torch.cuda.empty_cache()
    model = StochasticChoiceGPtorch(dimA=dimASCP,num_gp=num_latents,num_choices=target.shape[1],
                          inducing_points=init_inducp,
                          init_raw_alphas = init_raw_alphas,
                          VI_strategy="normal",
                          learn_inducing_locations=learn_inducing_locations,
                          use_batches=True,init_f=init_f) 
    
    
    model.optimize_batches(dataloader,device, num_iterations=np.maximum(5,num_iterations),
                           lr=0.0005,jitter=1e-3) #start_omega=1e-3,end_omega=1e-5,jitter=1e-3)
    loss = model.loss.cpu().detach().numpy()
    
    count_triplets=[]
    count_triplets_te=[]
    if check_transitivty:
        count_triplets=model.check_transitivity(np.vstack(CAt),np.vstack(RAt),Xtrain)
        count_triplets_te=model.check_transitivity(np.vstack(CA_te),np.vstack(RA_te),Xtest)
    
    # alpha of the Dirichlet distribution
    alphas_estimated= model.likelihood.alphas.detach().cpu().numpy()   
    weights = alphas_estimated/np.sum(alphas_estimated)
   
    
    #Predict LogProb
    CA_te = torch.tensor(np.vstack(CA_te)).to(device)
    RA_te =torch.tensor(np.vstack(RA_te)).to(device)
    
    classtrue=torch.ones(CA_te.shape[0])
    CA_tep= CA_te
    RA_tep= RA_te
     
    log_prob= model.predict_proba(CA_tep,RA_tep,Xtest,average=False).cpu().numpy()
    classtrue = classtrue.cpu().numpy()
   
   
  
    
    
    #log_prob= model.predict_proba(CA_te,RA_te,Xtest,average=False).cpu().numpy()
    #predict mean and CI
    if predlatents:
        meanf,varf,lower,upper= model.predict(Xtest,covariance=True)
        meanf,varf,lower,upper = meanf.cpu().numpy(),varf.detach().cpu().numpy(),lower.cpu().numpy(),upper.cpu().numpy()
    else:
        meanf=[]
        varf=[] 
        lower=[] 
        upper=[]
    prob = np.clip(np.mean(np.exp(log_prob),axis=1),0,1)
    Acc=(prob>0.5)==classtrue
    LogProb = np.log(prob+1e-10)*classtrue+np.log(1-prob+1e-10)*(1-classtrue)
    crps = crps_ensemble(classtrue, np.exp(log_prob))
    brier = (prob-classtrue)**2
    
    
    #import pickle
    #pickle.dump([CA_tep,RA_tep,Xtest,classtrue,log_prob],open("log_probabilities_model","wb"))


    '''
    Acc=[]
    LogProb=[log_prob[i] for i in range(len(log_prob))]
    Acc.append(np.exp(LogProb)>0.5) 
    '''
    return log_prob, Acc, prob, LogProb,brier, crps,  count_triplets, count_triplets_te, weights, loss, (meanf,varf,lower,upper)


