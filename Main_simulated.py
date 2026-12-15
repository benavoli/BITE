#!/usr/bin/env python3
# -*- coding: utf-8 -*-

    
import os
from scipy.io import arff
import sklearn
from sklearn.utils import shuffle
import numpy as np
import scipy.stats as scpt
from numpy.random import default_rng
import torch
import scipy.stats as scipyst
import pandas as pd
#from pymoo.problems import get_problem
from sklearn.preprocessing import StandardScaler
from utilities import make_wide
import pickle
from runGPmodels import runGPmodels
#from paretoset import paretoset

torch.set_default_dtype(torch.float32)
dtype=torch.float32
device = torch.device("cuda")

# if true, then it also runs SkewGP
runR = False
runGPprobit=False
# choose dataset
#For 2D
name_experiment = "exp2" #options: "vehicle2d" #"jura2d"# "slump2" 'exp2' "AM_d2" 
#For £D
#name_experiment =  #options: "vehicle3d" #"jura3d"# "slump3" "AM_d3" 


scenario = "2a"

if scenario =="1":
    typel="standard_probit"
    repeatobs=1 #
elif scenario =="2a":
    typel="multinomial"
    repeatobs=1 #each preference is sampled 1 repeat times
elif scenario =="2b":
    typel="multinomial"
    repeatobs=3 #each preference is sampled 1 repeat times
elif scenario =="2c":
    typel="multinomial"
    repeatobs=3 #each preference is sampled 1 repeat times
elif scenario =="3":
    typel="dirichlet"
    repeatobs=3 #each preference is sampled 1 repeat times
elif scenario =="4":
    typel="dirichlet_chebyshev"
    repeatobs=3 #each preference is sampled 1 repeat times
    
# choose distribution for noise in the preferences
#typel="standard_probit" #options: "multinomial" #"standard_probit"  #"dirichlet_chebyshev" #"dirichlet" 





seed=1
dimA=2 #dimension of choice set
trainsize=0.8 # 80%
mcruns=10 # number of mcruns

npref  =  30000
 


if  name_experiment=="vehicle2d":
    df = pd.read_csv('mtr-datasets/Vehicle.csv',header=None)
    df=df.dropna(axis=0)
    latent_dim=3
    df =shuffle(df)
    #df.iloc[:,13:16]=-df.iloc[:,13:16]
    x = df.iloc[0:100,0:5].values
    f_true = df.iloc[0:100,5:7].values

elif  name_experiment=="vehicle3d":
    df = pd.read_csv('mtr-datasets/Vehicle.csv',header=None)
    df=df.dropna(axis=0)
    latent_dim=3
    df =shuffle(df)
    #df.iloc[:,13:16]=-df.iloc[:,13:16]
    x = df.iloc[0:100,0:5].values
    f_true = df.iloc[0:100,5:8].values

    
elif name_experiment =="slump2":
    
    data = arff.loadarff('mtr-datasets/slump.arff')
    df = pd.DataFrame(data[0])
    latent_dim=2
    df =shuffle(df)
    x = df.iloc[0:,[0,1,2,3,4,5,6]].values
    f_true = df.iloc[0:,[7,9]].values
elif name_experiment=="slump3":
    
    data = arff.loadarff('mtr-datasets/slump.arff')
    df = pd.DataFrame(data[0])
    df.iloc[:,[-3,-2,-1]]=-df.iloc[:,[-3,-2,-1]]
    df =shuffle(df)
    latent_dim=3
    x = df.iloc[0:,[0,1,2,3,4,5,6]].values
    f_true = df.iloc[0:,[7,8,9]].values

elif name_experiment=="AM_d2":
    df = pd.read_csv("mtr-datasets/data_AM.csv")
    df['infill_pattern'] = df['infill_pattern'].replace(['grid','honeycomb'], [0,1])
    df['material'] = df['material'].replace(['abs','pla'], [0,1])
    #data = arff.loadarff('mtr-datasets/edm.arff')
    #df = pd.DataFrame(data[0])
    df =shuffle(df)
    latent_dim=3
    df.iloc[:,[-3,-1]]=-df.iloc[:,[-3,-1]]
    x = df.iloc[0:,[0,4,5,6,7]].values #only 50
    f_true = df.iloc[0:,[-3,-2]].values
elif name_experiment=="AM_d3":
    df = pd.read_csv("mtr-datasets/data_AM.csv")
    df['infill_pattern'] = df['infill_pattern'].replace(['grid','honeycomb'], [0,1])
    df['material'] = df['material'].replace(['abs','pla'], [0,1])
    #data = arff.loadarff('mtr-datasets/edm.arff')
    #df = pd.DataFrame(data[0])
    df =shuffle(df)
    latent_dim=3
    df.iloc[:,[-3,-1]]=-df.iloc[:,[-3,-1]]
    x = df.iloc[0:,[0,4,5,6,7]].values
    f_true = df.iloc[0:,[-3,-2,-1]].values
elif name_experiment =="jura2d":
       
    
    data = arff.loadarff('mtr-datasets/jura.arff')
    df = pd.DataFrame(data[0])
    df =shuffle(df,random_state=1)
    x = df.iloc[0:100,[0,1,11,12,13,14]].values ##AAA
    f_true = df.iloc[0:100,[16,17]].values
elif name_experiment =="jura3d":
       
    
    data = arff.loadarff('mtr-datasets/jura.arff')
    df = pd.DataFrame(data[0])
    df =shuffle(df,random_state=1)
    x = df.iloc[0:100,[0,1,11,12,13,14]].values ##AAA
    f_true = df.iloc[0:100,[15,16,17]].values
elif name_experiment =="jura1d":
       
    
    data = arff.loadarff('mtr-datasets/jura.arff')
    df = pd.DataFrame(data[0])
    df =shuffle(df,random_state=1)
    x = df.iloc[0:100,[0,1,11,12,13,14]].values ##AAA
    f_true = df.iloc[0:100,[17]].values
elif name_experiment=='exp2':
    nx = 100
    x=np.sort(np.random.rand(nx))[:,None]
    f_true=np.hstack([np.exp(-(x-0.35)**2/2/0.03),np.exp(-(x-0.65)**2/2/0.03)]) 
    #f_true=np.hstack([(1-(x-0.35)**2/2/0.03),(1-(x-0.65)**2/2/0.03)]) 
    
f_true=(f_true-np.mean(f_true,axis=0))/np.std(f_true,axis=0)
z_max = np.max(f_true,0)
nx=x.shape[0]



#scaler
scalerx = StandardScaler().fit(x)
X_trasf = scalerx.transform(x)
        
        
############# generate noisy preferences #############

# parameters for the noise distributions
prob=np.ones(f_true.shape[1])/f_true.shape[1] 

sdirichlet=2 #0.5



namedir = "./simulated/"+name_experiment+"_"+typel

skip_generation=False

if skip_generation==False:

    Pairs=[]
    Choice=[]
    wei=[]
    
    
    Res=pd.DataFrame(columns=[])
        
    nbpt=10000
    for mc in range(mcruns):
        np.random.seed(mc)
        #prob = np.random.rand(f_true.shape[1])
        prob=prob/np.sum(prob)
               
        
        CA=[]
        RA=[]
        TrueP=[]
        np.random.seed(mc)
        rng = default_rng(mc)
        allpairs = rng.choice(nx,size=(npref,dimA),replace=True)
        allpairs =  np.sort(allpairs,axis=1)
        allpairs = np.unique(allpairs,axis=0)
        allpairs=allpairs[allpairs[:,0]!=allpairs[:,1]]
        allpairs = allpairs[np.random.permutation(allpairs.shape[0])]
        
        if typel=="correlated_probit":
           
             if f_true.shape[1]>1:
                raise ValueError("Only dimension 1")
             rangef = np.mean(abs(f_true-f_true.T))
             scalenoise = rangef*20/100 
             '''
             rng = np.random.default_rng(mc)
             eigs = rng.dirichlet(np.ones(nx), size=1).flatten() * nx
             rng = np.random.default_rng(mc)
             S=scipyst.random_correlation.rvs(eigs, random_state=rng)
             '''
             S =  sklearn.metrics.pairwise.rbf_kernel(X_trasf)
        
        if typel=="standard_probit":
            select_col = np.random.randint(f_true.shape[1])
             
             
        ntrain=0
        for ii in range(allpairs.shape[0]):
            ind =  allpairs[ii]
            for jj in range(repeatobs):
                
                if typel=="multinomial":
                    #ind =  np.sort(rng.choice(nx,size=dimA,replace=False))
                    w=np.random.multinomial(1, pvals=prob)[:,None]
                    i=np.argmax(f_true[ind,:]@w)
                    CA.append([ind[i]]+[-1]*(dimA-2))
                    RA.append(ind[np.setdiff1d(np.arange(dimA),i)])
                    #generate true probability
                    vec=f_true[ind,:]@np.random.multinomial(1, pvals=prob,size=nbpt).T
                    vec = np.argmax(vec,axis=0)
                    TrueP.append( np.mean(vec==i))
                elif typel=="dirichlet":               
                    w = np.random.dirichlet(prob*sdirichlet, size=1).T
                    i=np.argmax(f_true[ind,:]@w)
                    CA.append([ind[i]]+[-1]*(dimA-2))
                    RA.append(ind[np.setdiff1d(np.arange(dimA),i)])
                    vec=f_true[ind,:]@np.random.dirichlet(prob*sdirichlet,size=nbpt).T
                    vec = np.argmax(vec,axis=0)
                    TrueP.append( np.mean(vec==i))
                elif typel=="dirichlet_chebyshev":               
                    w = np.random.dirichlet(prob*sdirichlet, size=1).T
                    i=np.argmin(np.max((z_max-f_true[ind,:])*w[:,0],axis=1))
                    CA.append([ind[i]]+[-1]*(dimA-2))
                    RA.append(ind[np.setdiff1d(np.arange(dimA),i)])
                    v1 = (z_max-f_true[ind,:])[:, np.newaxis, :]
                    v2 =np.random.dirichlet(prob*sdirichlet,size=nbpt)[np.newaxis, :, :]
                    vec = (v1*v2)
                    vec = np.argmin(np.max(vec,axis=-1),axis=0)
                    TrueP.append( np.mean(vec==i))
                elif typel=="standard_probit":
                     w=np.array([[1,-1]]).T
                     pp=scpt.norm.cdf(f_true[ind,select_col]@w/0.1)[0] #0.05
                     i=np.argmax(np.random.multinomial(1, pvals=[pp,1-pp]))
                     CA.append([ind[i]]+[-1]*(dimA-2))
                     RA.append(ind[np.setdiff1d(np.arange(dimA),i)])
                     vec =[pp,1-pp]
                     TrueP.append(vec[i])
                elif typel=="correlated_probit":
                     varnoise=S[ind[0],ind[0]]+S[ind[1],ind[1]]-2*S[ind[0],ind[1]]+1e-8
                     
                     w=np.array([[1,-1]]).T
                     pp_theor=scpt.norm.cdf(f_true[ind,0]@w/(scalenoise*np.sqrt(varnoise)))[0] #0.05
                     pp = pp_theor
                                         
                     #rng = np.random.default_rng(mc*repeatobs+jj)
                     #noise = rng.multivariate_normal(np.zeros(nx), S)
                     #uu = f_true[ind,0] + scalenoise*noise[ind]
                     #pp=scpt.norm.cdf(uu@w/(1e-8))[0]
                     
                     i=np.argmax(np.random.multinomial(1, pvals=[pp,1-pp]))
                     CA.append([ind[i]]+[-1]*(dimA-2))
                     RA.append(ind[np.setdiff1d(np.arange(dimA),i)])
                     vec =[pp_theor,1-pp_theor]
                     TrueP.append(vec[i])
                elif typel=="skewnorm":
                    sigma=0.1
                    alpha=8
                    mu=-sigma*alpha/np.sqrt(alpha**2+1)*np.sqrt(2/np.pi)
                    e = scipyst.skewnorm.rvs(alpha,loc=mu,scale=sigma, size=2)[:,None]
                    i=np.argmax(f_true[ind,:]+e)
                    CA.append([ind[i]]+[-1]*(dimA-2))
                    RA.append(ind[np.setdiff1d(np.arange(dimA),i)])
                elif typel=="gumbelx":
                    sigma1=0.1
                    sigma2=0.3
                    sigma=np.sort([sigma1,sigma2]*int(f_true.shape[0]/2))
                    e1 = scipyst.gumbel_r.rvs(loc=0,scale=sigma[ind[0]], size=1)[:,None]
                    e2 = scipyst.gumbel_r.rvs(loc=0,scale=sigma[ind[1]], size=1)[:,None]
                    e=np.vstack([e1,e2])
                    i=np.argmax(f_true[ind,:]+e)
                    CA.append([ind[i]]+[-1]*(dimA-2))
                    RA.append(ind[np.setdiff1d(np.arange(dimA),i)])
                elif typel=="gumbel":
                    sigma1=0.1
                    sigma2=0.001
                    indsort =np.argsort(f_true[:,0])
                    sigma=-np.sort([-sigma1,-sigma2]*int(f_true.shape[0]/2))
                    e1 = scipyst.gumbel_r.rvs(loc=0,scale=sigma[np.where(indsort==ind[0])[0][0]], size=1)[:,None]
                    e2 = scipyst.gumbel_r.rvs(loc=0,scale=sigma[np.where(indsort==ind[1])[0][0]], size=1)[:,None]
                    e=np.vstack([e1,e2])
                    i=np.argmax(f_true[ind,:]+e)
                    CA.append([ind[i]]+[-1]*(dimA-2))
                    RA.append(ind[np.setdiff1d(np.arange(dimA),i)])
               
                  
    
        print(ntrain)
                     
              
        CA = np.vstack(CA)
        RA = np.vstack(RA)
        TrueP = np.hstack(TrueP)
        traintest=np.ones(CA.shape[0])*np.nan
        
        

        
    
        
        #SAVE DATA
        dfwide = make_wide(X_trasf,CA,RA,dimA,TrueP,traintest)
        # Recursively creates directories
        os.makedirs(namedir, exist_ok=True)
        dfwide.to_csv(namedir+"/dataset_wide"+"_mc_"+str(mc)+".csv")
    
        pickle.dump([X_trasf,CA,RA,dimA,TrueP,dimA,traintest],open(namedir+"/dataset_CARA"+"_mc_"+str(mc),"wb"))
    


runGPmodels(runGPprobit=runGPprobit,trainsize=trainsize, num_latents = 7, directory_datasets=namedir)

if runR==True:
    import subprocess

    # Define the command to run the R script with arguments
    cmd = [
        "Rscript", 
        "-e", f"source('./R_run_models/gmnltest.R'); main('{namedir}')"
    ]
    
    # Execute as normal
    output = subprocess.check_output(cmd, universal_newlines=True)
    print(output)


#-----------------

