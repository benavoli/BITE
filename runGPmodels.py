#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 09:37:53 2026

@author: benavoli
"""
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,GroupShuffleSplit
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score
import scipy.stats as scipyst
import pickle
from properscoring import crps_ensemble
from modelsList import standard_preference_model, Stochastic_Choice_DPGP
from pathlib import Path
import torch
import time

def runGPmodels(runGPprobit=True,trainsize=0.8, num_latents = 10, directory_datasets=" ", device=torch.device("cuda")):
    
    Res = pd.DataFrame()
    for file_path in Path(directory_datasets).glob("dataset_CARA*"):
        print(file_path.name) # Just the filename
        
        with open(directory_datasets+"/"+file_path.name, "rb") as f:
            [X_trasf,CA,RA,dimA,TrueP,dimA,traintest] = pickle.load(f)
        if  np.isnan(traintest[0]):
            ind = np.random.permutation(CA.shape[0])
            indtr= ind[0:int(len(ind)*trainsize)]
            indte= ind[int(len(ind)*trainsize):]
        else:
            indtr = np.where(traintest==1)
            indte = np.where(traintest==0)
        Xtrain = X_trasf
        Xtest = X_trasf
        CAt=CA[indtr]
        RAt=RA[indtr]
        CA_te=CA[indte]
        RA_te=RA[indte]
        TrueP = TrueP[indte]
        
        n_ind_GPprobit = np.minimum(1000,Xtrain.shape[0])
        n_ind_GPGP = np.minimum(500,Xtrain.shape[0])
        learn_inducing_locations= False
        if Xtrain.shape[0]>500:
            learn_inducing_locations=False
        
        
        ###### Run standard preference model with Probit #############
        Acc1=-1
        LogProb1=-1
        crps1=-1
        brier1=-1
        prob1=-1
        loss_GP=-1
        Log_prob_samples1=[]
        GPprobit_exectime=-1
        if runGPprobit==True:
        
           
        
            # standard Pref Model
            start_time = time.time()
            Log_prob_samples1, Acc1, prob1, LogProb1, brier1, crps1,loss_GP, (meanf,varf,lower,upper) = standard_preference_model(Xtrain,Xtest, CAt,RAt,CA_te,RA_te,dimA=dimA,
                                                       num_iterations=2000, #2000
                                                       n_ind=n_ind_GPprobit,kerneltype="SE",
                                                       batch_size=1000,
                                                       dtype=torch.float32,device=device,
                                                       learn_inducing_locations=learn_inducing_locations,
                                                       predlatents=False)
            GPprobit_exectime = (time.time() - start_time)

       
        

           
        
        ############## Run new model  ###############
        torch.cuda.empty_cache()
        start_time = time.time()
        Log_prob_samples2, Acc2, prob2, LogProb2, brier2, crps2, count_triplets, count_triplets_te, weights, loss_DPGP, (meanf,varf,lower,upper) = Stochastic_Choice_DPGP(Xtrain,Xtest, CAt,RAt, CA_te,RA_te,
                               device=device,num_latents=num_latents,n_ind=n_ind_GPGP,
                               dimA = dimA,map_iter=(8,200),num_iterations=2000,batch_size=1000,
                              check_transitivty=False,kerneltype="SE",predlatents=False,
                              learn_inducing_locations=learn_inducing_locations)
        DPGP_exectime = (time.time() - start_time)
        
        
        

     
        #Store everything
        Res = pd.concat([Res, 
                           pd.DataFrame({'Namefile':file_path.name,
                                         'X_number_rows':X_trasf.shape[0],
                                         'tot_num_choices':CA.shape[0],
                                         'trainsize':trainsize,
                                         'GPprobit_exectime':GPprobit_exectime,
                                         'GP_trainloss':loss_GP,
                                         'Acc_Probit':[np.mean(Acc1)],
                               'Log_prob_Probit':[np.mean(LogProb1)], 'Median_Log_prob_Probit':[np.median(LogProb1)],
                                          'Brier_Probit':[np.mean(brier1)],
                                          'Brier_Probit_truep':[np.mean((prob1-np.array(TrueP))**2)],
                                          'crps_Probit':[np.mean(crps1)],
                                          'crps_Probit_true': [np.mean( crps_ensemble(np.array(TrueP), np.exp(Log_prob_samples1))) if len(Log_prob_samples1)>0 else -1],
                                          'num_latents_DPGP':num_latents,
                                          'DPGP_exectime':DPGP_exectime,
                                          'DPGP_trainloss':loss_DPGP,
                                         'Acc_DPGP':[np.mean(Acc2)], 'Log_prob_DPGP':[np.mean(LogProb2)], 'Median_Log_prob_DPGP':[np.median(LogProb2)],
                                        'Brier_DPGP':[np.mean(brier2)],
                                        'Brier_DPGP_truep':[np.mean((prob2-np.array(TrueP))**2)],
                                        'crps_DPGP':[np.mean(crps2)],
                                        'crps_DPGP_true': [np.mean( crps_ensemble(np.array(TrueP), np.exp(Log_prob_samples2))) if len(Log_prob_samples2)>0 else -1],
                                       
                                        'Transitivity_HypoTest_train':np.mean(count_triplets),
                                        'Transitivity_HypoTest_test':np.mean(count_triplets_te),
                                        })], 
                          ignore_index=True)
        
        
        
        Res.to_csv(directory_datasets+"/GP_results.csv")
        data = np.vstack([LogProb1,LogProb2]).T
        np.savetxt(directory_datasets+"/logprob.csv",data)
    
        
    Res.loc['mean',Res.columns[1:]] = Res.iloc[:,1:].mean()
    Res.loc['std',Res.columns[1:]] = Res.iloc[:,1:].std()
    Res.to_csv(directory_datasets+"/GP_results.csv")    
    return 1


