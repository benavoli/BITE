#!/usr/bin/env python3
# -*- coding: utf-8 -*-

    
import sys,os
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
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from utilities import make_wide
import pickle
from runGPmodels import runGPmodels
from utilities import extract_CA_RA, make_pref_or_choices, make_wide
import pickle 

def transform_columns(df, columns_list, n):
    new_df = df.copy()
    diag_pos = np.arange(len(df)) % n
    for col in columns_list:
        for i in range(n):
            new_col_name = f"{col}_{i+1}"
            new_df[new_col_name] = np.where(diag_pos == i, df[col], 0)
    return new_df.drop(columns=columns_list)

def makeXCARA(df,cols_cov):
    X = np.unique(df[cols_cov].values,axis=0)
    print(df[cols_cov].values.shape,X.shape)
    #train set
    IndexMattr,IndChtr,IndCasetr=extract_CA_RA(df,X,cols_cov)
    #we make the preference over the rows of X_tr for the training set
    CA,RA=make_pref_or_choices(IndexMattr,IndChtr,numberchoices,typeR="pref",drop_duplicates=False)           
    CA = np.vstack(CA).astype(int)
    RA = np.vstack(RA).astype(int)
    TrueP = np.ones(CA.shape[0])*np.nan   
    return X, CA,RA,TrueP
    

torch.set_default_dtype(torch.float32)
dtype=torch.float32
device = torch.device("cuda") #cpu#

# if true, then it also runs SkewGP
runR = True
runGPprobit=True


trainsize = 0.8
seed=1


pd.set_option('display.max_columns', 500)

name_experiment="beeradvocate" 


   
# for user in ["Absumaster",
# "IntriqKen",
# "Bierguy5",
# "Globetrotter",
# "sholland119"]:
    # 'Absumaster', 'Bierguy5', 'DIM', 'Drew966', 'Frozensoul327',
'''
for user in [  'Absumaster', 'Arbitrator', 'Bierguy5', 'DIM', 'Drew966', 'FosterJM', 'Frozensoul327', 'Globetrotter', 
             'GratefulBeerGuy', 'HardTarget', 'Haybeerman', 'ImperialScott', 'JDV', 'JamesS', 'Jayli', 'MbpBugeye',
             'NEhophead', 'Pegasus', 'Phatz', 'Rayek', 'Redrover', 'RonfromJersey', 'UnionMade', 'adamette', 'albern', 
             'allergictomacros', 'alleykatking', 'bashiba', 'billab914', 'brdc', 'brewandbbq', 'cpetrone84', 'crossovert', 
             'garymuchow', 'granger10', 'jwinship83', 'kingcrowing', 'magictrokini', 'marc77', 'mentor', 'morimech', 'nrbw23', 
             'paterlodie', 'pootz', 'rarbring', 'rfgetz', 'sholland119', 'spinrsx', 'sulldaddy', 'sweemzander', 'tigg924', 
             'wordemupg', 'yemenmocha', 'BeerSox', 'IntriqKen', 'Offa', 'Pencible', 'aracauna', 'far333',
                    'kbutler1', 'kojevergas', 'kwjd', 'maximum12', 'orbitalr0x',
                    'pmcadamis', 'thierrynantes', 'tone77', 'woosterbill']:
'''

for user in ['ImperialScott']:
    df_tr = pd.read_csv("./datasets/beeradvocate_processed/user_"+str(user)+"_train.csv")
    #df_tr.drop(columns=["review_len"],inplace=True)
    df_te = pd.read_csv("./datasets/beeradvocate_processed/user_"+str(user)+"_test.csv")
    #df_te.drop(columns=["review_len"],inplace=True)
    cols_cov = ['abv']
    #cols_cov = cols_cov+list(df_tr.columns[df_tr.columns.str.contains('style_')])
    cols_cov = cols_cov+list(df_tr.columns[df_tr.columns.str.contains('X')])
    other=user
    numberchoices=2 
    
    
    
    ############# generate noisy preferences #############
    typel="dataset"
    
    namedir = "./simulated/"+name_experiment+"_"+other+"_"+typel
    n_splits=1
    skip_generation=False
    
    if skip_generation==False:
    
        
       for cv in range(0,n_splits):
           ind_tr = df_tr.shape[0]
           case_tr = df_tr.iloc[-1]['case']
           df_te.case = case_tr+1 + df_te.case 
           df = pd.concat([df_tr,df_te])#.reset_index(True)
           
           
           #df = df.sample(frac=1)
           X = np.unique(df[cols_cov].values,axis=0)
           print(df[cols_cov].values.shape,X.shape)
           
           #train set
           IndexMattr,IndChtr,IndCasetr=extract_CA_RA(df,X,cols_cov)
           df = []
           #we make the preference over the rows of X_tr for the training set
           CA,RA=make_pref_or_choices(IndexMattr,IndChtr,numberchoices,typeR="pref",drop_duplicates=False)
    
    
           #cols_to_scale = np.arange(X.shape[1])
           scalerx = StandardScaler().fit(X) #[:, cols_to_scale])
           
           # Transform only those columns, keep others unchanged
           #X_trasf = X.copy()
           X_trasf = scalerx.transform(X)
                  
           CA = np.vstack(CA).astype(int)
           RA = np.vstack(RA).astype(int)
           TrueP = np.ones(CA.shape[0])*np.nan   
           traintest=np.zeros(CA.shape[0])
           traintest[0:int(ind_tr/2)]=1
           #SAVE DATA
           dimA=2
           mc=0
           dfwide = make_wide(X_trasf,CA,RA,dimA,TrueP,traintest)
           # Recursively creates directories
           os.makedirs(namedir, exist_ok=True)
           dfwide.to_csv(namedir+"/dataset_wide"+"_mc_"+str(mc)+".csv")
           dfwide=[]
           pickle.dump([X_trasf,CA,RA,dimA,TrueP,dimA,traintest],open(namedir+"/dataset_CARA"+"_mc_"+str(mc),"wb"))
        
        

        
    
    
    runGPmodels(runGPprobit=runGPprobit,trainsize=trainsize, num_latents = 10, directory_datasets=namedir)
'''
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
'''
#-----------------

