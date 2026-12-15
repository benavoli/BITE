#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar  1 09:44:12 2026

@author: benavoli
"""
import numpy as np
import pandas as pd

def make_wide(X,CAt,RAt,dimA,TrueP,traintest=[],add_quadratic_terms=False):
    if dimA!=2:
        raise ValueError("only dimA 2")
    cols=[]
    for i in range(dimA):
        for j in range(X.shape[1]):
           cols.append("X"+str(j)+"_"+str(i))
        if add_quadratic_terms==True:
           for j in range(X.shape[1]):
               cols.append("Xsquare"+str(j)+"_"+str(i))
    df = pd.DataFrame(columns=["choice"]+["TrueP"]+["traintest"]+cols)
    for i in range(CAt.shape[0]):
        x1 = X[CAt[i]]
        x2 = X[RAt[i]]
        if add_quadratic_terms==True:
            x1=np.hstack([x1,x1**2])
            x2=np.hstack([x2,x2**2])
        if np.random.rand(1)<0.5:
            choice=np.array([[0]])
            df.loc[i]=np.hstack([choice,TrueP[[i]][None],traintest[[i]][None],x1,x2])[0]
        else:
            choice=np.array([[1]])
            df.loc[i]=np.hstack([choice,TrueP[[i]][None],traintest[[i]][None],x2,x1])[0]
    return df

def extract_CA_RA(df,X,cols):
    IndexMat=[]
    IndCh=[]
    IndCase = []
    for el in np.unique(df.case.values):
        d = df[df.case==el]
        ind=[]
        row=d[cols].values
        indc=[]
        indm=[]
        for r in range(row.shape[0]):
            j = np.where( np.sum(abs(X-row[r]),axis=1)==0)[0][0]
            indm.append(j)
            indc.append(d['choice'].iloc[r])
        IndCase.append(el)       
        IndexMat.append(indm)
        IndCh.append(indc)
    
    IndexMat=np.vstack(IndexMat)
    ind=np.argsort(IndexMat,axis=1)
    IndCh=np.vstack(IndCh)
    for i in range(ind.shape[0]):
        IndexMat[i,:]=IndexMat[i,ind[i,:]]
        IndCh[i,:]=IndCh[i,ind[i,:]]
    return IndexMat,IndCh,IndCase

def make_CA_RA(IndexMat,IndCh):
    CA=[]
    RA=[]
    for c in range(IndexMat.shape[0]):
        indr=IndexMat[c,:]
        chrow=IndCh[c,:]
        indn0=np.where(chrow>0)[0]
        ind0=np.where(chrow==0)[0]
        CA.append(indr[indn0].tolist())
        RA.append(indr[ind0].tolist())
        
    return CA,RA

def make_pref_or_choices(IndexMat,IndCh,num, typeR='pref',drop_duplicates=False):
    num=IndexMat.shape[1]
    if typeR=='pref':        
        if drop_duplicates:
            dfm = pd.DataFrame(np.hstack([IndexMat,IndCh])).drop_duplicates()
        else:
            dfm = pd.DataFrame(np.hstack([IndexMat,IndCh]))
        IndexMat=dfm.iloc[:,0:num].values
        IndCh=dfm.iloc[:,num:].values
        CA,RA = make_CA_RA(IndexMat,IndCh)
  
        CA=np.vstack(CA)
        RA = np.vstack(RA)
        All=[]
        for i in range(RA.shape[0]):
            All=All+list(zip(np.tile(CA[i],RA.shape[1]).tolist(),RA[i,:].tolist()))
            
        All=np.vstack(All)
        CA=[[All[i,0]] for i in range(All.shape[0])]
        RA=[[All[i,1]] for i in range(All.shape[0])]
    elif typeR=='pref_choice':
        if drop_duplicates:
            dfm = pd.DataFrame(np.hstack([IndexMat,IndCh])).drop_duplicates()
        else:
            dfm = pd.DataFrame(np.hstack([IndexMat,IndCh]))
        IndexMat=dfm.iloc[:,0:num].values
        IndCh=dfm.iloc[:,num:].values
        CA,RA = make_CA_RA(IndexMat,IndCh)
    elif typeR=='choice':
        dfm = pd.DataFrame(np.hstack([IndexMat,IndCh])).groupby(np.arange(num).tolist()).mean().reset_index()
        IndexMat=dfm.iloc[:,0:num].values
        IndCh=dfm.iloc[:,num:].values
        CA,RA = make_CA_RA(IndexMat,IndCh)
    return CA,RA


