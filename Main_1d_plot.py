import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as scpt
from numpy.random import default_rng
import torch
#import scipy.stats as scipyst
import pandas as pd
from sklearn.preprocessing import StandardScaler
from modelsList import standard_preference_model, Stochastic_Choice_DPGP
from properscoring import crps_ensemble
from scipy.stats import norm
from mpl_toolkits.mplot3d.art3d import PolyCollection
'''
This function reproduces the example in the paper.
'''


def gmm_density_analytic(meanf, varf, w, y, jitter=0):
    std = np.sqrt(1+np.diag(varf) + jitter).reshape(meanf.shape)
    pdfs = norm.pdf(y[None, None, :], loc=meanf[:, :, None], scale=std[:, :, None]) 
    return np.einsum('k,ikj->ij', w, pdfs), std

def plot_GMMs(x_test, y, dens, step=4):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    idx = np.arange(0, len(x_test), step)
    verts = [[(y[0], 0.0), *zip(y, dens[i]), (y[-1], 0.0)]for i in idx]
    poly = PolyCollection(verts, alpha=0.6)
    poly.set_edgecolor('k')
    ax.add_collection3d(poly, zs=x_test[idx], zdir='x')
    ax.set_xlim(x_test.min(), x_test.max())
    ax.set_ylim(y.min(), y.max()) 
    ax.set_zlim(0, dens.max())
    ax.set_xlabel('x', fontsize=20)
    ax.set_ylabel('u', fontsize=20)
    return fig

torch.set_default_dtype(torch.float32)
dtype=torch.float32
device = torch.device("cuda") #otherwise set "cpu"

# if true, then it also runs ProbitGP
runSkewGP=True



seed=123
np.random.seed(seed)
dimA=2 #dimension of choice set
trainsize=0.8 # 80%
mcruns=1 #number of MC runs
repeat=3# each preference is sampled repeat times


nx     = 100 #number of objects
npref  = 15000 #number of non-unique preferences (they are subselected later)
   


# generat e
x = np.sort(np.random.rand(nx))[:,None]
scenario=0 # CHANGE THIS TO REPRODUCE THE TWO EXAMPLES
# true utility
if scenario ==0:
    typel="probit"
    f_true=np.hstack([np.exp(-(x-0.35)**2/2/0.03),np.exp(-(x-0.65)**2/2/0.03)])
else:
    typel="multinomial"
    f_true=np.exp(-(x-0.35)**2/2/0.03)*0.5+0.5*np.exp(-(x-0.65)**2/2/0.03)#+np.random.randn(nx,1)*0.01


nx=x.shape[0]


fig, ax = plt.subplots()

# Plot true function
for i in range(f_true.shape[1]):
    ax.plot(x[:, 0], f_true[:,i], color='C'+str(i), label=r'$u_{%d}$' % (i+1))
# Labels
ax.set_xlabel(r'$x$')
ax.set_ylabel(r'$u(x)$')
ax.legend(frameon=False)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("gaussians.pdf")
plt.show()
print(f_true.shape)



############# generate noisy choices #############

#parameters for the noise distributions
prob=np.ones(f_true.shape[1])/f_true.shape[1]
sdirichlet=2 #






Pairs=[]
Choice=[]
wei=[]


Res=pd.DataFrame(columns=[])
    
nbpt=10000
for mc in range(mcruns):
    CA=[]
    RA=[]
    TrueP=[]
    np.random.seed(mc)
    rng = default_rng()
    allpairs = rng.choice(nx,size=(npref,dimA),replace=True)
    allpairs =  np.sort(allpairs,axis=1)
    allpairs = np.unique(allpairs,axis=0)
    allpairs=allpairs[allpairs[:,0]!=allpairs[:,1]]
    allpairs = allpairs[np.random.permutation(allpairs.shape[0])]
    ntrain=0
    for ii in range(allpairs.shape[0]):
        if ii<trainsize*allpairs.shape[0]:
            training=True
            ntrain=ntrain+repeat
            repeatobs=repeat
        else:
            training=False
            repeatobs=repeat #1
        ind =  allpairs[ii]
        for jj in range(repeatobs):
            
            if typel=="multinomial":
                #ind =  np.sort(rng.choice(nx,size=dimA,replace=False))
                w=np.random.multinomial(1, pvals=prob)[:,None]
                i=np.argmax(f_true[ind,:]@w)
                CA.append([ind[i]]+[-1]*(dimA-2))
                RA.append(ind[np.setdiff1d(np.arange(dimA),i)])
                #vec=f_true[ind,:]@np.random.multinomial(1, pvals=prob,size=nbpt).T
                #vec = np.argmax(vec,axis=0)
                #TrueP.append( np.mean(vec==i))
                vec = np.argmax(f_true[ind,:],axis=0)
                TrueP.append( np.sum((vec==i)*prob))
            elif typel=="dirichlet":
               
                w = np.random.dirichlet(prob*sdirichlet, size=1).T
                i=np.argmax(f_true[ind,:]@w)
                CA.append([ind[i]]+[-1]*(dimA-2))
                RA.append(ind[np.setdiff1d(np.arange(dimA),i)])
                vec=f_true[ind,:]@np.random.dirichlet(prob*sdirichlet,size=nbpt).T
                vec = np.argmax(vec,axis=0)
                TrueP.append( np.mean(vec==i))
            elif typel=="probit":
                 w=np.array([[1,-1]]).T
                 pp=scpt.norm.cdf(f_true[ind,0]@w/0.05)[0] #0.05
                 i=np.argmax(np.random.multinomial(1, pvals=[pp,1-pp]))
                 CA.append([ind[i]]+[-1]*(dimA-2))
                 RA.append(ind[np.setdiff1d(np.arange(dimA),i)])
                 vec =[pp,1-pp]
                 TrueP.append(vec[i])

           
           

    

    print(ntrain)
                 
          
    CAt=np.vstack(CA)[0:ntrain]
    RAt=np.vstack(RA)[0:ntrain]
    TruePtr=np.hstack(TrueP)[:ntrain]
    CA_te=np.vstack(CA)[ntrain:]
    RA_te=np.vstack(RA)[ntrain:]
    TruePte=np.hstack(TrueP)[ntrain:]
    
    TrueP = TruePte
    
    scalerx = StandardScaler().fit(x)
    
    # Transform x
    X_trasf_tr = scalerx.transform(x) 

    X_trasf_te= scalerx.transform(x)
    

  
    ###### Run standard preference model GPprobit #############
    Acc1=-1
    LogProb1=-1
    crps1=-1
    brier1=-1
    prob1=-1
    Log_prob_samples1=[]
    if runSkewGP==True:

   
    
        # standard Pref Model
        Xtrain = X_trasf_tr
        Xtest = X_trasf_te
        

        Log_prob_samples1, Acc1, prob1, LogProb1, brier1, crps1, loss_GP, (meanf,varf,lower,upper) = standard_preference_model(Xtrain,Xtest, CAt,RAt,CA_te,RA_te,dimA=2,
                                                       num_iterations=2500, #1500
                                                       n_ind=np.minimum(500,Xtrain.shape[0]),kerneltype="SE",
                                                       batch_size=1000,
                                                       dtype=torch.float32,device=device,
                                                       learn_inducing_locations=False,
                                                       predlatents=True)


        #predictions plot     
        
        plt.figure()
        for i in range(meanf.shape[1]):
            plt.plot(x,meanf[:,i],color='C'+str(i))
            plt.fill_between(x[:,0], lower[:,i], upper[:,i],color='C'+str(i),alpha=0.1)
            plt.xlabel("x")
            plt.grid(alpha=0.3)
            plt.savefig("example_gaussian_GPprobit.pdf")
        plt.show()


        
    
    ############## Run BITE  ###############
    torch.cuda.empty_cache()
    Xtrain = X_trasf_tr
    Xtest = X_trasf_te
    num_latents = 10 #number of GMM terms
    Log_prob_samples2, Acc2, prob2, LogProb2, brier2, crps2, count_triplets, count_triplets_te,weights, loss_DPGP, (meanf,varf,lower,upper) = Stochastic_Choice_DPGP(Xtrain,Xtest, CAt,RAt, CA_te,RA_te,
                           device=device,num_latents=num_latents,n_ind=np.minimum(500,Xtrain.shape[0]),
                           dimA = 2,map_iter=(3,250),num_iterations=2000,batch_size=1000,
                          check_transitivty=False,kerneltype="SE",predlatents=True,learn_inducing_locations=False)
    
    
    # Plot predictions as GMM    
    jitter=1e-4    
    std = np.sqrt(1+np.diag(varf) + jitter).reshape(meanf.shape) 
    _, std = gmm_density_analytic(meanf, varf, weights, np.array([0.0]))
    yy = np.linspace((meanf - 4 * std).min(), (meanf + 4 * std).max(), 400)

    dens, _ = gmm_density_analytic(meanf, varf, weights, yy) 
    fig = plot_GMMs(x[:,0], yy, dens, step=3)
    ax = fig.axes[0]
    ax.view_init(elev=59, azim=-70)
    ax.set_zticklabels([])
    plt.tight_layout()
    #plt.savefig("mixtureGMM1b.pdf")
    
    
    
    Res = pd.concat([Res, 
         pd.DataFrame({'X_number_rows':X_trasf_tr.shape[0],
                       'tot_num_choices':CAt.shape[0],
                       'trainsize':trainsize,
                       'GPprobit_exectime':-1,
                       'Acc_Probit':[np.mean(Acc1)],
             'Log_prob_Probit':[np.mean(LogProb1)], 'Median_Log_prob_Probit':[np.median(LogProb1)],
                        'Brier_Probit':[np.mean(brier1)],
                        'Brier_Probit_truep':[np.mean((prob1-np.array(TrueP))**2)],
                        'crps_Probit':[np.mean(crps1)],
                        'crps_Probit_true': [np.mean( crps_ensemble(np.array(TrueP), np.exp(Log_prob_samples1))) if len(Log_prob_samples1)>0 else -1],
                        'num_latents_DPGP':num_latents,
                        'DPGP_exectime':-1,
                       'Acc_DPGP':[np.mean(Acc2)], 'Log_prob_DPGP':[np.mean(LogProb2)], 'Median_Log_prob_DPGP':[np.median(LogProb2)],
                      'Brier_DPGP':[np.mean(brier2)],
                      'Brier_DPGP_truep':[np.mean((prob2-np.array(TrueP))**2)],
                      'crps_DPGP':[np.mean(crps2)],
                      'crps_DPGP_true': [np.mean( crps_ensemble(np.array(TrueP), np.exp(Log_prob_samples2))) if len(Log_prob_samples2)>0 else -1],
                     
                      'Transitivity_HypoTest_train':np.mean(count_triplets),
                      'Transitivity_HypoTest_test':np.mean(count_triplets_te),
                      })], 
        ignore_index=True)
    
   
