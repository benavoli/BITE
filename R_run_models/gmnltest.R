#install.packages("https://cran.r-project.org/src/contrib/Archive/mlogit/mlogit_1.0-2.tar.gz", 
#                  repos = NULL, type = "source")
library(mlogit)
library(gmnl)

#datasetfolder = "../simulated/exp2_multinomial"
main <- function(datasetfolder,ntrain = 0.8){
files <- list.files(path = datasetfolder, pattern = "\\.csv$", full.names = TRUE)
savefilename = paste(datasetfolder,"/results_R",sep="")

if (file.exists(savefilename)) {
  file.remove(savefilename)
}


for (datasetname in files){
  
  data = read.csv(datasetname, row.names = 1, header = T)
  #extract the names of the covariates
  covnames=c()
  for (x in colnames(data)){
    print(x)
    if (grepl("_", x)){
      name=strsplit(x,"_")[[1]][1]
      covnames = c(covnames,name)
    }
  }
  covnames= unique(covnames)
  
  #train-test split
  trn <- sample(rownames(data), nrow(data)*ntrain)
  data.tr <- subset(data, rownames(data) %in% trn)
  data.te <- subset(data, !(rownames(data) %in% trn))
  
  df.tr <- mlogit.data(data.tr, choice = "choice", shape = "wide", 
                       varying = 3:ncol(data), sep = "_")
  df.te <- mlogit.data(data.te, choice = "choice", shape = "wide", 
                       varying = 3:ncol(data), sep = "_")
  
  #TrueP = data$TrueP
  #data$TrueP <- NULL
  
  #fit multinomial logit
  #powers <- paste0("I(", covnames, "^2)")
  rhs <- paste(c(covnames), collapse = " + ")
  formula_str <- paste("choice ~", rhs, "| 1")
  #mnl <- gmnl(as.formula(formula_str) , model="mnl", data = df.tr)
  #summary(mnl)
  mnl1  <- mlogit(as.formula(formula_str), 
                   data = df.tr)
  summary(mnl1)
  acc=c()
  brier=c()
  logprob=c()
  crps=c()
  truecrps=c()
  truebrier=c()
  for (i in 1:max(df.te$chid)){
    dfs = subset(df.te, df.te$chid %in% i)
    ch = which(dfs$choice,T)[[1]]
    probpreds=predict(mnl1,newdata = dfs)
    indm = which.max(probpreds)
    acc = c(acc, ch==indm)
    logprob = c(logprob,log(probpreds[ch]))
    crps = c(crps, abs(probpreds[ch]-1))
    brier = c(brier, (probpreds[ch]-1)^2)
    truecrps = c(truecrps, abs(probpreds[ch]-dfs$TrueP[ch]))
    truebrier = c(truebrier, (probpreds[ch]-dfs$TrueP[ch])^2)
    
  }
  
  #fit latent class with best Q
  bestbic=Inf
  bestmodel=c()
  for (Q in 2:6){
    #rhs <- paste(covnames, collapse = " + ")
    # Create the squared terms: I(var^2)
    #powers <- paste0("I(", covnames, "^2)")
    # Combine original names and powers, then collapse
    rhs <- paste(c(covnames), collapse = " + ")
    
    formula_str <- paste("choice ~", rhs, "| 0 | 0 | 0 | 1")
  lc <- gmnl(as.formula(formula_str) , 
              data = df.tr, 
              model = "lc",
              Q = Q, 
              method = 'bfgs')
  print(BIC(lc))
  if (BIC(lc)<bestbic){
    bestbic=BIC(lc)
    bestmodel=lc
  }
  }
  #xx=seq(-3,3,by=0.01)
#plot(xx,bestmodel$coefficients["class.1.X0"]*xx+bestmodel$coefficients["class.1.Xsquare0"]*xx^2,type='l')  
#lines(xx,bestmodel$coefficients["class.2.X0"]*xx+bestmodel$coefficients["class.2.Xsquare0"]*xx^2)    
  for (i in 1:bestmodel$Q){
    prefix = paste("class.",i,".", sep="")
    allvars = mapply(function(x, y){paste(x, y, sep="")},rep(prefix,length(c(covnames))),c(covnames))
    
    if (i==1){
      probs=c(exp(0))
    beta = list(bestmodel$coefficients[allvars])
    }
    else {
    probs=c(probs,exp(bestmodel$coefficients[paste("(class)",i, sep="")]))
    beta=c(beta,list(bestmodel$coefficients[allvars]))
    }
  }
  probs=probs/sum(probs)
  
  #prediction
  acc_lc=c()
  logprob_lc = c()
  brier_lc = c()
  truebrier_lc = c()
  crps_lc=c()
  truecrps_lc=c()
  probpred = c()
  for (i in 1:max(df.te$chid)){
    dfs = subset(df.te, df.te$chid %in% i)
    ch = which(dfs$choice,T)[[1]]
    pp=0
    for (q in 1:length(probs)){
      u=c()
    for (ll in 1:nrow(dfs)){
      u=c(u,exp(sum(mapply(prod,dfs[ll,covnames],beta[[q]]))))
    }
      u=u/sum(u)
      #print(u)
      
      pp=pp+probs[q]*u#[ch]
    }
    indm = which.max(pp)
    acc_lc = c(acc_lc, ch==indm)
    truebrier_lc = c(truebrier_lc, (pp[ch]-dfs$TrueP[ch])^2)
    brier_lc = c(brier_lc, (pp[ch]-1)^2)
    crps_lc = c(crps_lc, abs(pp[ch]-1))
    truecrps_lc = c(truecrps_lc, abs(pp[ch]-dfs$TrueP[ch]))
    probpred=c(probpred,pp)
    logprob_lc = c(logprob_lc,log(pp[ch]))
    
  }
  
  
results=list("acc_mnl"=mean(acc),
       "brier_mnl"=mean(brier),
       "logprob_mnl"=mean(logprob),
       "crps_mnl"=mean(crps),
       "truecrps_mnl"=mean(truecrps),
       "truebrier_mnl"=mean(truebrier),
       "acc_lc"=mean(acc_lc),
       "brier_lc"=mean(brier_lc),
       "logprob_lc"=mean(logprob_lc),
       "truecrps_lc"=mean(truecrps_lc),
       "crps_lc"=mean(crps_lc),
       "truebrier_lc"=mean(truebrier_lc),
       "bestQ"=bestmodel$Q
  )
# Convert to a data frame and append to a CSV
write.table(as.data.frame(results), 
            file = savefilename, 
            append = TRUE, 
            sep = ",", 
            row.names = FALSE, 
            col.names = !file.exists(savefilename))
}
}
main('../simulated/AM_d2_multinomial')

