  
library(nlmixr2) 
data  <- "c:/pydarwin/examples/nlmxr/user/example4/data.csv"
estOptions <- "focei"

mod <- function() {
  
  ini({
    tktr <- log(1.1)
    tka <- log(1.1)
    tcl <- log(0.1)
    tv <-  log(1.1)
    ##
    eta.ktr ~ 0.05
    eta.ka ~ 0.4
    eta.cl ~ 0.4
    eta.v ~ 1
    prop.err <- 0.1
    pkadd.err <-0.1
    ##
    temax <- logit(0.3)
    #temax <- 7.5
    tec50 <- log(0.4)
    tkout <- log(0.05)
    te0 <- log(100)
    ##
    eta.emax ~ 0.5
    eta.ec50  ~ 0.5
    eta.kout ~ 0.5
    eta.e0 ~ 0.5
    ##
    pdprop.err <- 0.2
    gutprop.err <- 0.2
  })
  model({
    ktr <- exp(tktr + eta.ktr)
    ka <- exp(tka + eta.ka)
    cl <- exp(tcl + eta.cl)
    v <- exp(tv + eta.v)
    ##
    #poplogit = log(temax/(1-temax))
    emax=expit(temax+eta.emax)
    #logit=temax+eta.emax
    ec50 =  exp(tec50 + eta.ec50)
    kout = exp(tkout + eta.kout)
    e0 = exp(te0 + eta.e0)
    ##
    DCP = centr/v
    PD=1-emax*DCP/(ec50+DCP)
    ##
    pca(0) = e0
    kin = e0*kout
    ##
    d/dt(depot) = -ktr * depot
    d/dt(gut) =  ktr * depot -ka * gut
    d/dt(centr) =  ka * gut - cl / v * centr
    d/dt(pca) = kin*PD -kout*pca
    ##
    cp = centr / v
    cp ~ prop(prop.err) + add(pkadd.err)
    pca ~ prop(pdprop.err)
    gut ~ prop(gutprop.err)
  })
}
data <- read.csv(data)
fit <- nlmixr2( mod, data, est = estOptions) 

library(jsonlite)
ntheta <- nrow(fit$parFixed[!endsWith(row.names(fit$parFixed),".err"),]  )
nsigma <- nrow(fit$parFixed[endsWith(row.names(fit$parFixed),".err"),]  )
nomega <- length(fit$omega[fit$omega > 0])

corr <- fit$cor
diag(corr) <- 0
corr <- abs(corr)
max(corr)

json <- list(GOF = fit$objDf,
             ntheta = ntheta,
             nomega = nomega,
             nsigma = nsigma,
             maxCorr = max(corr))

clean_path <- normalizePath(getwd(), winslash = "/", mustWork = FALSE)
path <- unlist(strsplit(clean_path, "/"))
outFileName <- paste0("NLMXR_",paste0( tail(path,2),collapse = "_"),".JSON")
Out <- jsonlite::toJSON(json)
writeLines(Out, con = outFileName)

input <-  readLines(outFileName)
jsonlite::fromJSON(input)

