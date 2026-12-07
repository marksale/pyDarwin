  
library(nlmixr2) 
datafile  <- "c:/pydarwin/examples/nlmxr/user/example4/data.csv"
estOptions <- "focei"

mod <- function() {
  
  ini({ 
    tka <- log(1.1)
    tcl <- log(0.1)
    tv <-  log(1.1)
    wteff <-  0.01 # log(WT/70) on CL
    ## 
    eta.ka + eta.cl + eta.v ~ c(0.1,
                                fixed(0), 0.1,
                                0.1, fixed(0), 0.1)
    prop.err <- 0.1 
  })
  model({
    lnWT = log(WT/70)
  
    KA <- exp(tka + wteff*lnWT + eta.ka)
    Cl <- exp(tcl + eta.cl)
    Vc <- exp(tv + eta.v)
    linCmt() ~ prop(prop.err)
  })
}
data <- read.csv(datafile)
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

