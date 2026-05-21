### drMARS.fit.R: Dimension Reduction via MARS ###

library(earth)
library(e1071)
source("./lib/drMARS.R")
source("./lib/drMARS.CV.R")
source("./lib/drMARS.iter.R")
source("./lib/VarTF.R")

drMARS.fit <- function(x, y, xnew, degree = NULL, Xadd = TRUE, Xnorm = TRUE,
                       Xscale = FALSE, plus = FALSE, iter = FALSE,
                       ndir = c("NoPreSel", "PreSel", 1)[1],
                       max.dim = min(5, ncol(x)), max.iter = 50) {

  if (Xnorm) {
    VTF <- VarTF(X = x, Xnew = xnew, max.kurtosis = 3)
    x <- VTF$X
    xnew <- VTF$Xnew
  }

  p <- ncol(x)
  n <- nrow(x)
  N <- nrow(xnew)

  # Baseline MARS model selection by GCV
  smp <- if (is.null(degree)) seq(min(p, 4)) else degree
  gcv.mars <- Inf
  for (df in smp) {
    fiti <- try(earth(x, y, degree = df), silent = T)
    if (is(fiti, "try-error")) {
      gcvi <- Inf
    } else {
      gcvi <- fiti$gcv
    }
    if (gcvi < gcv.mars) {
      fit.mars <- fiti
      gcv.mars <- gcvi
      df.mars <- df
    }
  }

  pred <- predict(fit.mars, xnew)
  pred[which(pred < min(fit.mars$fitted))] <- min(fit.mars$fitted)
  pred[which(pred > max(fit.mars$fitted))] <- max(fit.mars$fitted)
  gcv.mars <- log(fit.mars$gcv) + log(n) * (0 + nrow(fit.mars$coefficients)) / n

  # SDR direction estimation via drMARS
  max.dim <- ifelse(is.numeric(ndir), ndir, max.dim)
  if (iter) {
    BB <- drMARS.iter(x, y, degree = NULL, Xscale, plus, max.dim, max.iter)$B
  } else {
    BB <- drMARS(x, y, degree = NULL, Xscale, plus)$B[, seq(max.dim), drop = F]
  }

  if (Xscale) {
    Xmed <- apply(x, 2, median)
    x <- x - matrix(Xmed, n, p, byrow = T)
    Sigma <- crossprod(x, x) / n
    eig <- eigen(Sigma)
    Sigma <- solve(eig$vectors %*% tcrossprod(diag(sqrt(eig$values * (eig$values > 0))), eig$vectors) + diag(1e-4, p))
    x <- x %*% Sigma
    xnew <- xnew - matrix(Xmed, N, p, byrow = T)
    xnew <- xnew %*% Sigma
  }

  # Pre-selection of SDR dimension via 10-fold CV
  cv <- -Inf
  if (ndir == "PreSel") {
    for (d in seq(max.dim)) {
      B0 <- BB[, seq(d), drop = F]
      gcvs <- sapply(seq(min(3, ncol(B0))), function(df) earth(x %*% B0, y, degree = df)$gcv)
      df <- which.min(gcvs)
      set.seed(230516)
      cvi <- earth(x %*% B0, y, degree = 1, nfold = 10)$cv.rsq.tab[11, 2]
      if (cvi > cv) {
        cv <- cvi
        B <- B0
        ndir <- d
      }
    }
  }

  # MARS on augmented predictors with SDR directions
  smd <- if (ndir == "NoPreSel") seq(max.dim) else ndir
  gcv0 <- Inf

  for (d in smd) {
    B0 <- BB[, seq(d), drop = F]
    if (Xadd) {
      xB <- cbind(x, x %*% B0)
    } else {
      xB <- x %*% B0
    }
    xB <- as.matrix(xB)

    smp <- if (is.null(degree)) seq(min(ncol(xB), 4)) else degree
    for (df in smp) {
      fiti <- try(earth(xB, y, degree = df), silent = T)
      if (is(fiti, "try-error")) {
        fiti <- fit.mars
        gcvi <- Inf
      } else {
        gcvi <- log(fiti$gcv) + log(n) * (d * log(n) + nrow(fiti$coefficients)) / n
      }
      if (gcvi < gcv0) {
        fit0 <- fiti
        gcv0 <- gcvi
        df0 <- df
        B <- B0
        ndir <- d
      }
    }
  }

  if (gcv0 < gcv.mars) {
    if (Xadd) {
      xBnew <- cbind(xnew, xnew %*% B)
    } else {
      xBnew <- xnew %*% B
    }
  } else {
    xBnew <- xnew
    gcv0 <- gcv.mars
    fit0 <- fit.mars
    df0 <- df.mars
  }

  pred <- predict(fit0, xBnew)
  pred[which(pred < min(fit0$fitted))] <- min(fit0$fitted)
  pred[which(pred > max(fit0$fitted))] <- max(fit0$fitted)

  # Residual correction via SVM
  A <- svm(x, y - fit0$fitted)
  pred <- predict(A, xnew) + pred

  return(list(predicted = pred, fitted = fit0$fitted,
              ndir = ndir, degree = df0, gcv = gcv0, B = B))
}
