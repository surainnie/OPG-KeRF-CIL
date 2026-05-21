### drMARS.R: Dimension Reduction via MARS (core function) ###
### Reference: Liu, Li & Xia (2023), JMLR 24(309) ###

library(mda)
library(earth)
source("./lib/MARS.gradient.R")

drMARS <- function(x, y, degree = NULL, Xscale = TRUE, plus = TRUE) {

  x <- as.matrix(x)
  n <- nrow(x)
  p <- ncol(x)
  cname <- colnames(x)
  colnames(x) <- paste0("x", seq(p))

  Xsd <- x
  x <- scale(x, center = TRUE, scale = FALSE)

  if (Xscale) {
    Xsd <- crossprod(x, x) / n
    eig <- eigen(Xsd)
    Xsd <- solve(eig$vectors %*% tcrossprod(diag(sqrt(eig$values * (eig$values > 0))), eig$vectors) + diag(1e-4, p))
    Xsd <- x %*% Xsd
  }

  qrz <- qr(x)
  Q <- qr.Q(qrz)[, 1:qrz$rank]
  R <- qr.R(qrz)[1:qrz$rank, 1:qrz$rank]
  x <- sqrt(n) * Q
  pp <- ncol(x)
  colnames(x) <- paste0("x", seq(pp))

  cv <- -Inf
  sp <- if (is.null(degree)) seq(min(pp, 4)) else degree

  for (df in sp) {
    A <- try(earth(x = x, y = y, degree = df), silent = T)
    if (is(A, "try-error")) {
      A <- mars(x = x, y = y, degree = df)
      A <- mars.to.earth(A, trace = FALSE)
    }

    B1 <- diag(p)
    dm <- p

    if (length(A$coefficients) > 1) {
      dx <- MARS.gradient(x, A$coefficients)$Gradient
      M0 <- crossprod(dx, dx)

      M0.eigen <- eigen(M0)
      or <- rev(order(abs(M0.eigen$values)))
      M0.eigen$values <- M0.eigen$values[or]
      M0.eigen$vectors <- M0.eigen$vectors[, or]
      B <- M0.eigen$vectors

      if (plus) {
        M1 <- M0.eigen$vectors %*% tcrossprod(diag(sqrt(M0.eigen$values * (M0.eigen$values > 0))), M0.eigen$vectors)
        M0 <- M1 %*% crossprod(x, x) %*% M1
        M0.eigen <- eigen(tcrossprod(M0, M0))
        or <- rev(order(abs(M0.eigen$values)))
        M0.eigen$values <- M0.eigen$values[or]
        M0.eigen$vectors <- M0.eigen$vectors[, or]
        B <- M1 %*% M0.eigen$vectors
      }

      B <- backsolve(sqrt(n) * R, B)
      B <- if (is.matrix(B)) B else matrix(B, ncol = 1)

      if (nrow(B) < p) {
        B1 <- matrix(0, p, ncol(B))
        B1[qrz$pivot[1:qrz$rank], ] <- B
      } else {
        B1 <- B
      }
      B1 <- B1 / matrix(sqrt(colSums(B1^2)) + 1.0e-5, p, ncol(B1), byrow = TRUE)

      L <- cumsum(M0.eigen$values) / sum(M0.eigen$values)
      dm <- which.min(abs(L - 0.95))
      dimnames(B1) <- list(cname, paste0("Dir", 1:NCOL(B1)))
    }

    set.seed(230516)
    cvi <- earth(Xsd %*% B1, y, degree = 1, nfold = 10)$cv.rsq.tab[11, 2]
    if (cvi >= cv) {
      cv <- cvi
      B <- B1
      d <- dm
      df.best <- df
    }
  }

  return(list(B = B, ndir = d, cv = cv, degree = df.best))
}
