### OPG_RBF.R: OPG with RBF kernel (Gaussian kernel) ###

OPG_RBF <- function(x, y, xp) {

  x <- as.matrix(x)
  xp <- as.matrix(xp)
  n <- nrow(x)
  p <- ncol(x)

  # Standardize predictors
  Xmean <- apply(x, 2, mean)
  x <- x - matrix(rep(Xmean, n), nrow = n, byrow = T)
  s <- eigen(t(x) %*% x / n)
  value0 <- abs(s$values)
  value <- value0
  Ieig <- which(value > 1.0e-8)
  value[Ieig] <- 1 / value[Ieig]
  value[-Ieig] <- 0
  ss <- s$vectors %*% diag(value^0.5) %*% t(s$vectors)
  x <- x %*% ss
  x0 <- x
  if (!is.matrix(y)) y <- as.matrix(y)

  nxp <- nrow(xp)
  xp <- xp - matrix(rep(Xmean, nxp), nrow = nxp, byrow = T)
  xp <- xp %*% ss

  # Initialize
  pD <- p
  B_cum <- diag(pD)
  V <- x

  for (iter in 1:2) {

    V <- V[, 1:pD]

    # Select representative points for gradient estimation
    n0 <- min(100, n)
    npoints <- n0 + floor((n - n0)^0.5)
    Ifast <- 1:n

    if (ceiling(n / npoints) > 1) {
      k <- floor(n / npoints)
      q <- n - npoints * k
      K <- rep(k, npoints)
      if (q > 0) K[1:q] <- K[1:q] + 1
      Vremain <- V
      Iremain <- 1:n
      Ifast <- c()

      for (jk in 1:npoints) {
        mi <- length(Iremain)
        if (mi > 1) {
          xi <- Vremain[1, ]
          di <- 0
          for (ip in 1:pD) di <- di + (Vremain[, ip] - xi[ip])^2

          Ii <- order(di)
          Ii <- Ii[1:min(K[jk], mi)]

          if (length(Ii) > 1) {
            vi <- colMeans(Vremain[Ii, ])
            di <- 0
            for (ip in 1:pD) di <- di + (Vremain[Ii, ip] - vi[ip])^2
            J <- order(di)
            Ifast <- c(Ifast, Iremain[Ii[J[1]]])
          } else {
            Ifast <- c(Ifast, Iremain[Ii])
          }

          Iremain <- setdiff(Iremain, Iremain[Ii])
          Vremain <- V[Iremain, ]
        } else {
          Ifast <- c(Ifast, Iremain[1])
        }
      }
    }

    Vfast <- V[Ifast, ]
    xfast <- x[Ifast, ]

    # RBF kernel bandwidth (Rule of Thumb)
    h <- 1.2 * mean(apply(V, 2, sd)) / n^(1 / (pD + 4))
    h2 <- 2 * h^2

    M0 <- 0
    onexi <- cbind(x, rep(1, n))

    for (j in 1:npoints) {
      dxij <- 0
      for (l in 1:pD) dxij <- dxij + (as.matrix(V)[, l] - Vfast[j, l])^2

      ds <- sort(dxij)
      h2i <- max(h2, ds[min(p + 10, n)]) + 1.0e-10

      ker <- exp(-dxij / h2i)

      # Weighted least squares: (X^T W X)^{-1} X^T W y
      xk <- t(onexi * matrix(rep(ker, p + 1), ncol = p + 1))
      abi <- solve(xk %*% onexi + diag(p + 1) / n, xk %*% y)

      # Accumulate S_n = sum b_j b_j^T
      M0 <- M0 + abi[1:p, ] %*% t(abi[1:p, ])
    }

    # Eigendecomposition of S_n
    M0.eigen <- eigen(M0)
    Ii <- order(M0.eigen$values, decreasing = T)
    val <- M0.eigen$values[Ii]
    B <- M0.eigen$vectors[, Ii]

    pD <- min(p - 1, floor(2 * n^0.5))
    B_cum <- B_cum %*% B[, 1:pD]

    x <- x %*% B[, 1:pD]
    x0 <- x0 %*% B[, 1:pD]
    xp <- xp %*% B[, 1:pD]

    V <- x
    p <- pD

    if (pD <= 2) break
  }

  return(list(B_hat = B_cum, xp_DR = xp, x0_DR = x0, dim0 = pD))
}
