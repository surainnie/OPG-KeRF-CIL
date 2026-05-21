### OPG_KeRF_CIL1.R: OPG with KeRF kernel + CIL weights (f^{hyp} membership) ###

library(grf)
library(e1071)

OPG_KeRF_CIL1 <- function(x, y, xp, nt = 800) {

  x <- as.matrix(x)
  xp <- as.matrix(xp)
  n <- nrow(x)
  p <- ncol(x)

  # Discretize continuous Y for CIL weight calculation
  y_orig <- y
  if (length(unique(y)) > 10) {
    y_cls <- as.numeric(cut(as.numeric(y), breaks = 5, labels = FALSE))
  } else {
    y_cls <- y
  }

  # --- CIL weight: f^{hyp} (hyperplane-distance based membership) ---
  di_hyp <- function(X_train, y_train) {
    deci_values <- c()
    for (class_num in unique(y_train)) {
      y_train_svm <- ifelse(y_train == class_num, 1, -1)
      X_1 <- X_train[which(y_train_svm == 1), , drop = FALSE]
      svm0 <- svm(X_train, y_train_svm, type = "C-classification")
      pred <- predict(svm0, X_1, decision.values = TRUE)
      temp <- attr(pred, "decision.values")
      deci_values <- rbind(deci_values, temp)
    }
    return(data.frame(class = y_train, deci = deci_values))
  }

  diValues <- di_hyp(x, y_cls)
  beta <- 0.2
  fi_EXP <- 2 / (1 + exp(beta * diValues[, 2]))
  f_values <- data.frame(class = y_cls, fxij = fi_EXP)

  # Class-imbalance ratio weights: r_i inversely proportional to class frequency
  ri <- c()
  for (v in c(1:length(unique(y_cls)))) {
    temp <- length(y_cls) / (2 * table(y_cls)[v])
    ri <- c(ri, temp)
  }
  r_values <- data.frame(class = y_cls, rij = rep(ri, as.numeric(table(y_cls))))

  # Final CIL weights: m = f * r
  m_values <- f_values[, 2] * r_values[, 2]

  # Restore original Y for OPG kernel computation
  y <- y_orig

  # --- OPG with KeRF kernel + CIL weights ---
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

  pD <- p
  B_cum <- diag(pD)
  V <- x

  for (iter in 1:2) {

    V <- V[, 1:pD]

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

    # KeRF kernel
    forest_trained <- ll_regression_forest(V, y, num.trees = nt)
    weights <- as.matrix(get_forest_weights(forest_trained, Vfast))
    ker <- t(weights)

    M0 <- 0
    onexi <- cbind(x, rep(1, n))

    for (j in 1:npoints) {
      # Apply CIL weights to kernel matrix
      KER_matrix <- matrix(rep(ker[, j], p + 1), ncol = p + 1)
      F_matrix <- matrix(rep(m_values, p + 1), ncol = p + 1)
      KER_F_matrix <- KER_matrix * F_matrix

      xk <- t(onexi * KER_F_matrix)
      abi <- solve(xk %*% onexi + diag(p + 1) / n, xk %*% y)
      M0 <- M0 + abi[1:p, ] %*% t(abi[1:p, ])
    }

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
