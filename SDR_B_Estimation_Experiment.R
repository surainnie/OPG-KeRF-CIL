### SDR_B_Estimation_Experiment.R: Simulation for SDR direction B estimation accuracy ###
### 4 OPG methods only: OPG_RBF, OPG_KeRF, OPG_KeRF_CIL1, OPG_KeRF_CIL2
### Metric: D(B_hat, B) = ||(I - B(B'B)^{-1}B')B_hat||_F / sqrt(d)
### Models: M-A~M-G (Liu et al., 2023, Section 4)

rm(list = ls())

source("./R/OPG_RBF.R")
source("./R/OPG_KeRF.R")
source("./R/OPG_KeRF_CIL1.R")
source("./R/OPG_KeRF_CIL2.R")

library(MASS)

### ===== Part 1: Experiment parameters =====

results <- list()
p_vec <- c(50, 100)
n_vec <- c(200, 500)
dist_types <- "uniform"
response_types <- "binary"
test_times <- 50

model_names <- c("M-A", "M-B", "M-C", "M-D", "M-E", "M-F", "M-G")
d_true_vec <- c(2, 3, 4, 3, 2, 2, 2)

method_names <- c("OPG_RBF", "OPG_KeRF", "OPG_KeRF_CIL1", "OPG_KeRF_CIL2")
n_methods <- length(method_names)

cat("===============================================\n")
cat("SDR Direction B Estimation Accuracy Simulation\n")
cat("===============================================\n")
cat(sprintf("Methods: %s\n", paste(method_names, collapse = ", ")))
cat(sprintf("Models: %d | Response: %s | Dist: %s | p: %s | n: %s | Reps: %d\n",
            length(model_names), paste(response_types, collapse = ","),
            paste(dist_types, collapse = ","),
            paste(p_vec, collapse = ","), paste(n_vec, collapse = ","), test_times))
cat("===============================================\n\n")

### ===== Part 2: Data generation =====

generate_SDR_data <- function(n, p, d, model_type, dist = "uniform",
                               response_type = "continuous", pos_ratio = 0.2) {

  if (dist == "uniform") {
    X <- matrix(runif(n * p, -1, 1), n, p)
  } else {
    Sigma <- 0.6^abs(outer(1:p, 1:p, "-"))
    X <- mvrnorm(n, mu = rep(0, p), Sigma = Sigma)
  }

  make_sparse_vec <- function(vals, p) {
    v <- rep(0, p)
    v[seq_along(vals)] <- vals
    return(v)
  }

  if (model_type == "M-A") {
    v1 <- make_sparse_vec(c(1, 1) / sqrt(2), p)
    v2 <- make_sparse_vec(c(0, 0, 1), p)
    B_true <- cbind(v1, v2)
  } else if (model_type == "M-B") {
    B_true <- diag(p)[, 1:3]
  } else if (model_type == "M-C") {
    v1 <- make_sparse_vec(c(1), p)
    v2 <- make_sparse_vec(c(0, 1), p)
    v3 <- make_sparse_vec(c(0, 0, 1), p)
    v4 <- make_sparse_vec(c(0, 0, 0, 2/sqrt(5), 1/sqrt(5)), p)
    B_true <- cbind(v1, v2, v3, v4)
  } else if (model_type == "M-D") {
    B_true <- diag(p)[, 1:3]
  } else if (model_type == "M-E") {
    v1 <- make_sparse_vec(c(1, -1, 1) / sqrt(3), p)
    v2 <- make_sparse_vec(c(1, 1) / sqrt(2), p)
    B_true <- cbind(v1, v2)
  } else if (model_type == "M-F") {
    B_true <- diag(p)[, 1:2]
  } else if (model_type == "M-G") {
    B_true <- diag(p)[, 1:2]
  } else {
    stop(sprintf("Unknown model: %s", model_type))
  }

  switch(model_type,
    "M-A" = {
      u1 <- X[, 1] + X[, 2]
      u2 <- X[, 1] + X[, 2] + X[, 3]
      G <- 0.5 * u1 + 2.5 * exp(-2 * u2^2)
    },
    "M-B" = {
      G <- (1/30) * exp(4 * X[, 1]) +
           4 / (3 + 3 * exp(-20 * (X[, 2] - 0.5))) +
           3 * X[, 3] + 2 * X[, 4] + X[, 5]
    },
    "M-C" = {
      G <- 0.6 * sin(pi * X[, 1] * X[, 2]) +
           1.2 * (X[, 3] - 0.5)^2 + 0.6 * X[, 4] + 0.3 * X[, 5]
    },
    "M-D" = {
      G <- 5 * X[, 1] * X[, 2] * X[, 3]
    },
    "M-E" = {
      G <- 4 * (X[, 1] - X[, 2] + X[, 3]) * sin(0.5 * pi * (X[, 1] + X[, 2]))
    },
    "M-F" = {
      G <- X[, 1] * (X[, 1] + X[, 2] + 1)
    },
    "M-G" = {
      G <- X[, 1] / (0.5 + (X[, 2] + 1.5)^2)
    }
  )

  epsilon <- rnorm(n)
  Y_cont <- G + epsilon

  if (response_type == "continuous") {
    Y <- Y_cont
  } else {
    threshold <- quantile(Y_cont, 1 - pos_ratio)
    Y <- as.numeric(Y_cont > threshold)
  }

  return(list(X = X, Y = Y, B_true = B_true))
}

### ===== Part 3: Distance metric =====

calc_D_distance <- function(B_hat, B_true) {
  d <- ncol(B_true)
  p <- nrow(B_true)
  I_p <- diag(p)
  proj <- B_true %*% solve(t(B_true) %*% B_true) %*% t(B_true)
  diff <- (I_p - proj) %*% B_hat
  D_val <- norm(diff, type = "F") / sqrt(d)
  return(D_val)
}

### ===== Part 4: Main simulation loop =====

exp_counter <- 0
total_exps <- length(model_names) * length(response_types) *
              length(dist_types) * length(p_vec) * length(n_vec)

for (m_idx in seq_along(model_names)) {
  model_name <- model_names[m_idx]
  d_true <- d_true_vec[m_idx]

  for (resp_type in response_types) {
    for (dist_type in dist_types) {
      for (p in p_vec) {
        for (n in n_vec) {

          exp_counter <- exp_counter + 1
          cat(sprintf("\n[Exp %d/%d] Model: %s, Resp: %s, Dist: %s, p=%d, n=%d, d=%d\n",
                      exp_counter, total_exps,
                      model_name, resp_type, dist_type, p, n, d_true))

          D_matrix <- matrix(NA, test_times, n_methods)
          colnames(D_matrix) <- method_names

          for (i in 1:test_times) {
            set.seed(2026 + exp_counter * 1000 + i)

            data <- generate_SDR_data(n = n, p = p, d = d_true,
                                      model_type = model_name, dist = dist_type,
                                      response_type = resp_type)
            X <- data$X
            Y <- data$Y
            B_true <- data$B_true

            # OPG_RBF
            tryCatch({
              opg_rbf <- OPG_RBF(x = X, y = Y, xp = X)
              D_matrix[i, "OPG_RBF"] <- calc_D_distance(opg_rbf$B_hat, B_true)
            }, error = function(e) {
              cat(sprintf("  [OPG_RBF] Iter %d error: %s\n", i, e$message))
            })

            # OPG_KeRF
            tryCatch({
              opg_kerf <- OPG_KeRF(x = X, y = Y, xp = X, nt = min(800, n))
              D_matrix[i, "OPG_KeRF"] <- calc_D_distance(opg_kerf$B_hat, B_true)
            }, error = function(e) {
              cat(sprintf("  [OPG_KeRF] Iter %d error: %s\n", i, e$message))
            })

            # OPG_KeRF_CIL1
            tryCatch({
              opg_cil1 <- OPG_KeRF_CIL1(x = X, y = Y, xp = X, nt = min(800, n))
              D_matrix[i, "OPG_KeRF_CIL1"] <- calc_D_distance(opg_cil1$B_hat, B_true)
            }, error = function(e) {
              cat(sprintf("  [OPG_KeRF_CIL1] Iter %d error: %s\n", i, e$message))
            })

            # OPG_KeRF_CIL2
            tryCatch({
              opg_cil2 <- OPG_KeRF_CIL2(x = X, y = Y, xp = X, nt = min(800, n))
              D_matrix[i, "OPG_KeRF_CIL2"] <- calc_D_distance(opg_cil2$B_hat, B_true)
            }, error = function(e) {
              cat(sprintf("  [OPG_KeRF_CIL2] Iter %d error: %s\n", i, e$message))
            })

            if (i %% 10 == 0) {
              cat(sprintf("  Completed %d/%d reps\n", i, test_times))
            }
          }

          col_means <- colMeans(D_matrix, na.rm = TRUE)
          col_sds <- apply(D_matrix, 2, sd, na.rm = TRUE)
          col_valid <- apply(D_matrix, 2, function(x) sum(!is.na(x)))

          cat(sprintf("\nResults (Model: %s, Resp: %s, Dist: %s, p=%d, n=%d):\n",
                      model_name, resp_type, dist_type, p, n))
          cat(sprintf("%-18s %10s %10s %8s\n", "Method", "Mean D", "SD", "Valid"))
          cat(rep("-", 50), "\n", sep = "")
          for (j in 1:n_methods) {
            cat(sprintf("%-18s %10.4f %10.4f %8d\n",
                        method_names[j], col_means[j], col_sds[j], col_valid[j]))
          }

          result_key <- paste0(model_name, "_", resp_type, "_", dist_type, "_p", p, "_n", n)
          results[[result_key]] <- list(
            D_matrix = D_matrix,
            means    = col_means,
            sds      = col_sds,
            valid    = col_valid
          )
        }
      }
    }
  }
}

### ===== Part 5: Results summary =====

cat("\n\n===============================================\n")
cat("Simulation Results Summary\n")
cat("===============================================\n\n")

result_table <- data.frame(
  Model = character(), Response = character(),
  Distribution = character(), p = integer(), n = integer(),
  stringsAsFactors = FALSE
)

for (name in names(results)) {
  r <- results[[name]]
  parts <- strsplit(name, "_")[[1]]
  model  <- parts[1]
  resp   <- parts[2]
  dist   <- parts[3]
  p_val  <- as.integer(gsub("p", "", parts[4]))
  n_val  <- as.integer(gsub("n", "", parts[5]))
  row <- data.frame(Model = model, Response = resp,
                    Distribution = dist, p = p_val, n = n_val)
  result_table <- rbind(result_table, row)
}

mean_cols <- as.data.frame(do.call(rbind, lapply(results, function(r) r$means)))
colnames(mean_cols) <- paste0(method_names, "_mean")
result_table <- cbind(result_table, mean_cols)

sd_cols <- as.data.frame(do.call(rbind, lapply(results, function(r) r$sds)))
colnames(sd_cols) <- paste0(method_names, "_sd")
result_table <- cbind(result_table, sd_cols)

write.csv(result_table, "./results/SDR_B_estimation_results.csv", row.names = FALSE)
cat(sprintf("Results saved to ./results/SDR_B_estimation_results.csv\n"))
cat(sprintf("Total experiment combinations: %d\n", nrow(result_table)))

cat("\nSimulation complete!\n")
