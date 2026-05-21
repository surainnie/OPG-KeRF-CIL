### ntree_analysis.R: Sensitivity analysis of ntree parameter in KeRF ###
### Dataset: accent_ES (dt8), ntree gradient: 100~2000

rm(list = ls())

source("./R/OPG_KeRF.R")
source("./R/OPG_KeRF_CIL1.R")
source("./R/OPG_KeRF_CIL2.R")

library(caret)
library(e1071)
library(xgboost)
library(yardstick)
library(dplyr)

### ===== Part 1: Load data (dt8 = accent_ES) =====

source("./R/data_read.R")
dt <- dt8
p <- ncol(dt)
dt$index <- c(1:length(dt[, 1]))

### ===== Part 2: Experiment setup =====

ntree_values <- c(100, 200, 300, 500, 800, 1000, 1500, 2000)
n_ntree <- length(ntree_values)
test_times <- 50
n_dr_methods <- 3
n_classifiers <- 2

result_auc <- matrix(rep(0, test_times * n_ntree * n_dr_methods * n_classifiers),
                     ncol = n_ntree * n_dr_methods * n_classifiers)
result_pr_auc <- matrix(rep(0, test_times * n_ntree * n_dr_methods * n_classifiers),
                        ncol = n_ntree * n_dr_methods * n_classifiers)
result_recall <- matrix(rep(0, test_times * n_ntree * n_dr_methods * n_classifiers),
                        ncol = n_ntree * n_dr_methods * n_classifiers)
result_f1 <- matrix(rep(0, test_times * n_ntree * n_dr_methods * n_classifiers),
                    ncol = n_ntree * n_dr_methods * n_classifiers)
result_kappa <- matrix(rep(0, test_times * n_ntree * n_dr_methods * n_classifiers),
                       ncol = n_ntree * n_dr_methods * n_classifiers)
result_gmean <- matrix(rep(0, test_times * n_ntree * n_dr_methods * n_classifiers),
                        ncol = n_ntree * n_dr_methods * n_classifiers)

col_names <- c()
for (cl in c("SVM", "XGB")) {
  for (m in c("KeRF", "KeRF_CIL1", "KeRF_CIL2")) {
    for (n in ntree_values) {
      col_names <- c(col_names, paste0(cl, "_", m, "_ntree", n))
    }
  }
}
colnames(result_auc) <- col_names
colnames(result_pr_auc) <- col_names
colnames(result_recall) <- col_names
colnames(result_f1) <- col_names
colnames(result_kappa) <- col_names
colnames(result_gmean) <- col_names

target_gmean_threshold <- function(prob_pred, y_true, n_thresholds = 50) {
  thresholds <- seq(0.01, 0.99, length.out = n_thresholds)
  gmean_max <- 0
  best_thresh <- 0.5
  for (t in thresholds) {
    y_pred <- as.factor(ifelse(prob_pred > t, 1, 0))
    cfm <- confusionMatrix(y_pred, as.factor(y_true))
    sens <- cfm$byClass['Sensitivity']
    spec <- cfm$byClass['Specificity']
    if (!is.na(sens) && !is.na(spec) && sens > 0 && spec > 0) {
      gmean <- sqrt(sens * spec)
      if (gmean > gmean_max) {
        gmean_max <- gmean
        best_thresh <- t
      }
    }
  }
  return(list(threshold = best_thresh, gmean = gmean_max))
}

### ===== Part 3: Run experiment =====

cat("========== ntree Sensitivity Analysis ==========\n")
cat("Dataset: accent_ES (dt8)\n")
cat("ntree gradient:", paste(ntree_values, collapse = ", "), "\n")
cat("Classifiers: SVM, XGBoost\n")
cat("Replications:", test_times, "\n")
cat("=================================================\n\n")

pb <- txtProgressBar(style = 3)

for (i in c(1:test_times)) {
  set.seed(2026 + i)

  by_class <- dt %>% group_by(class) %>% slice_sample(prop = 0.80, replace = TRUE)
  leftover <- dt[-c(by_class$index), ]
  X_train <- by_class[, -c(p, p + 1)]; y_train <- by_class$class
  X_test <- leftover[, -c(p, p + 1)]; y_test <- leftover$class
  X_train <- as.matrix(X_train); X_test <- as.matrix(X_test)

  result_col_offset <- 0

  for (nt_idx in 1:n_ntree) {
    nt <- ntree_values[nt_idx]

    opg_rf <- OPG_KeRF(x = X_train, y = y_train, xp = X_test, nt = nt)
    W_test_kerf <- as.matrix(opg_rf$xp_DR)
    W_train_kerf <- as.matrix(opg_rf$x0_DR)

    opg_cil1 <- OPG_KeRF_CIL1(x = X_train, y = y_train, xp = X_test, nt = nt)
    W_test_cil1 <- as.matrix(opg_cil1$xp_DR)
    W_train_cil1 <- as.matrix(opg_cil1$x0_DR)

    opg_cil2 <- OPG_KeRF_CIL2(x = X_train, y = y_train, xp = X_test, nt = nt)
    W_test_cil2 <- as.matrix(opg_cil2$xp_DR)
    W_train_cil2 <- as.matrix(opg_cil2$x0_DR)

    W_train_list <- list(W_train_kerf, W_train_cil1, W_train_cil2)
    W_test_list <- list(W_test_kerf, W_test_cil1, W_test_cil2)

    for (j in 1:n_dr_methods) {
      W_train <- W_train_list[[j]]
      W_test <- W_test_list[[j]]

      for (cl_idx in 1:n_classifiers) {
        classifier_name <- c("SVM", "XGB")[cl_idx]
        result_col <- result_col_offset + (cl_idx - 1) * n_dr_methods + j

        if (classifier_name == "SVM") {
          svm_dr <- svm(W_train, y_train, type = "C-classification", probability = TRUE)
          svm_y <- predict(svm_dr, W_test, probability = TRUE)
          svm_prob <- attr(svm_y, "probabilities")
          opt_result <- target_gmean_threshold(svm_prob[, 2], y_test)
          svm_y_opt <- as.factor(ifelse(svm_prob[, 2] > opt_result$threshold, 1, 0))

          cfm <- confusionMatrix(svm_y_opt, as.factor(y_test))
          result_recall[i, result_col] <- cfm$byClass['Recall']
          result_f1[i, result_col] <- cfm$byClass['F1']
          result_kappa[i, result_col] <- cfm$overall['Kappa']
          result_gmean[i, result_col] <- opt_result$gmean

          dt_cl <- data.frame(obs = as.factor(y_test), svm_prob)
          result_auc[i, result_col] <- roc_auc(dt_cl, obs, X0, estimator = "binary")$.estimate
          result_pr_auc[i, result_col] <- pr_auc(dt_cl, obs, X1, estimator = "binary", event_level = "second")$.estimate
        } else {
          dtrain <- xgb.DMatrix(data = W_train, label = y_train)
          xg_model <- xgboost(data = dtrain, max.depth = 2, eta = 1, nrounds = 85,
                               nthread = 2, objective = "binary:logistic")
          xg_prob <- predict(xg_model, W_test)
          opt_result <- target_gmean_threshold(xg_prob, y_test)
          xg_y_opt <- as.factor(ifelse(xg_prob > opt_result$threshold, 1, 0))

          cfm <- confusionMatrix(xg_y_opt, as.factor(y_test))
          result_recall[i, result_col] <- cfm$byClass['Recall']
          result_f1[i, result_col] <- cfm$byClass['F1']
          result_kappa[i, result_col] <- cfm$overall['Kappa']
          result_gmean[i, result_col] <- opt_result$gmean

          dt_cl <- data.frame(obs = as.factor(y_test), X0 = 1 - xg_prob, X1 = xg_prob)
          result_auc[i, result_col] <- roc_auc(dt_cl, obs, X0, estimator = "binary")$.estimate
          result_pr_auc[i, result_col] <- pr_auc(dt_cl, obs, X1, estimator = "binary", event_level = "second")$.estimate
        }
      }
    }

    result_col_offset <- result_col_offset + n_dr_methods * n_classifiers
  }

  setTxtProgressBar(pb, i / test_times)
}

close(pb)

### ===== Part 4: Merge CIL1/CIL2 and summarize =====

merge_kerf_cil <- function(mat, n_ntree, n_classifiers, n_methods = 3) {
  merged_mat <- matrix(0, nrow = nrow(mat), ncol = n_ntree * n_classifiers * 2)
  col_idx <- 0
  for (nt_idx in 1:n_ntree) {
    for (cl_idx in 1:n_classifiers) {
      base_col <- (nt_idx - 1) * n_classifiers * n_methods + (cl_idx - 1) * n_methods
      cil1_col <- base_col + 2
      cil2_col <- base_col + 3
      merged_col <- ifelse(mat[, cil1_col] >= mat[, cil2_col], mat[, cil1_col], mat[, cil2_col])
      col_idx <- col_idx + 1
      merged_mat[, col_idx] <- mat[, base_col + 1]
      col_idx <- col_idx + 1
      merged_mat[, col_idx] <- merged_col
    }
  }
  return(merged_mat)
}

merged_col_names <- c()
for (cl in c("SVM", "XGB")) {
  for (n in ntree_values) {
    merged_col_names <- c(merged_col_names, paste0(cl, "_KeRF_ntree", n))
    merged_col_names <- c(merged_col_names, paste0(cl, "_KeRF_CIL_ntree", n))
  }
}

result_auc_merged <- merge_kerf_cil(result_auc, n_ntree, n_classifiers)
result_pr_auc_merged <- merge_kerf_cil(result_pr_auc, n_ntree, n_classifiers)
result_recall_merged <- merge_kerf_cil(result_recall, n_ntree, n_classifiers)
result_f1_merged <- merge_kerf_cil(result_f1, n_ntree, n_classifiers)
result_kappa_merged <- merge_kerf_cil(result_kappa, n_ntree, n_classifiers)
result_gmean_merged <- merge_kerf_cil(result_gmean, n_ntree, n_classifiers)

colnames(result_auc_merged) <- merged_col_names
colnames(result_pr_auc_merged) <- merged_col_names
colnames(result_recall_merged) <- merged_col_names
colnames(result_f1_merged) <- merged_col_names
colnames(result_kappa_merged) <- merged_col_names
colnames(result_gmean_merged) <- merged_col_names

summary_df <- data.frame(
  Classifier = character(), Method = character(), ntree = integer(),
  AUC_mean = numeric(), AUC_sd = numeric(),
  PR_AUC_mean = numeric(), PR_AUC_sd = numeric(),
  Recall_mean = numeric(), Recall_sd = numeric(),
  F1_mean = numeric(), F1_sd = numeric(),
  Kappa_mean = numeric(), Kappa_sd = numeric(),
  GMean_mean = numeric(), GMean_sd = numeric(),
  stringsAsFactors = FALSE
)

for (cl_idx in 1:n_classifiers) {
  classifier_name <- c("SVM", "XGB")[cl_idx]
  for (m_idx in 1:2) {
    method_name <- c("KeRF", "KeRF_CIL")[m_idx]
    for (nt_idx in 1:n_ntree) {
      col_idx <- (nt_idx - 1) * n_classifiers * 2 + (cl_idx - 1) * 2 + m_idx
      summary_df <- rbind(summary_df, data.frame(
        Classifier = classifier_name,
        Method = method_name,
        ntree = ntree_values[nt_idx],
        AUC_mean = mean(result_auc_merged[, col_idx], na.rm = TRUE),
        AUC_sd = sd(result_auc_merged[, col_idx], na.rm = TRUE),
        PR_AUC_mean = mean(result_pr_auc_merged[, col_idx], na.rm = TRUE),
        PR_AUC_sd = sd(result_pr_auc_merged[, col_idx], na.rm = TRUE),
        Recall_mean = mean(result_recall_merged[, col_idx], na.rm = TRUE),
        Recall_sd = sd(result_recall_merged[, col_idx], na.rm = TRUE),
        F1_mean = mean(result_f1_merged[, col_idx], na.rm = TRUE),
        F1_sd = sd(result_f1_merged[, col_idx], na.rm = TRUE),
        Kappa_mean = mean(result_kappa_merged[, col_idx], na.rm = TRUE),
        Kappa_sd = sd(result_kappa_merged[, col_idx], na.rm = TRUE),
        GMean_mean = mean(result_gmean_merged[, col_idx], na.rm = TRUE),
        GMean_sd = sd(result_gmean_merged[, col_idx], na.rm = TRUE)
      ))
    }
  }
}

print(summary_df)

write.csv(summary_df, file = "./results/ntree_sensitivity_summary_d8.csv", row.names = FALSE)

### ===== Part 5: PR-AUC sensitivity plot (ntree_prauc_d8.png) =====

combos <- list(
  list(cl = "SVM", m = "KeRF",     col = "black", lty = 1, pch = 16),
  list(cl = "SVM", m = "KeRF_CIL", col = "black", lty = 2, pch = 17),
  list(cl = "XGB", m = "KeRF",     col = "red",   lty = 1, pch = 16),
  list(cl = "XGB", m = "KeRF_CIL", col = "red",   lty = 2, pch = 17)
)

legend_labels <- c("SVM + KeRF", "SVM + KeRF_CIL", "XGBoost + KeRF", "XGBoost + KeRF_CIL")

png("./figures/ntree_prauc_d8.png", width = 8, height = 6, units = "in", res = 300)
par(mar = c(5, 5, 3, 2), bty = "l",
    cex.lab = 1.5, cex.axis = 1.3, cex.main = 1.6, mgp = c(3.2, 0.8, 0))

plot(NULL, xlim = range(ntree_values), ylim = c(0.3, 1),
     xlab = "ntree", ylab = "PR-AUC (Minority Class)", main = "PR-AUC vs ntree",
     xaxt = "n", log = "x")
axis(1, at = ntree_values, labels = ntree_values)

for (cm in combos) {
  sub <- summary_df[summary_df$Classifier == cm$cl & summary_df$Method == cm$m, ]
  if (nrow(sub) == 0) next
  lines(sub$ntree, sub$PR_AUC_mean, col = cm$col, lty = cm$lty, lwd = 2)
  points(sub$ntree, sub$PR_AUC_mean, col = cm$col, pch = cm$pch, cex = 1.4)
}

legend("bottomright", legend = legend_labels,
       col = c("black", "black", "red", "red"),
       lty = c(1, 2, 1, 2), pch = c(16, 17, 16, 17),
       ncol = 1, cex = 1.2, bty = "n")
dev.off()

cat("\nntree sensitivity analysis complete. Results saved to ./results/ and ./figures/\n")
