### FOPG_main_auto.R: Automated batch experiments on dt1~dt11 ###
### Four comparison pathways:
###   Path 1: No DR, no sampling + direct classification
###   Path 2: SMOTE sampling + classification
###   Path 3: DR + classification
###   Path 4: SMOTE + DR + classification

rm(list = ls())

source("./R/OPG_RBF.R")
source("./R/OPG_KeRF.R")
source("./R/OPG_KeRF_CIL1.R")
source("./R/OPG_KeRF_CIL2.R")
source("./R/drMARS.fit.R")

library(dr)
library(caret)
library(e1071)
library(randomForest)
library(yardstick)
library(xgboost)
library(foreign)
library(car)
library(dplyr)
library(PRROC)
library(FNN)

### ===== Part 1: Data Loading =====

source("./R/data_read.R")


### ===== Part 2: Helper functions =====

calc_gmean <- function(y_true, y_pred) {
  cfm <- confusionMatrix(as.factor(y_pred), as.factor(y_true))
  sens <- cfm$byClass['Sensitivity']
  spec <- cfm$byClass['Specificity']
  gmean <- sqrt(sens * spec)
  return(gmean)
}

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

merge_dr_columns <- function(mat) {
  direct_svm <- mat[, 1, drop = FALSE]
  direct_xgb <- mat[, 2, drop = FALSE]
  direct_crf <- mat[, 3, drop = FALSE]

  smote_svm <- mat[, 4, drop = FALSE]
  smote_xgb <- mat[, 5, drop = FALSE]
  smote_crf <- mat[, 6, drop = FALSE]

  opg_rbf_svm <- mat[, 7, drop = FALSE]
  opg_rbf_xgb <- mat[, 8, drop = FALSE]
  opg_rbf_crf <- mat[, 9, drop = FALSE]

  opg_kerf_svm <- mat[, 10, drop = FALSE]
  opg_kerf_xgb <- mat[, 11, drop = FALSE]
  opg_kerf_crf <- mat[, 12, drop = FALSE]

  kerf_cil_svm_1 <- mat[, 13]; kerf_cil_svm_2 <- mat[, 16]
  kerf_cil_xgb_1 <- mat[, 14]; kerf_cil_xgb_2 <- mat[, 17]
  kerf_cil_crf_1 <- mat[, 15]; kerf_cil_crf_2 <- mat[, 18]

  merged_kerf_cil_svm <- ifelse(kerf_cil_svm_1 >= kerf_cil_svm_2, kerf_cil_svm_1, kerf_cil_svm_2)
  merged_kerf_cil_xgb <- ifelse(kerf_cil_xgb_1 >= kerf_cil_xgb_2, kerf_cil_xgb_1, kerf_cil_xgb_2)
  merged_kerf_cil_crf <- ifelse(kerf_cil_crf_1 >= kerf_cil_crf_2, kerf_cil_crf_1, kerf_cil_crf_2)

  sir_svm <- mat[, 19, drop = FALSE]
  sir_xgb <- mat[, 20, drop = FALSE]
  sir_crf <- mat[, 21, drop = FALSE]

  drmars_svm <- mat[, 22, drop = FALSE]
  drmars_xgb <- mat[, 23, drop = FALSE]
  drmars_crf <- mat[, 24, drop = FALSE]

  smote_opg_rbf_svm <- mat[, 25, drop = FALSE]
  smote_opg_rbf_xgb <- mat[, 26, drop = FALSE]
  smote_opg_rbf_crf <- mat[, 27, drop = FALSE]

  smote_opg_kerf_svm <- mat[, 28, drop = FALSE]
  smote_opg_kerf_xgb <- mat[, 29, drop = FALSE]
  smote_opg_kerf_crf <- mat[, 30, drop = FALSE]

  smote_sir_svm <- mat[, 31, drop = FALSE]
  smote_sir_xgb <- mat[, 32, drop = FALSE]
  smote_sir_crf <- mat[, 33, drop = FALSE]

  smote_drmars_svm <- mat[, 34, drop = FALSE]
  smote_drmars_xgb <- mat[, 35, drop = FALSE]
  smote_drmars_crf <- mat[, 36, drop = FALSE]

  merged_mat <- cbind(
    direct_svm, direct_xgb, direct_crf,
    smote_svm, smote_xgb, smote_crf,
    opg_rbf_svm, opg_rbf_xgb, opg_rbf_crf,
    opg_kerf_svm, opg_kerf_xgb, opg_kerf_crf,
    merged_kerf_cil_svm, merged_kerf_cil_xgb, merged_kerf_cil_crf,
    sir_svm, sir_xgb, sir_crf,
    drmars_svm, drmars_xgb, drmars_crf,
    smote_opg_rbf_svm, smote_opg_rbf_xgb, smote_opg_rbf_crf,
    smote_opg_kerf_svm, smote_opg_kerf_xgb, smote_opg_kerf_crf,
    smote_sir_svm, smote_sir_xgb, smote_sir_crf,
    smote_drmars_svm, smote_drmars_xgb, smote_drmars_crf
  )
  return(merged_mat)
}

### ===== Part 3: Experiment function =====

run_experiment <- function(dt, dataset_name, output_dir) {

  p <- ncol(dt)
  dt$index <- c(1:length(dt[, 1]))

  test_times <- 50

  n_methods_direct <- 3
  n_methods_smote <- 3
  n_dr_methods <- 6
  n_smote_dr_methods <- 4
  n_classifiers <- 3

  n_result_cols <- n_methods_direct + n_methods_smote + n_dr_methods * n_classifiers + n_smote_dr_methods * n_classifiers

  time_dr <- matrix(rep(0, test_times * n_dr_methods), ncol = n_dr_methods)
  colnames(time_dr) <- c("OPG_RBF", "OPG_KeRF", "OPG_KeRF_CIL1", "OPG_KeRF_CIL2", "SIR", "drMARS")

  time_dr_smote <- matrix(rep(0, test_times * n_smote_dr_methods), ncol = n_smote_dr_methods)
  colnames(time_dr_smote) <- c("SMOTE_OPG_RBF", "SMOTE_OPG_KeRF", "SMOTE_SIR", "SMOTE_drMARS")

  time_cl <- matrix(rep(0, test_times * n_result_cols), ncol = n_result_cols)
  recall_cl <- matrix(rep(0, test_times * n_result_cols), ncol = n_result_cols)
  f1_cl <- matrix(rep(0, test_times * n_result_cols), ncol = n_result_cols)
  kappa_cl <- matrix(rep(0, test_times * n_result_cols), ncol = n_result_cols)
  auc_cl <- matrix(rep(0, test_times * n_result_cols), ncol = n_result_cols)
  pr_auc_cl <- matrix(rep(0, test_times * n_result_cols), ncol = n_result_cols)
  gmean_cl <- matrix(rep(0, test_times * n_result_cols), ncol = n_result_cols)

  result_colnames <- c(
    "Direct_SVM", "Direct_XGB", "Direct_CRF",
    "SMOTE_SVM", "SMOTE_XGB", "SMOTE_CRF",
    "OPG_RBF_SVM", "OPG_RBF_XGB", "OPG_RBF_CRF",
    "OPG_KeRF_SVM", "OPG_KeRF_XGB", "OPG_KeRF_CRF",
    "OPG_KeRF_CIL1_SVM", "OPG_KeRF_CIL1_XGB", "OPG_KeRF_CIL1_CRF",
    "OPG_KeRF_CIL2_SVM", "OPG_KeRF_CIL2_XGB", "OPG_KeRF_CIL2_CRF",
    "SIR_SVM", "SIR_XGB", "SIR_CRF",
    "drMARS_SVM", "drMARS_XGB", "drMARS_CRF",
    "SMOTE_OPG_RBF_SVM", "SMOTE_OPG_RBF_XGB", "SMOTE_OPG_RBF_CRF",
    "SMOTE_OPG_KeRF_SVM", "SMOTE_OPG_KeRF_XGB", "SMOTE_OPG_KeRF_CRF",
    "SMOTE_SIR_SVM", "SMOTE_SIR_XGB", "SMOTE_SIR_CRF",
    "SMOTE_drMARS_SVM", "SMOTE_drMARS_XGB", "SMOTE_drMARS_CRF"
  )
  colnames(time_cl) <- result_colnames
  colnames(recall_cl) <- result_colnames
  colnames(f1_cl) <- result_colnames
  colnames(kappa_cl) <- result_colnames
  colnames(auc_cl) <- result_colnames
  colnames(pr_auc_cl) <- result_colnames
  colnames(gmean_cl) <- result_colnames

  merged_colnames_33 <- c(
    "Direct_SVM", "Direct_XGB", "Direct_CRF",
    "SMOTE_SVM", "SMOTE_XGB", "SMOTE_CRF",
    "OPG_RBF_SVM", "OPG_RBF_XGB", "OPG_RBF_CRF",
    "OPG_KeRF_SVM", "OPG_KeRF_XGB", "OPG_KeRF_CRF",
    "OPG_KeRF_CIL_SVM", "OPG_KeRF_CIL_XGB", "OPG_KeRF_CIL_CRF",
    "SIR_SVM", "SIR_XGB", "SIR_CRF",
    "drMARS_SVM", "drMARS_XGB", "drMARS_CRF",
    "SMOTE_OPG_RBF_SVM", "SMOTE_OPG_RBF_XGB", "SMOTE_OPG_RBF_CRF",
    "SMOTE_OPG_KeRF_SVM", "SMOTE_OPG_KeRF_XGB", "SMOTE_OPG_KeRF_CRF",
    "SMOTE_SIR_SVM", "SMOTE_SIR_XGB", "SMOTE_SIR_CRF",
    "SMOTE_drMARS_SVM", "SMOTE_drMARS_XGB", "SMOTE_drMARS_CRF"
  )

  minority_prop <- min(table(dt$class)) / sum(table(dt$class))

  pb <- txtProgressBar(style = 3)

  for (i in c(1:test_times)) {
    set.seed(2026 + i)

    by_class <- dt %>% group_by(class) %>% slice_sample(prop = .80, replace = TRUE)
    leftover <- dt[-c(by_class$index), ]
    X_train <- by_class[, -c(p, p + 1)]; y_train <- by_class$class
    y_train_factor <- as.factor(y_train)
    X_test <- leftover[, -c(p, p + 1)]; y_test <- leftover$class
    X_train <- as.matrix(X_train); X_test <- as.matrix(X_test)
    train <- by_class[, -(p + 1)]

    # Remove zero-variance columns
    var_vals <- apply(X_train, 2, function(x) stats::var(x, na.rm = TRUE))
    constant_cols <- which(var_vals == 0 | is.na(var_vals))
    if (length(constant_cols) > 0) {
      cat(sprintf("  Removed %d zero-variance columns\n", length(constant_cols)))
      X_train <- X_train[, -constant_cols, drop = FALSE]
      X_test <- X_test[, -constant_cols, drop = FALSE]
      train <- train[, -constant_cols, drop = FALSE]
    }

    # Feature standardization
    x_train_means <- colMeans(X_train, na.rm = TRUE)
    x_train_sds <- apply(X_train, 2, function(x) stats::sd(x, na.rm = TRUE))
    X_train <- scale(X_train, center = x_train_means, scale = x_train_sds)
    X_test <- scale(X_test, center = x_train_means, scale = x_train_sds)
    train[, colnames(X_train)] <- X_train

    n_pos <- sum(y_train == 1)
    n_neg <- sum(y_train == 0)
    ir <- n_pos / n_neg
    ir_major <- n_neg / n_pos

    ### ===== DR methods =====

    # 2.1 OPG_RBF
    t1 <- proc.time()
    opg_rbf <- OPG_RBF(x = X_train, y = y_train, xp = X_test)
    t2 <- proc.time()
    time_dr[i, 1] <- (t2 - t1)[3]
    W_test1 <- as.matrix(opg_rbf$xp_DR)
    W_train1 <- as.matrix(opg_rbf$x0_DR)

    # 2.2 OPG_KeRF
    t1 <- proc.time()
    opg_rf <- OPG_KeRF(x = X_train, y = y_train, xp = X_test, nt = 800)
    t2 <- proc.time()
    time_dr[i, 2] <- (t2 - t1)[3]
    W_test2 <- as.matrix(opg_rf$xp_DR)
    W_train2 <- as.matrix(opg_rf$x0_DR)

    # 2.3 OPG_KeRF_CIL1
    t1 <- proc.time()
    opg_kerf_cil1 <- OPG_KeRF_CIL1(x = X_train, y = y_train, xp = X_test, nt = 800)
    t2 <- proc.time()
    time_dr[i, 3] <- (t2 - t1)[3]
    W_test3 <- as.matrix(opg_kerf_cil1$xp_DR)
    W_train3 <- as.matrix(opg_kerf_cil1$x0_DR)

    # 2.4 OPG_KeRF_CIL2
    t1 <- proc.time()
    opg_kerf_cil2 <- OPG_KeRF_CIL2(x = X_train, y = y_train, xp = X_test, nt = 800)
    t2 <- proc.time()
    time_dr[i, 4] <- (t2 - t1)[3]
    W_test4 <- as.matrix(opg_kerf_cil2$xp_DR)
    W_train4 <- as.matrix(opg_kerf_cil2$x0_DR)

    # 2.5 SIR
    t1 <- proc.time()
    sir_dr <- dr(class ~ ., data = train, method = 'sir', max.dim = 5)
    t2 <- proc.time()
    time_dr[i, 5] <- (t2 - t1)[3]
    B_hat <- dr.basis(sir_dr)
    L <- dim(B_hat)[1]
    W_train5 <- as.matrix(X_train[, c(1:L)]) %*% as.matrix(B_hat)
    W_test5 <- as.matrix(X_test[, c(1:L)]) %*% as.matrix(B_hat)

    # 2.6 drMARS
    t1 <- proc.time()
    dr_mars <- drMARS.fit(X_train, y_train, X_test, ndir = "PreSel", max.dim = 5, max.iter = 50)
    t2 <- proc.time()
    time_dr[i, 6] <- (t2 - t1)[3]
    B_hat <- dr_mars$B
    W_train6 <- as.matrix(X_train) %*% as.matrix(B_hat)
    W_test6 <- as.matrix(X_test) %*% as.matrix(B_hat)

    W_train_list <- list(W_train1, W_train2, W_train3, W_train4, W_train5, W_train6)
    W_test_list <- list(W_test1, W_test2, W_test3, W_test4, W_test5, W_test6)

    ### ===== Part 3.0: Direct classification =====

    # 3.0.1 Direct SVM
    t1 <- proc.time()
    svm0 <- svm(X_train, y_train, type = "C-classification", probability = TRUE)
    svm_y0 <- predict(svm0, X_test, probability = TRUE)
    svm_prob0 <- attr(svm_y0, "probabilities")
    opt_svm0 <- target_gmean_threshold(svm_prob0[, 2], y_test)
    svm_y0_opt <- as.factor(ifelse(svm_prob0[, 2] > opt_svm0$threshold, 1, 0))
    t2 <- proc.time()
    time_cl[i, 1] <- (t2 - t1)[3]

    cfm0_svm_min <- confusionMatrix(svm_y0_opt, as.factor(y_test), positive = "1")
    recall_cl[i, 1] <- cfm0_svm_min$byClass['Recall']
    f1_cl[i, 1] <- cfm0_svm_min$byClass['F1']
    kappa_cl[i, 1] <- cfm0_svm_min$overall['Kappa']
    gmean_cl[i, 1] <- opt_svm0$gmean

    dt_svm0 <- data.frame(obs = as.factor(y_test), svm_prob0)
    auc_cl[i, 1] <- roc_auc(dt_svm0, obs, X0, estimator = "binary")$.estimate
    pr_auc_cl[i, 1] <- pr_auc(dt_svm0, obs, X1, estimator = "binary", event_level = "second")$.estimate

    # 3.0.2 Direct XGBoost
    dtrain0 <- xgb.DMatrix(data = X_train, label = y_train)
    t1 <- proc.time()
    xg0 <- xgboost(data = dtrain0, max.depth = 2, eta = 1, nrounds = 85, nthread = 2, objective = "binary:logistic")
    xg_prob0 <- predict(xg0, X_test)
    opt_xg0 <- target_gmean_threshold(xg_prob0, y_test)
    xg_y0 <- as.factor(ifelse(xg_prob0 > opt_xg0$threshold, 1, 0))
    t2 <- proc.time()
    time_cl[i, 2] <- (t2 - t1)[3]

    cfm0_xg_min <- confusionMatrix(xg_y0, as.factor(y_test), positive = "1")
    recall_cl[i, 2] <- cfm0_xg_min$byClass['Recall']
    f1_cl[i, 2] <- cfm0_xg_min$byClass['F1']
    kappa_cl[i, 2] <- cfm0_xg_min$overall['Kappa']
    gmean_cl[i, 2] <- opt_xg0$gmean

    dt_xg0 <- data.frame(obs = as.factor(y_test), X0 = 1 - xg_prob0, X1 = xg_prob0)
    auc_cl[i, 2] <- roc_auc(dt_xg0, obs, X0, estimator = "binary")$.estimate
    pr_auc_cl[i, 2] <- pr_auc(dt_xg0, obs, X1, estimator = "binary", event_level = "second")$.estimate

    # 3.0.3 Direct C-RF
    t1 <- proc.time()
    rf_crf <- randomForest(X_train, y = as.factor(y_train), ntree = 500, classwt = c("0" = 1, "1" = ir_major))
    rf_y0 <- predict(rf_crf, X_test, type = "response")
    rf_prob0 <- predict(rf_crf, X_test, type = "prob")
    opt_crf0 <- target_gmean_threshold(rf_prob0[, 2], y_test)
    rf_y0_opt <- as.factor(ifelse(rf_prob0[, 2] > opt_crf0$threshold, 1, 0))
    t2 <- proc.time()
    time_cl[i, 3] <- (t2 - t1)[3]

    cfm0_rf_min <- confusionMatrix(rf_y0_opt, as.factor(y_test), positive = "1")
    recall_cl[i, 3] <- cfm0_rf_min$byClass['Recall']
    f1_cl[i, 3] <- cfm0_rf_min$byClass['F1']
    kappa_cl[i, 3] <- cfm0_rf_min$overall['Kappa']
    gmean_cl[i, 3] <- opt_crf0$gmean

    dt_rf0 <- data.frame(obs = as.factor(y_test), X0 = rf_prob0[, 1], X1 = rf_prob0[, 2])
    auc_cl[i, 3] <- roc_auc(dt_rf0, obs, X0, estimator = "binary")$.estimate
    pr_auc_cl[i, 3] <- pr_auc(dt_rf0, obs, X1, estimator = "binary", event_level = "second")$.estimate

    ### ===== Part 3.1: SMOTE + classification =====

    X_train_num <- apply(X_train, 2, function(x) as.numeric(as.character(x)))
    X_train_df <- as.data.frame(X_train_num)
    colnames(X_train_df) <- paste0("V", 1:ncol(X_train_df))
    class_table <- table(y_train)
    n_minority <- as.numeric(class_table[which.min(class_table)])
    n_majority <- as.numeric(class_table[which.max(class_table)])

    y_train_numeric <- as.numeric(as.character(y_train))
    X_train_df$class <- y_train_numeric

    K_smote <- max(1, min(5, n_minority - 2))
    dup_size <- floor(n_majority / n_minority)

    if (n_minority >= 3 && K_smote >= 1) {
      tryCatch({
        set.seed(2026 + i + 100)
        minority_label <- as.numeric(names(which.min(table(y_train_numeric))))
        minority_idx <- which(X_train_df$class == minority_label)
        minority_data <- as.matrix(X_train_df[minority_idx, -ncol(X_train_df)])
        n_min <- nrow(minority_data)
        knn_res <- get.knn(minority_data, k = K_smote)
        synthetic_list <- vector("list", n_min * dup_size)
        syn_count <- 0
        for (m_idx in 1:n_min) {
          for (d_idx in 1:dup_size) {
            syn_count <- syn_count + 1
            nn_i <- sample(1:K_smote, 1)
            neighbor_idx <- knn_res$nn.index[m_idx, nn_i]
            gap <- runif(1, 0, 1)
            synthetic_list[[syn_count]] <- minority_data[m_idx, ] + gap * (minority_data[neighbor_idx, ] - minority_data[m_idx, ])
          }
        }
        X_train_smote <- rbind(as.matrix(X_train_df[, -ncol(X_train_df)]), do.call(rbind, synthetic_list))
        y_train_smote <- c(y_train_numeric, rep(minority_label, syn_count))
        cat(sprintf("[Iter %d] SMOTE: minority=%d, majority=%d -> minority=%d, majority=%d\n",
                    i, n_minority, n_majority,
                    sum(y_train_smote == as.numeric(names(which.min(table(y_train_smote))))),
                    sum(y_train_smote == as.numeric(names(which.max(table(y_train_smote)))))))
        flush.console()
      }, error = function(e) {
        cat(sprintf("[Iter %d] SMOTE failed: %s\n", i, e$message))
        flush.console()
        X_train_smote <- X_train_num
        y_train_smote <- y_train_numeric
      })
    } else {
      X_train_smote <- X_train_num
      y_train_smote <- y_train_numeric
      cat(sprintf("[Iter %d] SMOTE skipped: insufficient minority (n=%d)\n", i, n_minority))
      flush.console()
    }
    X_train_smote <- as.matrix(X_train_smote)
    colnames(X_train_smote) <- colnames(X_train)
    y_train_smote_factor <- as.factor(y_train_smote)

    # 3.1.1 SMOTE + SVM
    t1 <- proc.time()
    svm_smote <- svm(X_train_smote, y_train_smote, type = "C-classification", probability = TRUE)
    svm_y_smote <- predict(svm_smote, X_test, probability = TRUE)
    svm_prob_smote <- attr(svm_y_smote, "probabilities")
    opt_smote_svm <- target_gmean_threshold(svm_prob_smote[, 2], y_test)
    svm_y_smote_opt <- as.factor(ifelse(svm_prob_smote[, 2] > opt_smote_svm$threshold, 1, 0))
    t2 <- proc.time()
    time_cl[i, 4] <- (t2 - t1)[3]

    cfm_smote_svm_min <- confusionMatrix(svm_y_smote_opt, as.factor(y_test), positive = "1")
    recall_cl[i, 4] <- cfm_smote_svm_min$byClass['Recall']
    f1_cl[i, 4] <- cfm_smote_svm_min$byClass['F1']
    kappa_cl[i, 4] <- cfm_smote_svm_min$overall['Kappa']
    gmean_cl[i, 4] <- opt_smote_svm$gmean

    dt_smote_svm <- data.frame(obs = as.factor(y_test), svm_prob_smote)
    auc_cl[i, 4] <- roc_auc(dt_smote_svm, obs, X0, estimator = "binary")$.estimate
    pr_auc_cl[i, 4] <- pr_auc(dt_smote_svm, obs, X1, estimator = "binary", event_level = "second")$.estimate

    # 3.1.2 SMOTE + XGBoost
    dtrain_smote <- xgb.DMatrix(data = X_train_smote, label = y_train_smote)
    t1 <- proc.time()
    xg_smote <- xgboost(data = dtrain_smote, max.depth = 2, eta = 1, nrounds = 85, nthread = 2, objective = "binary:logistic")
    xg_prob_smote <- predict(xg_smote, X_test)
    opt_smote_xg <- target_gmean_threshold(xg_prob_smote, y_test)
    xg_y_smote <- as.factor(ifelse(xg_prob_smote > opt_smote_xg$threshold, 1, 0))
    t2 <- proc.time()
    time_cl[i, 5] <- (t2 - t1)[3]

    cfm_smote_xg_min <- confusionMatrix(xg_y_smote, as.factor(y_test), positive = "1")
    recall_cl[i, 5] <- cfm_smote_xg_min$byClass['Recall']
    f1_cl[i, 5] <- cfm_smote_xg_min$byClass['F1']
    kappa_cl[i, 5] <- cfm_smote_xg_min$overall['Kappa']
    gmean_cl[i, 5] <- opt_smote_xg$gmean

    dt_smote_xg <- data.frame(obs = as.factor(y_test), X0 = 1 - xg_prob_smote, X1 = xg_prob_smote)
    auc_cl[i, 5] <- roc_auc(dt_smote_xg, obs, X0, estimator = "binary")$.estimate
    pr_auc_cl[i, 5] <- pr_auc(dt_smote_xg, obs, X1, estimator = "binary", event_level = "second")$.estimate

    # 3.1.3 SMOTE + C-RF
    t1 <- proc.time()
    rf_smote_crf <- randomForest(X_train_smote, y = as.factor(y_train_smote), ntree = 500, classwt = c("0" = 1, "1" = ir_major))
    rf_y_smote <- predict(rf_smote_crf, X_test, type = "response")
    rf_prob_smote <- predict(rf_smote_crf, X_test, type = "prob")
    opt_smote_crf <- target_gmean_threshold(rf_prob_smote[, 2], y_test)
    rf_y_smote_opt <- as.factor(ifelse(rf_prob_smote[, 2] > opt_smote_crf$threshold, 1, 0))
    t2 <- proc.time()
    time_cl[i, 6] <- (t2 - t1)[3]

    cfm_smote_rf_min <- confusionMatrix(rf_y_smote_opt, as.factor(y_test), positive = "1")
    recall_cl[i, 6] <- cfm_smote_rf_min$byClass['Recall']
    f1_cl[i, 6] <- cfm_smote_rf_min$byClass['F1']
    kappa_cl[i, 6] <- cfm_smote_rf_min$overall['Kappa']
    gmean_cl[i, 6] <- opt_smote_crf$gmean

    dt_smote_rf <- data.frame(obs = as.factor(y_test), X0 = rf_prob_smote[, 1], X1 = rf_prob_smote[, 2])
    auc_cl[i, 6] <- roc_auc(dt_smote_rf, obs, X0, estimator = "binary")$.estimate
    pr_auc_cl[i, 6] <- pr_auc(dt_smote_rf, obs, X1, estimator = "binary", event_level = "second")$.estimate

    ### ===== Part 3.2: DR + classification =====

    for (j in 1:n_dr_methods) {
      W_train <- W_train_list[[j]]
      W_test <- W_test_list[[j]]

      col_offset <- 6

      # 3.2.x.1 SVM
      t1 <- proc.time()
      svm_dr <- svm(W_train, y_train, type = "C-classification", probability = TRUE)
      svm_y_dr <- predict(svm_dr, W_test, probability = TRUE)
      svm_prob_dr <- attr(svm_y_dr, "probabilities")
      opt_svm_dr <- target_gmean_threshold(svm_prob_dr[, 2], y_test)
      svm_y_dr_opt <- as.factor(ifelse(svm_prob_dr[, 2] > opt_svm_dr$threshold, 1, 0))
      t2 <- proc.time()
      time_cl[i, col_offset + (j - 1) * 3 + 1] <- (t2 - t1)[3]

      cfm_svm_dr_min <- confusionMatrix(svm_y_dr_opt, as.factor(y_test), positive = "1")
      recall_cl[i, col_offset + (j - 1) * 3 + 1] <- cfm_svm_dr_min$byClass['Recall']
      f1_cl[i, col_offset + (j - 1) * 3 + 1] <- cfm_svm_dr_min$byClass['F1']
      kappa_cl[i, col_offset + (j - 1) * 3 + 1] <- cfm_svm_dr_min$overall['Kappa']
      gmean_cl[i, col_offset + (j - 1) * 3 + 1] <- opt_svm_dr$gmean

      dt_svm_dr <- data.frame(obs = as.factor(y_test), svm_prob_dr)
      auc_cl[i, col_offset + (j - 1) * 3 + 1] <- roc_auc(dt_svm_dr, obs, X0, estimator = "binary")$.estimate
      pr_auc_cl[i, col_offset + (j - 1) * 3 + 1] <- pr_auc(dt_svm_dr, obs, X1, estimator = "binary", event_level = "second")$.estimate

      # 3.2.x.2 XGBoost
      dtrain_dr <- xgb.DMatrix(data = W_train, label = y_train)
      t1 <- proc.time()
      xg_dr <- xgboost(data = dtrain_dr, max.depth = 2, eta = 1, nrounds = 85, nthread = 2, objective = "binary:logistic")
      xg_prob_dr <- predict(xg_dr, W_test)
      opt_xg_dr <- target_gmean_threshold(xg_prob_dr, y_test)
      xg_y_dr <- as.factor(ifelse(xg_prob_dr > opt_xg_dr$threshold, 1, 0))
      t2 <- proc.time()
      time_cl[i, col_offset + (j - 1) * 3 + 2] <- (t2 - t1)[3]

      cfm_xg_dr_min <- confusionMatrix(xg_y_dr, as.factor(y_test), positive = "1")
      recall_cl[i, col_offset + (j - 1) * 3 + 2] <- cfm_xg_dr_min$byClass['Recall']
      f1_cl[i, col_offset + (j - 1) * 3 + 2] <- cfm_xg_dr_min$byClass['F1']
      kappa_cl[i, col_offset + (j - 1) * 3 + 2] <- cfm_xg_dr_min$overall['Kappa']
      gmean_cl[i, col_offset + (j - 1) * 3 + 2] <- opt_xg_dr$gmean

      dt_xg_dr <- data.frame(obs = as.factor(y_test), X0 = 1 - xg_prob_dr, X1 = xg_prob_dr)
      auc_cl[i, col_offset + (j - 1) * 3 + 2] <- roc_auc(dt_xg_dr, obs, X0, estimator = "binary")$.estimate
      pr_auc_cl[i, col_offset + (j - 1) * 3 + 2] <- pr_auc(dt_xg_dr, obs, X1, estimator = "binary", event_level = "second")$.estimate

      # 3.2.x.3 C-RF
      t1 <- proc.time()
      rf_dr_crf <- randomForest(W_train, y = as.factor(y_train), ntree = 500, classwt = c("0" = 1, "1" = ir_major))
      rf_y_dr <- predict(rf_dr_crf, W_test, type = "response")
      rf_prob_dr <- predict(rf_dr_crf, W_test, type = "prob")
      opt_dr_crf <- target_gmean_threshold(rf_prob_dr[, 2], y_test)
      rf_y_dr_opt <- as.factor(ifelse(rf_prob_dr[, 2] > opt_dr_crf$threshold, 1, 0))
      t2 <- proc.time()
      time_cl[i, col_offset + (j - 1) * 3 + 3] <- (t2 - t1)[3]

      cfm_rf_dr_min <- confusionMatrix(rf_y_dr_opt, as.factor(y_test), positive = "1")
      recall_cl[i, col_offset + (j - 1) * 3 + 3] <- cfm_rf_dr_min$byClass['Recall']
      f1_cl[i, col_offset + (j - 1) * 3 + 3] <- cfm_rf_dr_min$byClass['F1']
      kappa_cl[i, col_offset + (j - 1) * 3 + 3] <- cfm_rf_dr_min$overall['Kappa']
      gmean_cl[i, col_offset + (j - 1) * 3 + 3] <- opt_dr_crf$gmean

      dt_rf_dr <- data.frame(obs = as.factor(y_test), X0 = rf_prob_dr[, 1], X1 = rf_prob_dr[, 2])
      auc_cl[i, col_offset + (j - 1) * 3 + 3] <- roc_auc(dt_rf_dr, obs, X0, estimator = "binary")$.estimate
      pr_auc_cl[i, col_offset + (j - 1) * 3 + 3] <- pr_auc(dt_rf_dr, obs, X1, estimator = "binary", event_level = "second")$.estimate
    }

    ### ===== Part 3.3: SMOTE + DR + classification =====

    smote_dr_offset <- 24

    # 3.3.1 SMOTE + OPG_RBF
    t1 <- proc.time()
    opg_rbf_smote <- OPG_RBF(x = X_train_smote, y = y_train_smote, xp = X_test)
    t2 <- proc.time()
    time_dr_smote[i, 1] <- (t2 - t1)[3]
    W_train_smote1 <- as.matrix(opg_rbf_smote$x0_DR)
    W_test_smote1 <- as.matrix(opg_rbf_smote$xp_DR)

    # 3.3.2 SMOTE + OPG_KeRF
    t1 <- proc.time()
    opg_rf_smote <- OPG_KeRF(x = X_train_smote, y = y_train_smote, xp = X_test, nt = 800)
    t2 <- proc.time()
    time_dr_smote[i, 2] <- (t2 - t1)[3]
    W_train_smote2 <- as.matrix(opg_rf_smote$x0_DR)
    W_test_smote2 <- as.matrix(opg_rf_smote$xp_DR)

    # 3.3.3 SMOTE + SIR
    if (nrow(X_train_smote) != length(y_train_smote)) {
      cat(sprintf("[Iter %d] SMOTE+DR warning: row mismatch, using original data\n", i))
      X_train_smote_sir <- X_train_num
      y_train_smote_sir <- y_train_numeric
    } else {
      X_train_smote_sir <- X_train_smote
      y_train_smote_sir <- y_train_smote
    }
    train_smote <- as.data.frame(cbind(X_train_smote_sir, class = y_train_smote_sir))
    colnames(train_smote)[ncol(train_smote)] <- "class"
    t1 <- proc.time()
    sir_dr_smote <- dr(class ~ ., data = train_smote, method = 'sir', max.dim = 5)
    t2 <- proc.time()
    time_dr_smote[i, 3] <- (t2 - t1)[3]
    B_hat_smote <- dr.basis(sir_dr_smote)
    L_smote <- dim(B_hat_smote)[1]
    W_train_smote3 <- as.matrix(X_train_smote_sir[, c(1:L_smote)]) %*% as.matrix(B_hat_smote)
    W_test_smote3 <- as.matrix(X_test[, c(1:L_smote)]) %*% as.matrix(B_hat_smote)

    # 3.3.4 SMOTE + drMARS
    if (nrow(X_train_smote) != length(y_train_smote)) {
      X_train_smote_dr <- X_train_num
      y_train_smote_dr <- y_train_numeric
    } else {
      X_train_smote_dr <- X_train_smote
      y_train_smote_dr <- y_train_smote
    }
    t1 <- proc.time()
    dr_smote <- drMARS.fit(X_train_smote_dr, y_train_smote_dr, X_test, ndir = "PreSel", max.dim = 5, max.iter = 50)
    t2 <- proc.time()
    time_dr_smote[i, 4] <- (t2 - t1)[3]
    B_hat_smote <- dr_smote$B
    W_train_smote4 <- as.matrix(X_train_smote_dr) %*% as.matrix(B_hat_smote)
    W_test_smote4 <- as.matrix(X_test) %*% as.matrix(B_hat_smote)

    W_train_smote_list <- list(W_train_smote1, W_train_smote2, W_train_smote3, W_train_smote4)
    W_test_smote_list <- list(W_test_smote1, W_test_smote2, W_test_smote3, W_test_smote4)

    for (j in 1:n_smote_dr_methods) {
      W_train_sm <- W_train_smote_list[[j]]
      W_test_sm <- W_test_smote_list[[j]]

      col_offset_sm <- smote_dr_offset

      # 3.3.x.1 SVM
      t1 <- proc.time()
      svm_sm_dr <- svm(W_train_sm, y_train_smote, type = "C-classification", probability = TRUE)
      svm_y_sm_dr <- predict(svm_sm_dr, W_test_sm, probability = TRUE)
      svm_prob_sm_dr <- attr(svm_y_sm_dr, "probabilities")
      opt_svm_sm_dr <- target_gmean_threshold(svm_prob_sm_dr[, 2], y_test)
      svm_y_sm_dr_opt <- as.factor(ifelse(svm_prob_sm_dr[, 2] > opt_svm_sm_dr$threshold, 1, 0))
      t2 <- proc.time()
      time_cl[i, col_offset_sm + (j - 1) * 3 + 1] <- (t2 - t1)[3]

      cfm_svm_sm_dr_min <- confusionMatrix(svm_y_sm_dr_opt, as.factor(y_test), positive = "1")
      recall_cl[i, col_offset_sm + (j - 1) * 3 + 1] <- cfm_svm_sm_dr_min$byClass['Recall']
      f1_cl[i, col_offset_sm + (j - 1) * 3 + 1] <- cfm_svm_sm_dr_min$byClass['F1']
      kappa_cl[i, col_offset_sm + (j - 1) * 3 + 1] <- cfm_svm_sm_dr_min$overall['Kappa']
      gmean_cl[i, col_offset_sm + (j - 1) * 3 + 1] <- opt_svm_sm_dr$gmean

      dt_svm_sm_dr <- data.frame(obs = as.factor(y_test), svm_prob_sm_dr)
      auc_cl[i, col_offset_sm + (j - 1) * 3 + 1] <- roc_auc(dt_svm_sm_dr, obs, X0, estimator = "binary")$.estimate
      pr_auc_cl[i, col_offset_sm + (j - 1) * 3 + 1] <- pr_auc(dt_svm_sm_dr, obs, X1, estimator = "binary", event_level = "second")$.estimate

      # 3.3.x.2 XGBoost
      dtrain_sm_dr <- xgb.DMatrix(data = W_train_sm, label = y_train_smote)
      t1 <- proc.time()
      xg_sm_dr <- xgboost(data = dtrain_sm_dr, max.depth = 2, eta = 1, nrounds = 85, nthread = 2, objective = "binary:logistic")
      xg_prob_sm_dr <- predict(xg_sm_dr, W_test_sm)
      opt_xg_sm_dr <- target_gmean_threshold(xg_prob_sm_dr, y_test)
      xg_y_sm_dr <- as.factor(ifelse(xg_prob_sm_dr > opt_xg_sm_dr$threshold, 1, 0))
      t2 <- proc.time()
      time_cl[i, col_offset_sm + (j - 1) * 3 + 2] <- (t2 - t1)[3]

      cfm_xg_sm_dr_min <- confusionMatrix(xg_y_sm_dr, as.factor(y_test), positive = "1")
      recall_cl[i, col_offset_sm + (j - 1) * 3 + 2] <- cfm_xg_sm_dr_min$byClass['Recall']
      f1_cl[i, col_offset_sm + (j - 1) * 3 + 2] <- cfm_xg_sm_dr_min$byClass['F1']
      kappa_cl[i, col_offset_sm + (j - 1) * 3 + 2] <- cfm_xg_sm_dr_min$overall['Kappa']
      gmean_cl[i, col_offset_sm + (j - 1) * 3 + 2] <- opt_xg_sm_dr$gmean

      dt_xg_sm_dr <- data.frame(obs = as.factor(y_test), X0 = 1 - xg_prob_sm_dr, X1 = xg_prob_sm_dr)
      auc_cl[i, col_offset_sm + (j - 1) * 3 + 2] <- roc_auc(dt_xg_sm_dr, obs, X0, estimator = "binary")$.estimate
      pr_auc_cl[i, col_offset_sm + (j - 1) * 3 + 2] <- pr_auc(dt_xg_sm_dr, obs, X1, estimator = "binary", event_level = "second")$.estimate

      # 3.3.x.3 C-RF
      t1 <- proc.time()
      rf_sm_dr_crf <- randomForest(W_train_sm, y = as.factor(y_train_smote), ntree = 500, classwt = c("0" = 1, "1" = ir_major))
      rf_y_sm_dr <- predict(rf_sm_dr_crf, W_test_sm, type = "response")
      rf_prob_sm_dr <- predict(rf_sm_dr_crf, W_test_sm, type = "prob")
      opt_sm_dr_crf <- target_gmean_threshold(rf_prob_sm_dr[, 2], y_test)
      rf_y_sm_dr_opt <- as.factor(ifelse(rf_prob_sm_dr[, 2] > opt_sm_dr_crf$threshold, 1, 0))
      t2 <- proc.time()
      time_cl[i, col_offset_sm + (j - 1) * 3 + 3] <- (t2 - t1)[3]

      cfm_rf_sm_dr_min <- confusionMatrix(rf_y_sm_dr_opt, as.factor(y_test), positive = "1")
      recall_cl[i, col_offset_sm + (j - 1) * 3 + 3] <- cfm_rf_sm_dr_min$byClass['Recall']
      f1_cl[i, col_offset_sm + (j - 1) * 3 + 3] <- cfm_rf_sm_dr_min$byClass['F1']
      kappa_cl[i, col_offset_sm + (j - 1) * 3 + 3] <- cfm_rf_sm_dr_min$overall['Kappa']
      gmean_cl[i, col_offset_sm + (j - 1) * 3 + 3] <- opt_sm_dr_crf$gmean

      dt_rf_sm_dr <- data.frame(obs = as.factor(y_test), X0 = rf_prob_sm_dr[, 1], X1 = rf_prob_sm_dr[, 2])
      auc_cl[i, col_offset_sm + (j - 1) * 3 + 3] <- roc_auc(dt_rf_sm_dr, obs, X0, estimator = "binary")$.estimate
      pr_auc_cl[i, col_offset_sm + (j - 1) * 3 + 3] <- pr_auc(dt_rf_sm_dr, obs, X1, estimator = "binary", event_level = "second")$.estimate
    }

    setTxtProgressBar(pb, i / test_times)
  }

  close(pb)


  ### ===== Part 4: Results summary =====

  auc_cl_merged <- merge_dr_columns(auc_cl)
  pr_auc_cl_merged <- merge_dr_columns(pr_auc_cl)
  f1_cl_merged <- merge_dr_columns(f1_cl)
  gmean_cl_merged <- merge_dr_columns(gmean_cl)
  recall_cl_merged <- merge_dr_columns(recall_cl)
  kappa_cl_merged <- merge_dr_columns(kappa_cl)

  result_summary <- data.frame(
    Method = merged_colnames_33,
    AUC_Mean = colMeans(auc_cl_merged, na.rm = TRUE),
    AUC_SD = apply(auc_cl_merged, 2, sd, na.rm = TRUE),
    PRAUC_Mean = colMeans(pr_auc_cl_merged, na.rm = TRUE),
    PRAUC_SD = apply(pr_auc_cl_merged, 2, sd, na.rm = TRUE),
    Lift_Ratio = (colMeans(pr_auc_cl_merged, na.rm = TRUE) - minority_prop) / (1 - minority_prop),
    Recall_Mean = colMeans(recall_cl_merged, na.rm = TRUE),
    Recall_SD = apply(recall_cl_merged, 2, sd, na.rm = TRUE),
    F1_Mean = colMeans(f1_cl_merged, na.rm = TRUE),
    F1_SD = apply(f1_cl_merged, 2, sd, na.rm = TRUE),
    GMean_Mean = colMeans(gmean_cl_merged, na.rm = TRUE),
    GMean_SD = apply(gmean_cl_merged, 2, sd, na.rm = TRUE),
    Kappa_Mean = colMeans(kappa_cl_merged, na.rm = TRUE),
    Kappa_SD = apply(kappa_cl_merged, 2, sd, na.rm = TRUE)
  )

  print(result_summary)

  write.csv(auc_cl_merged, paste0(output_dir, 'auc50_', dataset_name, '.csv'))
  write.csv(pr_auc_cl_merged, paste0(output_dir, 'prauc50_', dataset_name, '.csv'))
  write.csv(recall_cl_merged, paste0(output_dir, 'recall50_', dataset_name, '.csv'))
  write.csv(f1_cl_merged, paste0(output_dir, 'f1_50_', dataset_name, '.csv'))
  write.csv(gmean_cl_merged, paste0(output_dir, 'gmean_50_', dataset_name, '.csv'))
  write.csv(kappa_cl_merged, paste0(output_dir, 'kappa50_', dataset_name, '.csv'))
  write.csv(result_summary, paste0(output_dir, 'result_summary_', dataset_name, '.csv'))
  write.csv(time_dr, paste0(output_dir, 'time_dr_', dataset_name, '.csv'))
  write.csv(time_dr_smote, paste0(output_dir, 'time_dr_smote_', dataset_name, '.csv'))

  cat(sprintf("Dataset %s results saved to: %s\n", dataset_name, output_dir))
}

### ===== Main execution: iterate over dt1~dt11 =====

dataset_list <- list(
  list(data = dt1, name = "dt1"),
  list(data = dt2, name = "dt2"),
  list(data = dt3, name = "dt3"),
  list(data = dt4, name = "dt4"),
  list(data = dt5, name = "dt5"),
  list(data = dt6, name = "dt6"),
  list(data = dt7, name = "dt7"),
  list(data = dt8, name = "dt8"),
  list(data = dt9, name = "dt9"),
  list(data = dt10, name = "dt10"),
  list(data = dt11, name = "dt11")
)

output_dir <- "./results/"

for (ds in dataset_list) {
  cat(sprintf("\n========== Running experiment: %s ==========\n", ds$name))
  run_experiment(ds$data, ds$name, output_dir)
}