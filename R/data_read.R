### data_read.R: Load and preprocess 11 benchmark datasets ###

library(foreign)

DATA_DIR <- "./data"

# ===== Helper functions =====

one_hot_encode <- function(data, col_name) {
  factor_vec <- as.factor(data[[col_name]])
  mm <- model.matrix(~ factor_vec - 1)
  colnames(mm) <- paste0(col_name, "_", levels(factor_vec))
  return(mm)
}

ordinal_encode <- function(data, col_name, level_order) {
  factor_vec <- factor(data[[col_name]], levels = level_order, ordered = TRUE)
  return(as.numeric(factor_vec) - 1)
}

remove_na_rows <- function(data, name) {
  n_before <- nrow(data)
  na_count <- sum(!complete.cases(data))
  if (na_count > 0) {
    cat(sprintf("  [NA] %s: removed %d rows with NA (of %d)\n", name, na_count, n_before))
    data <- data[complete.cases(data), ]
  }
  return(data)
}

# ===== Part 1: UCI & KEEL datasets (dt1~dt6) =====

# (dt1) UCI Sports_article: n=1000, p=59, IR=1.74
dt1 <- read.csv(file.path(DATA_DIR, "sports_article.csv"), header = T, sep = ',')
dt1 <- cbind(dt1[, -1], dt1[, 1])
colnames(dt1)[60] <- 'class'
dt1$class <- as.factor(dt1$class)
dt1$class <- as.numeric(dt1$class) - 1

# (dt2) KEEL Vehicle1: n=846, p=18, IR=2.90
dt2 <- read.table(file = file.path(DATA_DIR, "vehicle/vehicle1.dat"),
                  skip = 23, comment.char = "#", sep = ",", fill = TRUE,
                  na.strings = "", quote = "")
colnames(dt2)[19] <- 'class'
dt2$class <- ifelse(dt2$class == " positive", 1, 0)

# (dt3) KEEL Vehicle3: n=846, p=18, IR=2.99
dt3 <- read.table(file = file.path(DATA_DIR, "vehicle/vehicle3.dat"),
                  skip = 23, comment.char = "#", sep = ",", fill = TRUE,
                  na.strings = "", quote = "")
colnames(dt3)[19] <- 'class'
dt3$class <- ifelse(dt3$class == " positive", 1, 0)

# (dt4) UCI Wpbc: n=194, p=34, IR=3.21
dt4 <- read.table(file.path(DATA_DIR, "Wpbc/wpbc.data"), sep = ',')
dt4 <- cbind(dt4[, -c(1, 2)], dt4[, 2])
colnames(dt4)[34] <- 'class'
dt4$V35 <- as.numeric(dt4$V35)
dt4 <- na.omit(dt4)
dt4$class <- ifelse(dt4$class == 'N', 0, 1)

# (dt5) UCI NASA CM1: n=344, p=37, IR=7.19
dt5 <- read.arff(file.path(DATA_DIR, 'NASA/CM1.arff'))
colnames(dt5)[38] <- 'class'
dt5$class <- ifelse(dt5$class == 'Y', 1, 0)

# (dt6) KEEL yeast24: n=514, p=8, IR=9.08
dt6 <- read.table(file = file.path(DATA_DIR, "yeast_2_vs_4.dat"),
                  skip = 13, comment.char = "#", sep = ",", fill = TRUE,
                  na.strings = "", quote = "")
colnames(dt6)[9] <- 'class'
dt6$class <- ifelse(dt6$class == "positive", 1, 0)

# ===== Part 2: Kaggle datasets (dt7~dt11) =====

# (dt7) Mushroom: 8124x23 -> subset 1100x117, IR=10.00
df <- read.csv(file.path(DATA_DIR, "kag_mushroom/mushrooms.csv"))
df$class <- ifelse(df$class == "e", 0, ifelse(df$class == "p", 1, NA))
df <- df[, c(setdiff(names(df), "class"), "class")]
df$veil.type <- NULL

cat_vars <- setdiff(names(df), "class")
for (var in cat_vars) {
  oh <- one_hot_encode(df, var)
  df <- cbind(df[, !names(df) %in% var], oh)
}
df <- remove_na_rows(df, "mushroom")
df <- df[, c(setdiff(names(df), "class"), "class")]

set.seed(2026)
idx_major <- which(df$class == 0)
idx_minor <- which(df$class == 1)
idx_sample <- c(sample(idx_major, 1000), sample(idx_minor, 100))
df <- df[idx_sample, ]
dt7 <- df

# (dt8) Accent_ES: n=329, p=12, IR=10.34
dt8 <- read.csv(file.path(DATA_DIR, "accent.csv"), header = T, sep = ',')
dt8 <- cbind(dt8[, -1], dt8[, 1])
colnames(dt8)[13] <- 'class'
dt8$class <- ifelse(dt8$class == 'ES', 1, 0)

# (dt9) Loan: 614x13 -> 517x14, subset IR=12.00
df <- read.csv(file.path(DATA_DIR, "kag_loan/loan_data_set.csv"))
df$class <- ifelse(df$Loan_Status == "Y", 0, ifelse(df$Loan_Status == "N", 1, NA))
df$Loan_Status <- NULL
df$Loan_ID <- NULL
df <- df[, c(setdiff(names(df), "class"), "class")]

df$Gender <- ifelse(df$Gender == "Male", 0, 1)
df$Married <- ifelse(df$Married == "No", 0, 1)
df$Education <- ifelse(df$Education == "Not Graduate", 0, 1)
df$Self_Employed <- ifelse(df$Self_Employed == "No", 0, 1)
df$Dependents <- ordinal_encode(df, "Dependents", c("0", "1", "2", "3+"))
oh <- one_hot_encode(df, "Property_Area")
df <- cbind(df[, !names(df) %in% "Property_Area"], oh)

df <- remove_na_rows(df, "loan")
df <- df[, c(setdiff(names(df), "class"), "class")]

set.seed(2026)
idx_major <- which(df$class == 0)
idx_minor <- which(df$class == 1)
idx_sample <- c(sample(idx_major, 360), sample(idx_minor, 30))
df <- df[idx_sample, ]
dt9 <- df

# (dt10) Water Potability: 3276x10 -> subset 1280x10, IR=15.00
df <- read.csv(file.path(DATA_DIR, "kag_waterpota/water_potability.csv"))
df$class <- df$Potability
df$Potability <- NULL
df <- df[, c(setdiff(names(df), "class"), "class")]

df <- remove_na_rows(df, "waterpota")
df <- df[, c(setdiff(names(df), "class"), "class")]

set.seed(2026)
idx_major <- which(df$class == 0)
idx_minor <- which(df$class == 1)
idx_sample <- c(sample(idx_major, 1200), sample(idx_minor, 80))
df <- df[idx_sample, ]
dt10 <- df

# (dt11) Stroke: 5110x12 -> 3426x12, IR=18.03
df <- read.csv(file.path(DATA_DIR, "kag_stroke/healthcare-dataset-stroke-data.csv"),
               na.strings = c("N/A", "Unknown"))
df$class <- df$stroke
df$stroke <- NULL
df$id <- NULL
df <- df[, c(setdiff(names(df), "class"), "class")]

df$gender <- ifelse(df$gender == "Female", 0, 1)
df$ever_married <- ifelse(df$ever_married == "No", 0, 1)
df$Residence_type <- ifelse(df$Residence_type == "Rural", 0, 1)

df <- remove_na_rows(df, "stroke")

oh <- one_hot_encode(df, "work_type")
df <- cbind(df[, !names(df) %in% "work_type"], oh)
oh <- one_hot_encode(df, "smoking_status")
df <- cbind(df[, !names(df) %in% "smoking_status"], oh)
df <- df[, c(setdiff(names(df), "class"), "class")]
dt11 <- df
