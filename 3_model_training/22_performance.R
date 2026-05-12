# ---------------------------------------------------------------------------
# 22. Model performance summary (confusion matrices, ROC, PR, subgroup metrics)
#
# Inputs:  xgboost test-set predictions, subject_preds_testset, preleukemia rows
# Outputs: confusion-matrix heatmaps, ROC/PR plots, per-cohort and per-disease
#          performance PNGs and metric CSVs
# ---------------------------------------------------------------------------
source("~/mounts/research/src/Rfunctions/library.R")
library(pROC)
library(xgboost)
library(caret)
library(SHAPforxgboost)
library(PRROC)
library(reshape2)
library(patchwork)
library(rstatix)
library(pheatmap)
library(Hmisc)
library(rms)
library(MatchIt)


##################
#All feature
#################

test_prob<-read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/xgboost_predictions.csv")

subject_preds<- test_prob%>%
  filter(split=="test")

##Confusion martrix##
cm <- table(True = subject_preds$true_label, Pred = subject_preds$pred_all)
print("Confusion Matrix (rows=true, cols=pred):")
print(cm)


# Helper to safely get counts (handles missing row/col names)
get_count <- function(tab, r, c) {
  r <- as.character(r); c <- as.character(c)
  if (! (r %in% rownames(tab)) || ! (c %in% colnames(tab))) return(0)
  as.numeric(tab[r, c])
}

TP <- get_count(cm, "1", "1")
TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1")
FN <- get_count(cm, "1", "0")

total <- TP + TN + FP + FN

accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1          <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
beta2 <- 10
F10 <- if (!is.na(precision) && !is.na(recall) && 
           (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else {
  NA
}
# Create row-wise percent matrix for the heatmap (as before)
cm_row_percent <- round(100 * prop.table(cm, 1), 2)   # row-wise percentages

# Prepare heatmap data
#----------------------------------------------------------
# 1️⃣ Create confusion matrix (counts)
#----------------------------------------------------------
cm <- table(
  True = subject_preds$true_label,
  Pred = subject_preds$pred_all
)

#----------------------------------------------------------
# 2️⃣ Convert to dataframe
#----------------------------------------------------------
cm_table <- as.data.frame(cm)
colnames(cm_table) <- c("True", "Pred", "Freq")

#----------------------------------------------------------
# 3️⃣ Compute row-wise percentages
#----------------------------------------------------------
cm_percent <- cm_table %>%
  group_by(True) %>%
  mutate(
    Percent = round(Freq / sum(Freq) * 100, 1)
  ) %>%
  ungroup()

#----------------------------------------------------------
# 4️⃣ Plot heatmap with N + %
#----------------------------------------------------------
cm_percent <- cm_percent %>%
  mutate(text_color = ifelse(Percent >= 50, "white", "black"))

heatmap_plot_all <- ggplot(cm_percent, 
                           aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white",width = 0.97, height = 0.97) +
  geom_text(
    aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)),
    color = cm_percent$text_color,
    size = 6
  ) +
  scale_color_identity() +
  scale_fill_gradient(low = "white", high = "#d62728") +
  coord_fixed() +
  labs(
    title = " All features",
    x = "Predicted Label",
    y = "True Label",
    fill = "%"
  ) +
  theme_minimal(base_size = 18) +
  theme(panel.grid = element_blank()) 
  


heatmap_plot_all

# Save 
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Confusion Matrix of All-feature Model.png",
       heatmap_plot_all,
       width = 6, height = 6, dpi = 600)
#----------------------------------------------------------
# 5️⃣ Display
#----------------------------------------------------------
print(heatmap_plot_all)
#

# Metrics dataframe for plotting
metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1","F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1,F10), 2)
)
write_csv(metrics_df,"~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/All-feature Model_performance.csv")
###############################
#age-matched
###############################
subject_preds_test<-read_csv("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/subject_preds_testset.csv")
subject_preds_test$group_bin <- ifelse(
  subject_preds_test$group == "preleukemia", 1, 0
)


match_model <- matchit(
  group_bin ~ age,
  data = subject_preds_test,
  method = "nearest",   # nearest neighbor matching
  ratio = 10             # 
)
summary(match_model)
matched_data <- match.data(match_model)
ggplot(matched_data, aes(x = age, fill = group)) +
  geom_density(alpha = 0.4) +
  labs(title = "Age Distribution After Matching")



cm <- table(True = matched_data$true_label, Pred = matched_data$pred_all)
print("Confusion Matrix (rows=true, cols=pred):")
print(cm)

# Helper to safely get counts (handles missing row/col names)
get_count <- function(tab, r, c) {
  r <- as.character(r); c <- as.character(c)
  if (! (r %in% rownames(tab)) || ! (c %in% colnames(tab))) return(0)
  as.numeric(tab[r, c])
}

TP <- get_count(cm, "1", "1")
TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1")
FN <- get_count(cm, "1", "0")

total <- TP + TN + FP + FN

accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1          <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
beta2 <- 10
F10 <- if (!is.na(precision) && !is.na(recall) && 
           (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else {
  NA
}
# Create row-wise percent matrix for the heatmap (as before)
cm_row_percent <- round(100 * prop.table(cm, 1), 2)   # row-wise percentages


roc_all <- roc(matched_data$true_label, matched_data$prob_all,
               levels = c(0, 1), direction = "<")
# Extract true labels and predicted probabilities
labels <- matched_data$true_label

# Compute PR curves
pr_all   <- pr.curve(scores.class0 = matched_data$prob_all[labels==1],
                     scores.class1 = matched_data$prob_all[labels==0],
                     curve = TRUE)

# Prepare heatmap data
#----------------------------------------------------------
# 1️⃣ Create confusion matrix (counts)
#----------------------------------------------------------
cm <- table(
  True = matched_data$true_label,
  Pred = matched_data$pred_all
)

#----------------------------------------------------------
# 2️⃣ Convert to dataframe
#----------------------------------------------------------
cm_table <- as.data.frame(cm)
colnames(cm_table) <- c("True", "Pred", "Freq")

#----------------------------------------------------------
# 3️⃣ Compute row-wise percentages
#----------------------------------------------------------
cm_percent <- cm_table %>%
  group_by(True) %>%
  mutate(
    Percent = round(Freq / sum(Freq) * 100, 1)
  ) %>%
  ungroup()

#----------------------------------------------------------
# 4️⃣ Plot heatmap with N + %
#----------------------------------------------------------

heatmap_plot_all_age <- ggplot(cm_percent, 
                                aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(
    aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)),
    color = cm_percent$text_color,
    size = 6
  ) +
  scale_color_identity()  +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(
    title = " All features (age-matched)",
    x = "Predicted Label",
    y = "True Label",
    fill = "%"
  ) +
  theme_minimal(base_size = 14)
heatmap_plot_all_age
# Save 
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Confusion Matrix of Age-matched Model.png",
       heatmap_plot_all_age,
       width = 8, height = 6, dpi = 600)
metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1","F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1,F10), 2)
)
write_csv(metrics_df,"~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Age-matched Model_performance.csv")
##################
#clinical feature
#################

##Confusion martrix##
cm <- table(True = subject_preds$true_label, Pred = subject_preds$pred_clin)
print("Confusion Matrix (rows=true, cols=pred):")
print(cm)
# Helper to safely get counts (handles missing row/col names)
get_count <- function(tab, r, c) {
  r <- as.character(r); c <- as.character(c)
  if (! (r %in% rownames(tab)) || ! (c %in% colnames(tab))) return(0)
  as.numeric(tab[r, c])
}

TP <- get_count(cm, "1", "1")
TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1")
FN <- get_count(cm, "1", "0")

total <- TP + TN + FP + FN

accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1          <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
beta2 <- 10
F10 <- if (!is.na(precision) && !is.na(recall) && 
           (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else {
  NA
}
# Create row-wise percent matrix for the heatmap (as before)
cm_row_percent <- round(100 * prop.table(cm, 1), 2)   # row-wise percentages


#----------------------------------------------------------
# 1️⃣ Create confusion matrix (counts)
#----------------------------------------------------------
cm <- table(
  True = subject_preds$true_label,
  Pred = subject_preds$pred_clin
)

#----------------------------------------------------------
# 2️⃣ Convert to dataframe
#----------------------------------------------------------
cm_table <- as.data.frame(cm)
colnames(cm_table) <- c("True", "Pred", "Freq")

#----------------------------------------------------------
# 3️⃣ Compute row-wise percentages
#----------------------------------------------------------
cm_percent <- cm_table %>%
  group_by(True) %>%
  mutate(
    Percent = round(Freq / sum(Freq) * 100, 1)
  ) %>%
  ungroup()

#----------------------------------------------------------
# 4️⃣ Plot heatmap with N + %
#----------------------------------------------------------
cm_percent <- cm_percent %>%
  mutate(text_color = ifelse(Percent >= 50, "white", "black"))
heatmap_plot_cli <- ggplot(cm_percent, 
                           aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white",width = 0.97, height = 0.97) +
  geom_text(
    aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)),
    color = cm_percent$text_color,
    size = 6
  ) +
  scale_color_identity() +
  scale_fill_gradient(low = "white", high = "#1f77b4") +
  coord_fixed() +
  labs(
    title = " Clinical features",
    x = "Predicted Label",
    y = "True Label",
    fill = "%"
  ) +
  theme_minimal(base_size = 18) +
  theme(panel.grid = element_blank())
heatmap_plot_cli 

# Save 
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Confusion Matrix of Clinical-feature Model.png",
       heatmap_plot_cli,
       width = 8, height = 6, dpi = 600)


# Metrics dataframe for plotting
metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1","F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1,F10), 2)
)
write_csv(metrics_df,"~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Clinical-feature Model_performance.csv")


##################
#Morphology feature
#################


##Confusion martrix##
cm <- table(True = subject_preds$true_label, Pred = subject_preds$pred_morph)
print("Confusion Matrix (rows=true, cols=pred):")
print(cm)
# Helper to safely get counts (handles missing row/col names)
get_count <- function(tab, r, c) {
  r <- as.character(r); c <- as.character(c)
  if (! (r %in% rownames(tab)) || ! (c %in% colnames(tab))) return(0)
  as.numeric(tab[r, c])
}

TP <- get_count(cm, "1", "1")
TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1")
FN <- get_count(cm, "1", "0")

total <- TP + TN + FP + FN

accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1          <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
beta2 <- 10
F10 <- if (!is.na(precision) && !is.na(recall) && 
           (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else {
  NA
}
# Create row-wise percent matrix for the heatmap (as before)
cm_row_percent <- round(100 * prop.table(cm, 1), 2)   # row-wise percentages


#----------------------------------------------------------
# 1️⃣ Create confusion matrix (counts)
#----------------------------------------------------------
cm <- table(
  True = subject_preds$true_label,
  Pred = subject_preds$pred_morph
)

#----------------------------------------------------------
# 2️⃣ Convert to dataframe
#----------------------------------------------------------
cm_table <- as.data.frame(cm)
colnames(cm_table) <- c("True", "Pred", "Freq")

#----------------------------------------------------------
# 3️⃣ Compute row-wise percentages
#----------------------------------------------------------
cm_percent <- cm_table %>%
  group_by(True) %>%
  mutate(
    Percent = round(Freq / sum(Freq) * 100, 1)
  ) %>%
  ungroup()

#----------------------------------------------------------
# 4️⃣ Plot heatmap with N + %
#----------------------------------------------------------
cm_percent <- cm_percent %>%
  mutate(text_color = ifelse(Percent >= 50, "white", "black"))
heatmap_plot_mor <- ggplot(cm_percent, 
                           aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white",width = 0.97, height = 0.97) +
  geom_text(
    aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)),
    color = cm_percent$text_color,
    size = 6
  ) +
  scale_color_identity() +
  scale_fill_gradient(low = "white", high = "#2ca02c") +
  coord_fixed() +
  labs(
    title = " Morphology features",
    x = "Predicted Label",
    y = "True Label",
    fill = "%"
  ) +
  theme_minimal(base_size = 18) +
  theme(panel.grid = element_blank())
heatmap_plot_mor 

# Save 
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Confusion Matrix of Morphology-feature Model.png",
       heatmap_plot_mor,
       width = 8, height = 6, dpi = 600)


# Metrics dataframe for plotting
metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1","F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1,F10), 2)
)
write_csv(metrics_df,"~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Morphology-feature Model_performance.csv")


all <- heatmap_plot_all | heatmap_plot_cli  | heatmap_plot_mor
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/Confusion Matrix.png",
       all,
       width = 22, height = 6, dpi = 600)


####
#AUC
#####
# Create ROC objects with correct direction
roc_all <- roc(subject_preds$true_label, subject_preds$prob_all,
               levels = c(0, 1), direction = "<")
roc_clin <- roc(subject_preds$true_label, subject_preds$prob_clin,
                levels = c(0, 1), direction = "<")
roc_morph <- roc(subject_preds$true_label, subject_preds$prob_morph,
                 levels = c(0, 1), direction = "<")

# Define colors
col_all   <- "#d62728"  # blue
col_clin  <- "#1f77b4"  # red
col_morph <- "#2ca02c"  # green

# -----------------------------
# 1️⃣ Show plot on screen
# -----------------------------
plot(roc_all,
     col = col_all,
     lwd = 4,
     xlim = c(1, 0),       # Flip x-axis 1 → 0
     ylim = c(0, 1),
     legacy.axes = TRUE,
     #main = "ROC Curves Comparison",
     xlab = "False Positive Rate",
     ylab = "True Positive Rate")
plot(roc_clin,  col = col_clin,  lwd = 4, add = TRUE)
plot(roc_morph, col = col_morph, lwd = 4, add = TRUE)
#abline(a = 0, b = 1, lty = 2, col = "gray")  # diagonal reference
legend("right",
       legend = c(
         paste0("All features (AUC = ", round(auc(roc_all), 2), ")"),
         paste0("Clinical (AUC = ", round(auc(roc_clin), 2), ")"),
         paste0("Morphology (AUC = ", round(auc(roc_morph), 2), ")")
       ),
       col = c(col_all, col_clin, col_morph),
       lwd = 4,
       cex = 0.8)

# -----------------------------
# 2️⃣ Save same plot to PNG
# -----------------------------
png("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/ROC_comparison.png", width = 800, height = 800, res = 150)

plot(roc_all,
     col = col_all,
     lwd = 4,
     xlim = c(1, 0),       # Flip x-axis 1 → 0
     ylim = c(0, 1),
     legacy.axes = TRUE,
     #main = "ROC Curves Comparison",
     xlab = "False Positive Rate",
     ylab = "True Positive Rate")
plot(roc_clin,  col = col_clin,  lwd = 4, add = TRUE)
plot(roc_morph, col = col_morph, lwd = 4, add = TRUE)
#abline(a = 0, b = 1, lty = 2, col = "gray")  # diagonal reference
legend("right",
       legend = c(
         paste0("All features (AUC = ", round(auc(roc_all), 2), ")"),
         paste0("Clinical (AUC = ", round(auc(roc_clin), 2), ")"),
         paste0("Morphology (AUC = ", round(auc(roc_morph), 2), ")")
       ),
       col = c(col_all, col_clin, col_morph),
       lwd = 4,
       cex = 0.8)


dev.off()



#####
#PRROC
####


# Extract true labels and predicted probabilities
labels <- subject_preds$true_label

# Compute PR curves
pr_all   <- pr.curve(scores.class0 = subject_preds$prob_all[labels==1],
                     scores.class1 = subject_preds$prob_all[labels==0],
                     curve = TRUE)

pr_clin  <- pr.curve(scores.class0 = subject_preds$prob_clin[labels==1],
                     scores.class1 = subject_preds$prob_clin[labels==0],
                     curve = TRUE)

pr_morph <- pr.curve(scores.class0 = subject_preds$prob_morph[labels==1],
                     scores.class1 = subject_preds$prob_morph[labels==0],
                     curve = TRUE)

# Define colors
col_all   <- "#d62728"
col_clin  <- "#1f77b4"
col_morph <- "#2ca02c"

# -----------------------------
# 1️⃣ Show PR curve on screen
# -----------------------------
plot(pr_all$curve[,1], pr_all$curve[,2], type = "l", col = col_all, lwd = 4,
     xlim = c(0,1), ylim = c(0,1),
     xlab = "Recall", ylab = "Precision",
     #main = "Precision-Recall Curves Comparison"
     )
lines(pr_clin$curve[,1], pr_clin$curve[,2], col = col_clin, lwd = 4)
lines(pr_morph$curve[,1], pr_morph$curve[,2], col = col_morph, lwd = 4)

legend("right",
       legend = c(
         paste0("All features (AUC = ", round(pr_all$auc.integral, 2), ")"),
         paste0("Clinical (AUC = ", round(pr_clin$auc.integral, 2), ")"),
         paste0("Morphology (AUC = ", round(pr_morph$auc.integral, 2), ")")
       ),
       col = c(col_all, col_clin, col_morph),
       lwd = 4,
       cex = 0.8)

# -----------------------------
# 2️⃣ Save same PR curve to PNG
# -----------------------------
png("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/PR_comparison.png", width = 800, height = 800, res = 150)

plot(pr_all$curve[,1], pr_all$curve[,2], type = "l", col = col_all, lwd = 4,
     xlim = c(0,1), ylim = c(0,1),
     xlab = "Recall", ylab = "Precision",
     #main = "Precision-Recall Curves Comparison"
)
lines(pr_clin$curve[,1], pr_clin$curve[,2], col = col_clin, lwd = 4)
lines(pr_morph$curve[,1], pr_morph$curve[,2], col = col_morph, lwd = 4)

legend("right",
       legend = c(
         paste0("All features (AUC = ", round(pr_all$auc.integral, 2), ")"),
         paste0("Clinical (AUC = ", round(pr_clin$auc.integral, 2), ")"),
         paste0("Morphology (AUC = ", round(pr_morph$auc.integral, 2), ")")
       ),
       col = c(col_all, col_clin, col_morph),
       lwd = 4,
       cex = 0.8)

dev.off()
##################################################################
####################################################################


# -----------------------------
# ROC objects
# -----------------------------
roc_all <- roc(subject_preds$true_label, subject_preds$prob_all,
               levels = c(0, 1), direction = "<")
roc_clin <- roc(subject_preds$true_label, subject_preds$prob_clin,
                levels = c(0, 1), direction = "<")
roc_morph <- roc(subject_preds$true_label, subject_preds$prob_morph,
                 levels = c(0, 1), direction = "<")

# -----------------------------
# PR objects
# -----------------------------
labels <- subject_preds$true_label

pr_all <- pr.curve(
  scores.class0 = subject_preds$prob_all[labels == 1],
  scores.class1 = subject_preds$prob_all[labels == 0],
  curve = TRUE
)

pr_clin <- pr.curve(
  scores.class0 = subject_preds$prob_clin[labels == 1],
  scores.class1 = subject_preds$prob_clin[labels == 0],
  curve = TRUE
)

pr_morph <- pr.curve(
  scores.class0 = subject_preds$prob_morph[labels == 1],
  scores.class1 = subject_preds$prob_morph[labels == 0],
  curve = TRUE
)

# Colors
col_all   <- "#d62728"
col_clin  <- "#1f77b4"
col_morph <- "#2ca02c"

# -----------------------------
# Save BOTH plots in one PNG
# -----------------------------
png("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/ROC_PR_combined.png", width = 1000, height = 500, res = 50)

# Make plots equal and aligned
par(mfrow = c(1, 2), mar = c(5, 5, 4, 2))  # same margins

# =============================
# LEFT: ROC
# =============================
plot(roc_all,
     col = col_all, lwd = 7,
     xlim = c(1, 0), ylim = c(0, 1),
     legacy.axes = TRUE,
     xlab = "False Positive Rate",
     ylab = "True Positive Rate",
     #main = "ROC Curve",
     frame.plot = FALSE,
     axes = FALSE,
     cex.lab = 2,
     cex.axis = 1.6)

axis(1)
axis(2)

plot(roc_clin,  col = col_clin,  lwd = 7, add = TRUE)
plot(roc_morph, col = col_morph, lwd = 7, add = TRUE)

# (Removed dashed diagonal line)

legend("right",
       legend = c(
         paste0("All (AUC = ", round(auc(roc_all), 2), ")"),
         paste0("Clinical (AUC = ", round(auc(roc_clin), 2), ")"),
         paste0("Morphology (AUC = ", round(auc(roc_morph), 2), ")")
       ),
       col = c(col_all, col_clin, col_morph),
       lwd = 7,
       bty = "n",
       cex = 2)

# =============================
# RIGHT: PR
# =============================
plot(pr_all$curve[,1], pr_all$curve[,2],
     type = "l", col = col_all, lwd = 7,
     xlim = c(0, 1), ylim = c(0, 1),
     xlab = "Recall",
     ylab = "Precision",
     #main = "Precision-Recall Curve",
     frame.plot = FALSE,
     axes = FALSE,
     cex.lab = 2,
     cex.axis = 1.6)

axis(1)
axis(2)

lines(pr_clin$curve[,1], pr_clin$curve[,2], col = col_clin, lwd = 7)
lines(pr_morph$curve[,1], pr_morph$curve[,2], col = col_morph, lwd = 7)

legend("right",
       legend = c(
         paste0("All (AUC = ", round(pr_all$auc.integral, 2), ")"),
         paste0("Clinical (AUC = ", round(pr_clin$auc.integral, 2), ")"),
         paste0("Morphology (AUC = ", round(pr_morph$auc.integral, 2), ")")
       ),
       col = c(col_all, col_clin, col_morph),
       lwd = 7,
       bty = "n",
       cex = 2)

dev.off()


####
#HUS
####
subject_preds <- subject_preds %>%
  mutate(sample_id = paste0(album_id, "_", year))
test_all<-read_csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/test_set.csv")

subject_preds <- subject_preds %>%
  left_join(
    test_all %>% select(sample_id, cohort),
    by = "sample_id"
  )

subject_preds_hus <- subject_preds %>%
  filter(cohort == 4)

roc_all <- roc(subject_preds_hus$true_label, subject_preds_hus$prob_all,
               levels = c(0, 1), direction = "<")
# -------------------------------
# 1. Make sure inputs are atomic vectors
# -------------------------------
prob <- as.numeric(subject_preds_hus$prob_all)
y_true <- as.integer(unlist(subject_preds_hus$true_label))

# -------------------------------
# 2. Check that we have positives and negatives
# -------------------------------
if(sum(y_true == 1) == 0 | sum(y_true == 0) == 0){
  stop("Cannot compute PR curve: need at least 1 positive and 1 negative sample")
}

# -------------------------------
# 3. Compute PR curve and AUC
# -------------------------------
pr <- pr.curve(
  scores.class0 = prob[y_true == 1],  # positive class predictions
  scores.class1 = prob[y_true == 0],  # negative class predictions
  curve = TRUE
)


##Confusion martrix##
cm <- table(True = subject_preds_hus$true_label, Pred = subject_preds_hus$pred_all)
print("Confusion Matrix (rows=true, cols=pred):")
print(cm)


# Helper to safely get counts (handles missing row/col names)
get_count <- function(tab, r, c) {
  r <- as.character(r); c <- as.character(c)
  if (! (r %in% rownames(tab)) || ! (c %in% colnames(tab))) return(0)
  as.numeric(tab[r, c])
}

TP <- get_count(cm, "1", "1")
TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1")
FN <- get_count(cm, "1", "0")

total <- TP + TN + FP + FN

accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1          <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
beta2 <- 10
F10 <- if (!is.na(precision) && !is.na(recall) && 
           (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else {
  NA
}
# Create row-wise percent matrix for the heatmap (as before)
cm_row_percent <- round(100 * prop.table(cm, 1), 2)   # row-wise percentages

# Prepare heatmap data
#----------------------------------------------------------
# 1️⃣ Create confusion matrix (counts)
#----------------------------------------------------------
cm <- table(
  True = subject_preds_hus$true_label,
  Pred = subject_preds_hus$pred_all
)

#----------------------------------------------------------
# 2️⃣ Convert to dataframe
#----------------------------------------------------------
cm_table <- as.data.frame(cm)
colnames(cm_table) <- c("True", "Pred", "Freq")

#----------------------------------------------------------
# 3️⃣ Compute row-wise percentages
#----------------------------------------------------------
cm_percent <- cm_table %>%
  group_by(True) %>%
  mutate(
    Percent = round(Freq / sum(Freq) * 100, 1)
  ) %>%
  ungroup()

#----------------------------------------------------------
# 4️⃣ Plot heatmap with N + %
#----------------------------------------------------------
heatmap_plot_all <- ggplot(cm_percent, 
                           aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(
    aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)),
    size = 6
  ) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(
    title = "Confusion Matrix of All-feature Model (HUS) (Row-wise %)",
    x = "Predicted Label",
    y = "True Label",
    fill = "%"
  ) +
  theme_minimal(base_size = 14)
heatmap_plot_all

# Save 
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/HUS_Confusion Matrix of All-feature Model.png",
       heatmap_plot_all,
       width = 8, height = 6, dpi = 600)
#----------------------------------------------------------
# 5️⃣ Display
#----------------------------------------------------------
print(heatmap_plot_all)
#

# Metrics dataframe for plotting
metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1","F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1,F10), 2)
)
write_csv(metrics_df,"~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/HUS_All-feature Model_performance.csv")

roc_hus <- roc(subject_preds_hus$true_label, subject_preds_hus$prob_all,
               levels = c(0, 1), direction = "<")

# Extract true labels and predicted probabilities
labels <- subject_preds_hus$true_label

# Compute PR curves
pr_all   <- pr.curve(scores.class0 = subject_preds_hus$prob_all[labels==1],
                     scores.class1 = subject_preds_hus$prob_all[labels==0],
                     curve = TRUE)
###
#MLL
###

subject_preds_mll <- subject_preds %>%
  filter(cohort == 2)
roc_mll <- roc(subject_preds_mll$true_label, subject_preds_mll$prob_all,
               levels = c(0, 1), direction = "<")

# Extract true labels and predicted probabilities
labels <- subject_preds_mll$true_label

# Compute PR curves
pr_mll   <- pr.curve(scores.class0 = subject_preds_mll$prob_all[labels==1],
                     scores.class1 = subject_preds_mll$prob_all[labels==0],
                     curve = TRUE)



##Confusion martrix##
cm <- table(True = subject_preds_mll$true_label, Pred = subject_preds_mll$pred_all)
print("Confusion Matrix (rows=true, cols=pred):")
print(cm)


# Helper to safely get counts (handles missing row/col names)
get_count <- function(tab, r, c) {
  r <- as.character(r); c <- as.character(c)
  if (! (r %in% rownames(tab)) || ! (c %in% colnames(tab))) return(0)
  as.numeric(tab[r, c])
}

TP <- get_count(cm, "1", "1")
TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1")
FN <- get_count(cm, "1", "0")

total <- TP + TN + FP + FN

accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1          <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
beta2 <- 10
F10 <- if (!is.na(precision) && !is.na(recall) && 
           (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else {
  NA
}
# Create row-wise percent matrix for the heatmap (as before)
cm_row_percent <- round(100 * prop.table(cm, 1), 2)   # row-wise percentages

# Prepare heatmap data
#----------------------------------------------------------
# 1️⃣ Create confusion matrix (counts)
#----------------------------------------------------------
cm <- table(
  True = subject_preds_mll$true_label,
  Pred = subject_preds_mll$pred_all
)

#----------------------------------------------------------
# 2️⃣ Convert to dataframe
#----------------------------------------------------------
cm_table <- as.data.frame(cm)
colnames(cm_table) <- c("True", "Pred", "Freq")

#----------------------------------------------------------
# 3️⃣ Compute row-wise percentages
#----------------------------------------------------------
cm_percent <- cm_table %>%
  group_by(True) %>%
  mutate(
    Percent = round(Freq / sum(Freq) * 100, 1)
  ) %>%
  ungroup()

#----------------------------------------------------------
# 4️⃣ Plot heatmap with N + %
#----------------------------------------------------------
heatmap_plot_all <- ggplot(cm_percent, 
                           aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(
    aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)),
    size = 6
  ) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(
    title = "Confusion Matrix of All-feature Model (MLL) (Row-wise %)",
    x = "Predicted Label",
    y = "True Label",
    fill = "%"
  ) +
  theme_minimal(base_size = 14)
heatmap_plot_all

# Save 
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/MLL_Confusion Matrix of All-feature Model.png",
       heatmap_plot_all,
       width = 8, height = 6, dpi = 600)
#----------------------------------------------------------
# 5️⃣ Display
#----------------------------------------------------------
print(heatmap_plot_all)
#

# Metrics dataframe for plotting
metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1","F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1,F10), 2)
)
write_csv(metrics_df,"~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/MLL_All-feature Model_performance.csv")

roc_mll <- roc(subject_preds_mll$true_label, subject_preds_mll$prob_all,
               levels = c(0, 1), direction = "<")

# Extract true labels and predicted probabilities
labels <- subject_preds_mll$true_label

# Compute PR curves
pr_all_mll   <- pr.curve(scores.class0 = subject_preds_mll$prob_all[labels==1],
                     scores.class1 = subject_preds_mll$prob_all[labels==0],
                     curve = TRUE)

##############
#MDS
##############
pre<-read.csv("~/mounts/research/husdatalake/disease/processed_data/Preleukemia_mgg/preleukemia_rows.csv")
pre <- pre %>%
  mutate(sample_id = paste0(album_id, "_", year))

subject_preds<- test_prob%>%
  filter(split=="test")
subject_preds <- subject_preds %>%
  mutate(sample_id = paste0(album_id, "_", year))

pre_unique <- pre %>%
  arrange(sample_id, is.na(ID)) %>%  # puts non-NA ID first
  distinct(sample_id, .keep_all = TRUE)


subject_preds <- subject_preds %>%
  left_join(pre_unique %>% select(sample_id, AML, MDS),
            by =  "sample_id") %>%
  mutate(
    disease = case_when(
      AML == 1 ~ "AML",
      MDS == 1 ~ "MDS",
      TRUE ~ "other"
    )
  ) %>%
  select(-AML, -MDS)
write_csv(subject_preds,"~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/test_with_disease.csv")


subject_preds_mds<- subject_preds[subject_preds$disease %in% c("MDS", "other"), ]

roc_all <- roc(subject_preds_mds$true_label, subject_preds_mds$prob_all,
               levels = c(0, 1), direction = "<")

prob <- as.numeric(subject_preds_mds$prob_all)
y_true <- as.integer(unlist(subject_preds_mds$true_label))
pr <- pr.curve(
  scores.class0 = prob[y_true == 1],  # positive class predictions
  scores.class1 = prob[y_true == 0],  # negative class predictions
  curve = TRUE
)
cat("PRAUC =", pr$auc.integral, "\n")



##Confusion martrix##
cm <- table(True = subject_preds_mds$true_label, Pred = subject_preds_mds$pred_all)
print("Confusion Matrix (rows=true, cols=pred):")
print(cm)


# Helper to safely get counts (handles missing row/col names)
get_count <- function(tab, r, c) {
  r <- as.character(r); c <- as.character(c)
  if (! (r %in% rownames(tab)) || ! (c %in% colnames(tab))) return(0)
  as.numeric(tab[r, c])
}

TP <- get_count(cm, "1", "1")
TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1")
FN <- get_count(cm, "1", "0")

total <- TP + TN + FP + FN

accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1          <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
beta2 <- 10
F10 <- if (!is.na(precision) && !is.na(recall) && 
           (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else {
  NA
}
# Create row-wise percent matrix for the heatmap (as before)
cm_row_percent <- round(100 * prop.table(cm, 1), 2)   # row-wise percentages

# Prepare heatmap data
#----------------------------------------------------------
# 1️⃣ Create confusion matrix (counts)
#----------------------------------------------------------
cm <- table(
  True = subject_preds_mds$true_label,
  Pred = subject_preds_mds$pred_all
)

#----------------------------------------------------------
# 2️⃣ Convert to dataframe
#----------------------------------------------------------
cm_table <- as.data.frame(cm)
colnames(cm_table) <- c("True", "Pred", "Freq")

#----------------------------------------------------------
# 3️⃣ Compute row-wise percentages
#----------------------------------------------------------
cm_percent <- cm_table %>%
  group_by(True) %>%
  mutate(
    Percent = round(Freq / sum(Freq) * 100, 1)
  ) %>%
  ungroup()
pr_all   <-  PRROC::pr.curve(scores.class0 = subject_preds_mds$prob_all[labels==1],
                             scores.class1 = subject_preds_mds$prob_all[labels==0],
                             curve = FALSE)

#----------------------------------------------------------
# 4️⃣ Plot heatmap with N + %
#----------------------------------------------------------
heatmap_plot_all <- ggplot(cm_percent, 
                           aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(
    aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)),
    size = 6
  ) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(
    title = "Confusion Matrix of All-feature Model (MDS) (Row-wise %)",
    x = "Predicted Label",
    y = "True Label",
    fill = "%"
  ) +
  theme_minimal(base_size = 14)
heatmap_plot_all

# Save 
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/MDS_Confusion Matrix of All-feature Model.png",
       heatmap_plot_all,
       width = 8, height = 6, dpi = 600)
#----------------------------------------------------------
# 5️⃣ Display
#----------------------------------------------------------
print(heatmap_plot_all)
#

# Metrics dataframe for plotting
metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1","F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1,F10), 2)
)
write_csv(metrics_df,"~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/MDS_All-feature Model_performance.csv")

##############
#AML
##############


subject_preds_aml<- subject_preds[subject_preds$disease %in% c("AML", "other"), ]

roc_all <- roc(subject_preds_aml$true_label, subject_preds_aml$prob_all,
               levels = c(0, 1), direction = "<")

prob <- as.numeric(subject_preds_mds$prob_all)
y_true <- as.integer(unlist(subject_preds_mds$true_label))
pr <- pr.curve(
  scores.class0 = prob[y_true == 1],  # positive class predictions
  scores.class1 = prob[y_true == 0],  # negative class predictions
  curve = TRUE
)
cat("PRAUC =", pr$auc.integral, "\n")

##Confusion martrix##
cm <- table(True = subject_preds_aml$true_label, Pred = subject_preds_aml$pred_all)
print("Confusion Matrix (rows=true, cols=pred):")
print(cm)


# Helper to safely get counts (handles missing row/col names)
get_count <- function(tab, r, c) {
  r <- as.character(r); c <- as.character(c)
  if (! (r %in% rownames(tab)) || ! (c %in% colnames(tab))) return(0)
  as.numeric(tab[r, c])
}

TP <- get_count(cm, "1", "1")
TN <- get_count(cm, "0", "0")
FP <- get_count(cm, "0", "1")
FN <- get_count(cm, "1", "0")

total <- TP + TN + FP + FN

accuracy    <- if (total > 0) (TP + TN) / total else NA
sensitivity <- if ((TP + FN) > 0) TP / (TP + FN) else NA
specificity <- if ((TN + FP) > 0) TN / (TN + FP) else NA
precision   <- if ((TP + FP) > 0) TP / (TP + FP) else NA
recall      <- sensitivity
F1          <- if (!is.na(precision) && !is.na(recall) && (precision + recall) > 0) 2 * precision * recall / (precision + recall) else NA
beta2 <- 10
F10 <- if (!is.na(precision) && !is.na(recall) && 
           (beta2 * precision + recall) > 0) {
  (1 + beta2) * precision * recall / (beta2 * precision + recall)
} else {
  NA
}
# Create row-wise percent matrix for the heatmap (as before)
cm_row_percent <- round(100 * prop.table(cm, 1), 2)   # row-wise percentages

# Prepare heatmap data
#----------------------------------------------------------
# 1️⃣ Create confusion matrix (counts)
#----------------------------------------------------------
cm <- table(
  True = subject_preds_aml$true_label,
  Pred = subject_preds_aml$pred_all
)

#----------------------------------------------------------
# 2️⃣ Convert to dataframe
#----------------------------------------------------------
cm_table <- as.data.frame(cm)
colnames(cm_table) <- c("True", "Pred", "Freq")

#----------------------------------------------------------
# 3️⃣ Compute row-wise percentages
#----------------------------------------------------------
cm_percent <- cm_table %>%
  group_by(True) %>%
  mutate(
    Percent = round(Freq / sum(Freq) * 100, 1)
  ) %>%
  ungroup()

#----------------------------------------------------------
# 4️⃣ Plot heatmap with N + %
#----------------------------------------------------------
heatmap_plot_all <- ggplot(cm_percent, 
                           aes(x = Pred, y = True, fill = Percent)) +
  geom_tile(color = "white") +
  geom_text(
    aes(label = sprintf("%d\n(%.1f%%)", Freq, Percent)),
    size = 6
  ) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(
    title = "Confusion Matrix of All-feature Model (AML) (Row-wise %)",
    x = "Predicted Label",
    y = "True Label",
    fill = "%"
  ) +
  theme_minimal(base_size = 14)
heatmap_plot_all

# Save 
ggsave("~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/AML_Confusion Matrix of All-feature Model.png",
       heatmap_plot_all,
       width = 8, height = 6, dpi = 600)
#----------------------------------------------------------
# 5️⃣ Display
#----------------------------------------------------------
print(heatmap_plot_all)
#

# Metrics dataframe for plotting
metrics_df <- data.frame(
  Metric = c("Sensitivity", "Specificity", "Precision", "Recall", "Accuracy", "F1","F10"),
  Value  = round(c(sensitivity, specificity, precision, recall, accuracy, F1,F10), 2)
)
write_csv(metrics_df,"~/mounts/research/husdatalake/disease/results/Preleukemia_mgg/Theerin's_results/AML_All-feature Model_performance.csv")

