# ---------------------------------------------------------------------------
# 17. Model calibration plot (XGBoost predictions vs. observed survival)
#
# Inputs:  clinical data with time/event info
#          XGBoost test predictions
# Outputs: model_calibration.png
# ---------------------------------------------------------------------------

# Calculate model calibration

# Libraries
source("~/mounts/research/src/Rfunctions/library.R")
library(rms)

# General parameters
source("mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/parameters")


################
#Calibration plot
################


# Data
data = read.csv("~/mounts/research/husdatalake/disease/data/Preleukemia_mgg/clinical_data/Theerin/whole_train_val_test.csv")
test_prob = read.csv("~/mounts/research/husdatalake/disease/scripts/Preleukemia_mgg/model_training/results/xgboost/xgboost_predictions.csv")

## Only test set
subject_preds = test_prob %>%
  dplyr::filter(split=="test") %>%
  mutate(sample_id = paste0(album_id, "_", year)) %>%
  left_join(
    data %>% select(sample_id, time, time_to_event, group, age)
  ) %>%
  mutate(event = ifelse(time > 0, 1, 0),
         bin = cut(prob_all, breaks = seq(0, 1, by = 0.1), include.lowest = TRUE))

# Create bins for your predictions (e.g., 10 equal-width bins)
subject_preds$bin <- cut(subject_preds$prob_all, breaks = seq(0, 1, by = 0.1), include.lowest = TRUE)


# Define time of interest
u_time <- 5 * 365 

# Create a "pseudo-observation" for survival at u_time
# This is a binary outcome: 1 if event happened <= u, 0 if censored after u, NA otherwise
# We handle the censoring using the 'survfit' approach
surv_obj <- survfit(Surv(time_to_event, event) ~ 1, data = subject_preds)
# Calculate probability of being event-free at u_time
surv_at_u <- summary(surv_obj, times = u_time)$surv

# Create a binary target for the calibration
# We consider subjects with an event before u as 1, and survivors as 0.
# We exclude subjects censored *before* u because we don't know their outcome.
clean_preds <- subject_preds[subject_preds$time_to_event >= u_time | subject_preds$event == 1, ]
y_binary <- ifelse(clean_preds$time_to_event <= u_time & clean_preds$event == 1, 1, 0)

# Use val.prob (the standard for probability calibration)
val.prob(p = clean_preds$prob_all, y = y_binary, pl = TRUE)

# Return a vector of calibration statistics
cal_stats <- val.prob(clean_preds$prob_all, y_binary, pl = FALSE)

# Create the plot using the raw data directly
print(paste0("Calibration Slope: ", round(cal_stats["Slope"], 2)))
g = ggplot(clean_preds, aes(x = prob_all, y = y_binary)) +
  # Add the perfect calibration diagonal
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray50") +
  
  # Add the smoothed calibration curve
  # span=0.7 is a good starting point for smoothness
  stat_smooth(method = "loess", formula = y ~ x, color = "#2c3e50", 
              fill = "#3498db", alpha = 0.2, size = 1.2) +
  
  # Add a rug to show prediction density
  geom_rug(sides = "b", alpha = 0.1) +
  
  # Styling
  scale_x_continuous(limits = c(0, 1), name = "Predicted Probability") +
  scale_y_continuous(limits = c(0, 1), name = "Observed Probability") +
  theme_bw() +
  theme(axis.line = element_line(colour = "black"),
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        panel.border = element_blank(),
        panel.background = element_blank()) +
  theme(axis.text = element_text(size = 12, color = "black")); g
ggsave(plot = g, filename = paste0(results, "/model_calibration.png"), width = 6, height = 5, dpi = 600, units = "in")
