install_if_missing <- function(pkg){
  if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg)
}
pkgs <- c("text2vec", "tidyverse", "caret", "glmnet", "xgboost", "pROC", "stopwords", "Matrix", "data.table")
lapply(pkgs, install_if_missing)




library(text2vec)
library(tidyverse)
library(caret)
library(glmnet)
library(xgboost)
library(pROC)
library(stopwords)
library(Matrix)
library(data.table)
set.seed(123) 




# 2) Load dataset
# Option A: If you have a CSV file (recommended)
# The CSV should have at least two columns: "review" and "sentiment"
# - review: text of the customer review
# - sentiment: either "positive"/"negative" or 1/0
# Example: data <- read_csv("reviews.csv")
#
# Option B: If you don't have a dataset, use a small simulated sample here:

if(!exists("data")){
  data <- tibble(
    review = c(
      "Great product, works exactly as described. Fast shipping!",
      "Terrible. Broke after one use. Return process was awful.",
      "Quality is excellent, I will buy again.",
      "Not worth the money. Cheap materials and slow delivery.",
      "Amazing customer service and product exceeded expectations.",
      "Product arrived damaged. Very disappointed.",
      "Very happy with purchase. Value for money!",
      "The item does not match the photo. Misleading description."
    ),
    sentiment = c("positive", "negative", "positive", "negative", "positive", "negative", "positive", "negative")
  )
}
# Inspect
glimpse(data)




# 3) Basic text cleaning function (customize as needed)
clean_text <- function(text){
  text %>%
    str_replace_all("[\r\n]", " ") %>%
    str_replace_all("http\\S+\\s*", " ") %>%
    str_replace_all("[^[:alnum:][:space:]'’-]", " ") %>%  # keep apostrophes and dash
    str_to_lower() %>%
    str_squish()
}

data <- data %>% mutate(review_clean = clean_text(review),
                        sentiment = case_when(
                          sentiment %in% c("positive", "pos", "1", 1, "1.0") ~ "positive",
                          sentiment %in% c("negative", "neg", "0", 0, "0.0") ~ "negative",
                          TRUE ~ as.character(sentiment)
                        ))


data$sentiment <- factor(data$sentiment, levels = c("negative", "positive"))




# 4) Train/test split
set.seed(123)
train_idx <- createDataPartition(data$sentiment, p = 0.8, list = FALSE)
train_df <- data[train_idx, ]
test_df  <- data[-train_idx, ]



# 5) Create TF-IDF matrix with text2vec
# Prepare iterator over tokens
it_train <- itoken(train_df$review_clean, 
                   tokenizer = word_tokenizer,
                   progressbar = FALSE)
# Create vocabulary and prune (adjust min term freq depending on dataset size)
vocab <- create_vocabulary(it_train, stopwords = stopwords::stopwords("en")) %>%
  prune_vocabulary(term_count_min = 2, doc_proportion_max = 0.7) 

# If vocab is empty (small sample), lower the min threshold
if (nrow(vocab) == 0){
  vocab <- create_vocabulary(it_train, stopwords = stopwords::stopwords("en")) %>%
    prune_vocabulary(term_count_min = 1, doc_proportion_max = 0.9)
}
# Vectorizer and DTM (counts)
vectorizer <- vocab_vectorizer(vocab)
dtm_train_counts <- create_dtm(it_train, vectorizer)  # dgCMatrix
# TF-IDF transform
tfidf <- TfIdf$new()
dtm_train_tfidf <- tfidf$fit_transform(dtm_train_counts)  # sparse matrix



# Make sure text2vec and stopwords are installed
install.packages("text2vec")
install.packages("stopwords")
# Load the libraries
library(text2vec)
library(stopwords)



# 6) Transform test set using the same vocabulary & tfidf transformer
it_test <- itoken(test_df$review_clean,
                  tokenizer = word_tokenizer,
                  progressbar = FALSE)
dtm_test_counts <- create_dtm(it_test, vectorizer)
dtm_test_tfidf <- tfidf$transform(dtm_test_counts)



# 7) Prepare labels (numeric for models)
y_train <- as.numeric(train_df$sentiment) - 1  # negative=0, positive=1
y_test  <- as.numeric(test_df$sentiment) - 1




# Install glmnet package (run only once)
install.packages("glmnet")
# Load required libraries
library(glmnet)
library(caret)
library(pROC)


# Install tidyverse (if not already installed)
install.packages("tidyverse")
# Load tidyverse (includes dplyr, ggplot2, etc.)
library(tidyverse)



library(caret)
library(tidyverse)  # <-- provides %>%

set.seed(123)

train_idx <- createDataPartition(data$sentiment, p = 0.8, list = FALSE)
train_df <- data[train_idx, ]
test_df  <- data[-train_idx, ]

# Clean empty rows
train_df <- train_df %>% filter(!is.na(review_clean) & review_clean != "")
test_df  <- test_df %>% filter(!is.na(review_clean) & review_clean != "")

# Convert to numeric labels
y_train <- as.numeric(train_df$sentiment) - 1  # 0=neg, 1=pos
y_test  <- as.numeric(test_df$sentiment) - 1

# Check distribution of test labels
table(y_test)



install.packages("xgboost")

library(xgboost)


library(caret)
set.seed(123)

# Ensure class distribution is preserved
train_idx <- createDataPartition(data$sentiment, p = 0.8, list = FALSE)
train_df <- data[train_idx, ]
test_df  <- data[-train_idx, ]

# Remove empty/NA reviews
train_df <- train_df %>% filter(!is.na(review_clean) & review_clean != "")
test_df  <- test_df %>% filter(!is.na(review_clean) & review_clean != "")

# Numeric labels
y_train <- as.numeric(train_df$sentiment) - 1
y_test  <- as.numeric(test_df$sentiment) - 1

table(y_test)  # should have both 0 and 1




eval_metrics <- function(true_y, pred_y, pred_prob = NULL){
  cm <- confusionMatrix(factor(pred_y, levels = c(0,1)),
                        factor(true_y, levels = c(0,1)))
  
  precision <- posPredValue(factor(pred_y, levels = c(0,1)),
                            factor(true_y, levels = c(0,1)), positive = "1")
  recall <- sensitivity(factor(pred_y, levels = c(0,1)),
                        factor(true_y, levels = c(0,1)), positive = "1")
  f1 <- ifelse((precision + recall) == 0, 0, 2*precision*recall/(precision+recall))
  
  auc <- NA
  if(!is.null(pred_prob) && length(unique(true_y))==2){  # Only compute AUC if 2 classes exist
    roc_obj <- roc(true_y, pred_prob)
    auc <- auc(roc_obj)
  }
  
  list(confusion = cm$table,
       accuracy = cm$overall["Accuracy"],
       precision = precision,
       recall = recall,
       F1 = f1,
       AUC = auc)
}





library(glmnet)

set.seed(123)

# Cross-validation to find best lambda
cv_glmnet <- cv.glmnet(
  x = dtm_train_tfidf, 
  y = y_train, 
  family = "binomial", 
  alpha = 1, 
  nfolds = 5, 
  type.measure = "auc"
)

best_lambda <- cv_glmnet$lambda.min

# Train final model
glmnet_model <- glmnet(
  x = dtm_train_tfidf, 
  y = y_train, 
  family = "binomial", 
  alpha = 1, 
  lambda = best_lambda
)

# Predict on test set
pred_prob_glmnet <- predict(glmnet_model, dtm_test_tfidf, type = "response")[,1]
pred_label_glmnet <- ifelse(pred_prob_glmnet >= 0.5, 1, 0)

# Evaluate
metrics_glmnet <- eval_metrics(y_test, pred_label_glmnet, pred_prob_glmnet)
cat("GLMNET Metrics:\n")
print(metrics_glmnet)




library(xgboost)

# Convert TF-IDF matrices to DMatrix
dtrain <- xgb.DMatrix(data = dtm_train_tfidf, label = y_train)
dtest  <- xgb.DMatrix(data = dtm_test_tfidf, label = y_test)

params <- list(
  objective = "binary:logistic",
  eval_metric = "auc",
  max_depth = 6,
  eta = 0.1,
  subsample = 0.8,
  colsample_bytree = 0.8
)

set.seed(123)
xgb_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 100,
  watchlist = list(train=dtrain),
  early_stopping_rounds = 10,
  verbose = 0,
  maximize = TRUE
)

# Predict
pred_prob_xgb <- predict(xgb_model, dtest)
pred_label_xgb <- ifelse(pred_prob_xgb >= 0.5, 1, 0)

# Evaluate
metrics_xgb <- eval_metrics(y_test, pred_label_xgb, pred_prob_xgb)
cat("XGBoost Metrics:\n")
print(metrics_xgb)




comparison <- tibble(
  model = c("GLMNET", "XGBoost"),
  accuracy = c(metrics_glmnet$accuracy, metrics_xgb$accuracy),
  precision = c(metrics_glmnet$precision, metrics_xgb$precision),
  recall = c(metrics_glmnet$recall, metrics_xgb$recall),
  F1 = c(metrics_glmnet$F1, metrics_xgb$F1),
  AUC = c(as.numeric(metrics_glmnet$AUC), as.numeric(metrics_xgb$AUC))
)
print(comparison)


library(ggplot2)

library(tidyr)
comparison_long <- comparison %>%
  pivot_longer(
    cols = -model,
    names_to = "metric",
    values_to = "value"
  )



ggplot(comparison_long, aes(x = metric, y = value, fill = model)) +
  geom_bar(stat = "identity", position = "dodge") +
  theme_minimal() +
  labs(
    title = "Model Performance Comparison",
    x = "Metrics",
    y = "Value",
    fill = "Model"
  ) +
  scale_y_continuous(limits = c(0, 1))  # Metrics like accuracy/F1/AUC are 0-1



ggplot(comparison_long, aes(x = model, y = value, fill = model)) +
  geom_bar(stat = "identity") +
  facet_wrap(~metric, scales = "free_y") +
  theme_minimal() +
  labs(title = "Model Performance Metrics", x = "Model", y = "Value") +
  theme(legend.position = "none")






library(tidyverse)

# Prepare data: pivot longer and replace NA values with 0
comparison_long <- comparison %>%
  pivot_longer(
    cols = -model,
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(value = ifelse(is.na(value), 0, value))

# Faceted bar plot for each metric
ggplot(comparison_long, aes(x = model, y = value, fill = model)) +
  geom_bar(stat = "identity", width = 0.6) +
  facet_wrap(~metric, scales = "free_y") +
  theme_minimal(base_size = 12) +
  labs(
    title = "Model Performance Metrics Comparison",
    x = "Model",
    y = "Value"
  ) +
  theme(
    legend.position = "none",
    strip.text = element_text(face = "bold", size = 12),
    axis.text.x = element_text(angle = 45, hjust = 1)
  ) +
  geom_text(aes(label = round(value, 2)), 
            position = position_stack(vjust = 0.5), size = 4)


accuracy_glmnet <- sum(pred_label_glmnet == y_test) / length(y_test)
print(paste("GLMNET Accuracy:", round(accuracy_glmnet, 3)))


accuracy_xgb <- sum(pred_label_xgb == y_test) / length(y_test)
print(paste("XGBoost Accuracy:", round(accuracy_xgb, 3)))



library(caret)
library(pROC)

# Confusion matrix
cm_xgb <- confusionMatrix(factor(pred_label_xgb, levels = c(0,1)),
                          factor(y_test, levels = c(0,1)))

precision_xgb <- posPredValue(factor(pred_label_xgb, levels = c(0,1)),
                              factor(y_test, levels = c(0,1)), positive = "1")
recall_xgb <- sensitivity(factor(pred_label_xgb, levels = c(0,1)),
                          factor(y_test, levels = c(0,1)), positive = "1")
f1_xgb <- ifelse((precision_xgb + recall_xgb) == 0, 0,
                 2 * precision_xgb * recall_xgb / (precision_xgb + recall_xgb))

# AUC (if test set has both classes)
auc_xgb <- NA
if(length(unique(y_test)) == 2){
  roc_obj <- roc(y_test, pred_prob_xgb)
  auc_xgb <- auc(roc_obj)
}

# Print metrics
cat("XGBoost Metrics:\n")
cat("Accuracy:", round(accuracy_xgb,3), "\n")
cat("Precision:", round(precision_xgb,3), "\n")
cat("Recall:", round(recall_xgb,3), "\n")
cat("F1-score:", round(f1_xgb,3), "\n")
cat("AUC:", round(as.numeric(auc_xgb),3), "\n")




library(tibble)
comparison <- tibble(
  model = c("GLMNET", "XGBoost"),
  accuracy  = c(metrics_glmnet$accuracy, metrics_xgb$accuracy),
  precision = c(metrics_glmnet$precision, metrics_xgb$precision),
  recall    = c(metrics_glmnet$recall, metrics_xgb$recall),
  F1        = c(metrics_glmnet$F1, metrics_xgb$F1),
  AUC       = c(as.numeric(metrics_glmnet$AUC), as.numeric(metrics_xgb$AUC))
)
print(comparison)



library(tidyverse)
comparison_long <- comparison %>%
  pivot_longer(
    cols = -model,
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(value = ifelse(is.na(value), 0, value))  # Replace NA with 0 for plotting
