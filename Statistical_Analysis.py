# ---------------------------------------------------------------------------------------------------------------------------------------------
# Statistical Friedman test Analysis
# Last modified: 16 November 2026
# ---------------------------------------------------------------------------------------------------------------------------------------------


# ---------- LIBRARIES ----------
import os
import numpy as np
import pandas as pd
import scipy.stats as stats

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


# ---------- LOADING THE PATH ----------
Develop_dir = r"E:\Tilburg_University\Master_Thesis_2026\Output_Factorial_Design\development_set_(85%)"  # Stores CSV filename
df = pd.read_csv(Develop_dir)           # Reading CSV file into pandas dataframe


# ---------- ADVANCED FEATURE-ENGINEERING ----------
skewed_cols = ["Area", "Perim.", "Major", "Minor", "AR"]    # Heavily right skewed columns
for col in skewed_cols:                                     # Loop over selected skewed columns
    df[f"{col}_log"] = np.log1p(df[col])                    # Apply log transformation on right-skewed columns to normalize distribution 

df["Elongation"] = df["Major"] / (df["Minor"] + 1e-5)                       # Create elongation feature using 'Major' and 'Minor'
df["Compactness"] = (4 * np.pi * df["Area"]) / ((df["Perim."] ** 2) + 1e-5) # Crearte compactness feature using circularity formula with small stablizing constant
df["Solidity_inverted"] = 1.0 - df["Solidity"]                              # Create solidity_inverted to isolate irregular boundaries
df["Intensity_range"] = df["Max"] - df["Min"]                               # Create intensity_range as difference between 'Min' and 'Max' intensities
df["Intensity_ratio"] = df["Max"] / (df["Min"] + 1e-5)                      # Create intensity_ratio as 'Max' divided by 'Min' with a small stabalizing constance


# ---------- PREPARE DATAFRAME ----------
X = df.drop(columns = ["Stain", "Huang_s", "pixels/mm", "Stratification_key", "Area", "Perim.", "Major", "Minor", "AR"])  # Drop columns that should not be included in the model training
y = df["Stain"]                                                                                                           # Set y to target feature


# ---------- SPLITTING DEVELOPMENT SET: TRAINING (80%) AND VALIDATION (20%) ----------
print("SPLITTING THE DEVELOPMENT SET")

stratification_key = df["Stratification_key"]   # Composite key combining 'Stain' + 'Substrate_source' (present in development set, due to splitting strategy in Factorial_design.py)

X_train, X_val, y_train, y_val = train_test_split(X, y, 
                                                  test_size = 0.2,
                                                  random_state = 42, 
                                                  stratify = stratification_key)    # Splits 80% for training and cross-validation and 20% for validaiton, preserving 'stratification_key' proportions in both

print(f"    Development set is split: Training ({X_train.shape}), Validation ({X_val.shape})")


# ---------- CROSS-VALIDATION STRATEGY ----------
cv = StratifiedKFold(n_splits = 10, shuffle = True, random_state = 42)   # 10-fold stratified cv splitting on training inside the GridSearchCV for Friedman analysis


# ---------- INITIALIZE MODELS ----------
# Initialize LDA model
lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()) # Scale feature per fold before fitting LDA

# Initialize best RF model based on hyperparameter tuning (Hyperparameter_Tuning_Model.py)
rf_best_model = RandomForestClassifier(n_estimators = 200,          # Number of trees
                                       max_depth = 15,              # Number of maximum depth
                                       min_samples_split = 2,       # Minimum number of samples needed at an internal node before splitting
                                       min_samples_leaf = 1,        # Minimum number of samples needed to be at the leaf (terminal) node
                                       criterion = "gini",          # Funtion to measure split quality at each node
                                       max_features = "log2",       # Set of how many features are randomly considered when looking for the best split at each node
                                       random_state = 42,           # Fixed seed
                                       class_weight = "balanced")   # Equal class weight for target variable

# Initialize best RF model based on hyperparameter tuning (Hyperparameter_Tuning_Model.py)
xgb_best_model = XGBClassifier(n_estimators = 100,          # Number of trees
                               learning_rate = 0.01,        # Set of step-sizes shrinkage applied to each tree's prediction
                               max_depth = 6,               # Number of maximum depth
                               min_child_weight = 1,        # Minimum sum of instance weights required in a child node
                               gamma = 0.2,                 # Minimum loss reduction required to make a further partition on a leaf node
                               random_state = 42,           # Fixed seed
                               eval_metric = "logloss")     # Logloss evaluation metrics


# ---------- STATISTICAL ANALYSIS: FRIEDMAN TEST ----------
# Run cross-validation to collect fold scores for Friedman test
fold_scores = {"LDA": [],
               "Random Forest": [],
               "XGBoost": []}           # Creating dictorary with empty lists for each classifier to collect scores for each fold

# Loop iterates over train and validation splits generated through cross-validation, numbering the fold starting at 1
for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
    X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx] # Obtain X_train and X_val data
    y_tr, y_va = y_train.iloc[train_idx], y_train.iloc[val_idx] # Obtain y_train and y_val data
    
    # LDA for each fold
    lda.fit(X_tr, y_tr)                                     # Fit LDA pipeline on current fold
    lda_preds = lda.predict_proba(X_va)[:, 1]               # Predict class probability (parent = 1) on current fold validation split
    lda_pr_auc = average_precision_score(y_va, lda_preds)   # Calculate PR-AUC comparing true labels against predicted probabilities
    fold_scores["LDA"].append(lda_pr_auc)                   # Append PR-AUC to fold_scores["LDA"]
    
    # Random Forest for each fold
    rf_best_model.fit(X_tr, y_tr)                           # Fit RF pipeline on current 
    rf_preds = rf_best_model.predict_proba(X_va)[:, 1]      # Predict class probability (parent = 1) on current fold validation split     
    rf_pr_auc = average_precision_score(y_va, rf_preds)     # Calculate PR-AUC comparing true labels against predicted probabilities
    fold_scores["Random Forest"].append(rf_pr_auc)          # Append PR-AUC to fold_scores["Random Forest"]
    
    # XGBoost for each fold
    xgb_best_model.fit(X_tr, y_tr)                          # Fit XGBoost pipeline on current 
    xgb_preds = xgb_best_model.predict_proba(X_va)[:, 1]    # Predict class probability (parent = 1) on current fold validation split     
    xgb_pr_auc = average_precision_score(y_va, xgb_preds)   # Calculate PR-AUC comparing true labels against predicted probabilities
    fold_scores["XGBoost"].append(xgb_pr_auc)               # Append PR-AUC to fold_scores["XGBoost"]

df_scores = pd.DataFrame(fold_scores)   # Convert fold_scores dictionary into a dataframe

# Statistical Friedman Test 
chi2_stat, p_val_friedman = stats.friedmanchisquare(df_scores["LDA"], df_scores["Random Forest"], df_scores["XGBoost"]) # Run Friedman test across all classifiers and unpacks test-statistic and p_value
print(f"Friedman Test -> Chi2-statistic: {chi2_stat:.4f}, p-value: {p_val_friedman:.4e}")                               # Print Friedman test statistical outcome    

# Summary statistics for reporting in thesis
summary_stats = pd.DataFrame({"Mean_PR-AUC": df_scores.mean(),
                              "Std_PR-AUC": df_scores.std(),
                              "Median_PR-AUC": df_scores.median()}) # Creates summary dataframe of the mean PR-AUC across folds for each classifier

print("\nModel Performance Summary:")
print(summary_stats.to_string())

# Export statistical results
output_dir = r"E:\Tilburg_University\Master_Thesis_2026\Output_Model_Tuning" # Output Excel workbook path

df_scores.to_excel(os.path.join(output_dir, "Statistical_Analysis_Scores.xlsx"), index = False)  # Export summary statistics to Excel workbook 

print("\nFile exported successfully.")