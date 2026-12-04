# ---------------------------------------------------------------------------------------------------------------------------------------------
# Hyperparameter Tuning Random Forest and XGBoost
# Last modified: 12 November 2026
# ---------------------------------------------------------------------------------------------------------------------------------------------


# ---------- LIBRARIES ----------
import os
import numpy as np
import pandas as pd

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, make_scorer, fbeta_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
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
cv = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)   # 5-fold stratified cv splitting on training inside the GridSearchCV for hyperparameter tuning


# ---------- EVALUATE BASELINE MODEL: LDA ----------
print("\n STARTING WITH THE EVALUATION OF THE MODELS")

print("\n Evaluating baseline model; Linear Discriminant Analysis")
lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()) # Scale feature per fold before fitting LDA

lda.fit(X_train, y_train)                                           # Fit scaling + LDA on the training split
lda_best_model = lda                                                # Store fitted LDA pipeline with tuned models
lda_val_preds = lda.predict_proba(X_val)[:, 1]                      # Predicted probability of positive class (parent = 1) on validation set
lda_PR_AUC = average_precision_score(y_val, lda_val_preds)          # Compute validation PR-AUC for LDA 
print(f"    LDA validation PR-AUC score: {lda_PR_AUC:.3f}") 


# ---------- SCORING METRICS FOR BOTH RF AND XGBOOST ----------
scoring_metrics = {"F0.5": make_scorer(fbeta_score, beta = 0.5, zero_division = 0), # F0.5 scorer for hyperparameter tuning in gridsearch
                   "PR_AUC": "average_precision"}                                   # PR-AUC scores for hyperparameter tuning in gridsearch


# ---------- HYPERPARAMETER TUNING FOR RF ----------
print("\n Tuning first advanced model; Random Forest")
rf = RandomForestClassifier(random_state = 42, class_weight = "balanced")   # Base RF with balanced class weights and fixed seed

rf_param_grid = {"n_estimators": [100, 200, 300],   # Possible number of trees
                 "max_depth": [5, 10, 15, None],    # Possible maximum depth of each tree
                 "min_samples_split": [2, 5, 8],    # Possible minimum number of samples needed at an internal node before splitting
                 "min_samples_leaf": [1, 2, 4],     # Possible minimum number of samples needed to be at the leaf (terminal) node
                 "criterion": ["gini", "entropy"],  # Possible specification functions used to measure split quality at each node
                 "max_features": ["sqrt", "log2"]}  # Possible set of how many features are randomly considered when looking for the best split at each node

rf_grid = GridSearchCV(estimator = rf,              # Tuning RF
                       param_grid = rf_param_grid,  # Grid of hyperparameter options
                       scoring = scoring_metrics,   # Tracking both F0.5 score and PR-AUC across the fold
                       refit="F0.5",                # Refitting the best model on X-train data using highest F0.5 CV mean
                       cv = cv,                     # 5-fold StratifiedKFold on y_train
                       n_jobs = -1,                 # Use of all CPU cores
                       verbose = 2)                 # Print progress of grid search
rf_grid.fit(X_train, y_train)                       # Run 5-fold CV grid search on training data

print(f"    Best Random Forest parameters: {rf_grid.best_params_}")         # Print best RF hyperparameters as dictionary
print(f"    Best Random Forest F0.5 score: {rf_grid.best_score_:.3f}")      # Best F0.5 score

# Evaluate tuned RF on validation set
print("\n Evaluating first advanced model; Random Forest")
rf_best_model = rf_grid.best_estimator_                                 # Retrieve best RF estimator
rf_val_preds = rf_best_model.predict_proba(X_val)[:, 1]                 # Predict probabilities on validation split for RF
rf_val_PR_AUC = average_precision_score(y_val, rf_val_preds)            # Compute validation PR-AUC for tuned RF    
print(f"    Random Forest validation PR-AUC score: {rf_val_PR_AUC:.3f}")


# ---------- HYPERPARAMETER TUNING FOR XGBOOST ----------
print("\n Tuning second advanced model; XGBoost")
xgb = XGBClassifier(random_state = 42, eval_metric = "logloss") # Base RF with logloss evaluation metric and fixed seed

xgb_param_grid = {"n_estimators": [100, 200, 300],          # Possible number of trees
                 "learning_rate": [0.01, 0.02, 0.1, 0.2],   # Possible set of step-sizes shrinkage applied to each tree's prediction
                 "gamma": [0, 0.1, 0.2],                    # Possible set of minimum loss reduction required to make a further partition on a leaf node
                 "max_depth": [3, 6, 8, 10],                # Possible maximum depth of each tree
                 "min_child_weight": [1, 3, 5]}             # Possible set of minimum sum of instance weights required in a child node

xgb_grid = GridSearchCV(estimator = xgb,                # Tuning XGBoost
                       param_grid = xgb_param_grid,     # Grid of hyperparameters options
                       scoring = scoring_metrics,       # Tracking both F0.5 score and PR-AUC across the fold
                       refit="F0.5",                    # Refitting the best model on X-train data using highest F0.5 CV mean
                       cv = cv,                         # 5-fold StratifiedKFold on y_train
                       n_jobs = -1,                     # Use all CPU cores
                       verbose = 2)                     # Print progress of grid search
xgb_grid.fit(X_train, y_train)                          # Run 5-fold CV grid search on training data

print(f"    Best XGBoost parameters: {xgb_grid.best_params_}")      # Print best XGBoost hyperparameters as dictionary
print(f"    Best XGBoost F0.5 score: {xgb_grid.best_score_:.3f}") # Best F0.5 score

# Evaluate tuned XGBoost on validation set
print("\n Evaluating second advanced model; XGBoost")
xgb_best_model = xgb_grid.best_estimator_                       # Retrieve best XGBoost estimator
xgb_val_preds = xgb_best_model.predict_proba(X_val)[:, 1]       # Predict probabilities on validation split for XGBoost
xgb_val_PR_AUC = average_precision_score(y_val, xgb_val_preds)  # Compute validation PR-AUC for tuned XGBoost
print(f"    XGBoost validation PR-AUC score: {xgb_val_PR_AUC:.3f}")


# ---------- HYPERPARAMETER TUNING SUMMARY ----------
# Building summary table comparing all three models
# Note LDA had no gridseach --> np.nan
tuning_summary = pd.DataFrame([{"Model": "Linear Discriminant Analysis",
                                "Best_Params": "Default",
                                "CV_F0.5": np.nan,                          # Not run through gridsearch
                                "Val_PR-AUC": lda_PR_AUC},
                               {"Model": "Random Forest",
                                "Best_Params": str(rf_grid.best_params_),
                                "CV_F0.5": rf_grid.best_score_,
                                "Val_PR-AUC": rf_val_PR_AUC},
                                {"Model": "XGBoost",
                                "Best_Params": str(xgb_grid.best_params_),
                                "CV_F0.5": xgb_grid.best_score_,
                                "Val_PR-AUC": xgb_val_PR_AUC}])

print("\n TUNING SUMMARY:")
print(tuning_summary.to_string(index = False))

excel_path = os.path.join(r"E:\Tilburg_University\Master_Thesis_2026\Output_Model_Tuning\Optimal_Parameters_Models.xlsx")    # Output Excel workbook path

with pd.ExcelWriter(excel_path, engine = "openpyxl") as writer:
    tuning_summary.to_excel(writer, sheet_name = "Optimal_parameters", index = False)   # Export summary table to Excel workbook 