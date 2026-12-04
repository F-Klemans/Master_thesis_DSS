# ---------------------------------------------------------------------------------------------------------------------------------------------
# Model evaluation on hold-out test set
# Last modified: 18 November 2026
# ---------------------------------------------------------------------------------------------------------------------------------------------


# ---------- LIBRARIES ----------
import os
import numpy as np
import pandas as pd

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, fbeta_score, accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


# ---------- LOADING THE PATH ----------
Develop_dir = r"E:\Tilburg_University\Master_Thesis_2026\Output_Factorial_Design\development_set_(85%)"  # Stores CSV filename for development set
Test_dir = r"E:\Tilburg_University\Master_Thesis_2026\Output_Factorial_Design\test_set_(15%)"            # Stores CSV filename for test set

df_train = pd.read_csv(Develop_dir)       # Reading development set CSV file into pandas dataframe
df_test = pd.read_csv(Test_dir)         # Reading test set CSV file into pandas dataframe


# ---------- ADVANCED FEATURE-ENGINEERING FUNCTION ----------
def featuring_engineering(df): 
    df = df.copy() 
    skewed_cols = ["Area", "Perim.", "Major", "Minor", "AR"]    # Heavily right skewed columns
    for col in skewed_cols:                                     # Loop over selected skewed columns                   
        df[f"{col}_log"] = np.log1p(df[col])                    # Apply log transformation on right-skewed columns to normalize distribution 

    df["Elongation"] = df["Major"] / (df["Minor"] + 1e-5)                       # Create elongation feature using 'Major' and 'Minor'
    df["Compactness"] = (4 * np.pi * df["Area"]) / ((df["Perim."] ** 2) + 1e-5) # Crearte compactness feature using circularity formula with small stablizing constant
    df["Solidity_inverted"] = 1.0 - df["Solidity"]                              # Create solidity_inverted to isolate irregular boundaries
    df["Intensity_range"] = df["Max"] - df["Min"]                               # Create intensity_range as difference between 'Min' and 'Max' intensities
    df["Intensity_ratio"] = df["Max"] / (df["Min"] + 1e-5)                      # Create intensity_ratio as 'Max' divided by 'Min' with a small stabalizing constance

    return df   # Return df including engineered features

df_train = featuring_engineering(df_train)  # Apply feature_engineering function on the development set <-- refer to as training set from now on
df_test = featuring_engineering(df_test)    # Apply feature_engineering function on the test set


# ---------- PREPARE DATAFRAMES ----------
drops_columns = ["Stain", "Huang_s", "pixels/mm", "Stratification_key", "Area", "Perim.", "Major", "Minor", "AR"]   # Columns to be dropped from the dataframes

X_train = df_train.drop(columns = drops_columns) # Dropping columns from training set based on drops_columns
y_train = df_train["Stain"]                      # Set y in training set to target feature

X_test = df_test.drop(columns = drops_columns) # Dropping columns from test set based on drops_columns
y_test = df_test["Stain"]                      # Set y in test set to target feature


# ---------- INITIALIZE MODELS ----------
# Initialize LDA model
lda_model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()) # Scale feature per fold before fitting LDA

# Initialize best RF model based on hyperparameter tuning (Hyperparameter_Tuning_Model.py)
rf_model = RandomForestClassifier(n_estimators = 200,               # Number of trees
                                       max_depth = 15,              # Number of maximum depth
                                       min_samples_split = 2,       # Minimum number of samples needed at an internal node before splitting
                                       min_samples_leaf = 1,        # Minimum number of samples needed to be at the leaf (terminal) node
                                       criterion = "gini",          # Funtion to measure split quality at each node
                                       max_features = "log2",       # Set of how many features are randomly considered when looking for the best split at each node
                                       random_state = 42,           # Fixed seed
                                       class_weight = "balanced")   # Equal class weight for target variable

# Initialize best RF model based on hyperparameter tuning (Hyperparameter_Tuning_Model.py)
xgb_model = XGBClassifier(n_estimators = 100,          # Number of trees
                               learning_rate = 0.01,   # Set of step-sizes shrinkage applied to each tree's prediction
                               max_depth = 6,          # Number of maximum depth
                               min_child_weight = 1,   # Minimum sum of instance weights required in a child node
                               gamma = 0.2,            # Minimum loss reduction required to make a further partition on a leaf node
                               random_state = 42,      # Fixed seed
                               eval_metric = "logloss")# Logloss evaluation metrics

# Train models on full training set
lda_model.fit(X_train, y_train) # Train LDA on full 85% training set
rf_model.fit(X_train, y_train)  # Train RF on full 85% training set
xgb_model.fit(X_train, y_train) # Train XGBoost on full 85% training set


# ---------- MODEL EVALUATION ----------
# Predict probabilities on unseen testing set
lda_test_prop = lda_model.predict_proba(X_test)[:,1]    # Predict probability of test set for LDA
rf_test_prop = rf_model.predict_proba(X_test)[:,1]      # Predict probability of test set for RF
xgb_test_prop = xgb_model.predict_proba(X_test)[:,1]    # Predict probability of test set for XGBoost

# Predict the performance of the models of test results
optimal_thresholds = {"LDA": 0.01, 
                      "RF": 0.68,
                      "XGB": 0.47}  # Optimal thresholds for each classifier (based on Error_Analysis.py)

test_results = {}                                                               # Create dictonary for test
test_preds = {"LDA": (lda_test_prop >= optimal_thresholds["LDA"]).astype(int),  # Compare LDA test probability array against tuned decision threshold and casting as integer
              "RF": (rf_test_prop >= optimal_thresholds["RF"]).astype(int),     # Compare RF test probability array against tuned decision threshold and casting as integer
              "XGB": (xgb_test_prop >= optimal_thresholds["XGB"]).astype(int)}  # Compare XGBoost test probability array against tuned decision threshold and casting as integer

for name, probs in [("LDA", lda_test_prop),
                    ("RF", rf_test_prop),
                    ("XGB", xgb_test_prop)]:                                # Loop for pairing each classifier with test probability predictions
    preds = test_preds[name]                                                # Retrieve binary prediction array for current classifier
    pr_auc = average_precision_score(y_test, probs)                         # Compute PR-AUC using true labels and predicited probability
    Fbeta_score = fbeta_score(y_test, preds, beta = 0.5, zero_division = 0) # Compute F0.5 score from y_test and predictions
    accuracy = accuracy_score(y_test, preds)                                # Compute overall classification accuracy

    print(f"\n --- {name} ----")                                        # Current model       
    print(f"Optimal threshold used: {optimal_thresholds[name]:.2f}")    # Optimal classifier decision threshold of current model
    print(f"Test PR-AUC: {pr_auc}")                                     # PR-AUC score of current model
    print(f"Test F0.5-score: {Fbeta_score}")                            # F0.5 score of current classifier
    print(f"Accuracy score: {accuracy}")                                # Accuracy score of current classifier

    print("\n Classification report:")
    print(classification_report(y_test, preds, digits = 4))             # Generate text report of precision, recall, F1 score and suppoer per class (parent = 1, satellite = 0)

    print("\n Confusion matrix:")
    print(confusion_matrix(y_test, preds))                              # Generate and compute confusion matrix (TN, FP, FN, TP)

# Export test performances
output_dir = r"E:\Tilburg_University\Master_Thesis_2026\Output_Test_Performance" # Output folder where Excel file will be saved

df_test_output = X_test.copy()                  # Create copy of X_test to append predictions and labels without modifying original dataframe
df_test_output["True_label"] = y_test.values    # Add column with the ground truth test labels (parent = 1, satellite = 0)
for name in ["LDA", "RF", "XGB"]:               # Loop over all three classifiers
  df_test_output[f"{name}_prob"] = (lda_test_prop if name == "LDA"      # Assign lda_test_prop when classifier is LDA
                                    else (rf_test_prop if name == "RF"  # Assign rf_test_prop when classifier is RF
                                          else xgb_test_prop))          # Assign xgb_test_prop when classifier is XGBoost
  df_test_output[f"{name}_pred"] = test_preds[name] # Add test predictions for the current model

test_excel_path = os.path.join(output_dir, "Final_Holdout_Test_Evaluation.xlsx")    # Create Excel workbook path
df_test_output.to_excel(test_excel_path, index = False)                             # Export test output to Excel file

print("\nFinal test set evaluation results exported successfully")