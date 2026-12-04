# ---------------------------------------------------------------------------------------------------------------------------------------------
# Decision threshold tuning and error analysis
# Last modified: 16 November 2026
# ---------------------------------------------------------------------------------------------------------------------------------------------


# ---------- LIBRARIES ----------
import os
import numpy as np
import pandas as pd

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


# ---------- LOADING THE PATH ----------
Develop_dir = r"E:\Tilburg_University\Master_Thesis_2026\Output_Factorial_Design\development_set_(85%)"  # Stores CSV filename for development set
Test_dir = r"E:\Tilburg_University\Master_Thesis_2026\Output_Factorial_Design\test_set_(15%)"            # Stores CSV filename for test set

df_dev = pd.read_csv(Develop_dir)       # Reading development set CSV file into pandas dataframe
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

df_dev_engineered = featuring_engineering(df_dev)   # Apply feature_engineering function on the development set
df_test_engineered = featuring_engineering(df_test) # Apply feature_engineering function on the test set


# ---------- PREPARE DATAFRAMES ----------
drops_columns = ["Stain", "Huang_s", "pixels/mm", "Stratification_key", "Area", "Perim.", "Major", "Minor", "AR"]   # Columns to be dropped from the dataframes

X_dev = df_dev_engineered.drop(columns = drops_columns) # Dropping columns from development set based on drops_columns
y_dev = df_dev_engineered["Stain"]                      # Set y in development set to target feature

X_test = df_test_engineered.drop(columns = drops_columns) # Dropping columns from test set based on drops_columns
y_test = df_test_engineered["Stain"]                      # Set y in test set to target feature


# ---------- SPLITTING DEVELOPMENT SET: TRAINING (80%) AND VALIDATION (20%) ----------
print("SPLITTING THE DEVELOPMENT SET")

stratification_key = df_dev_engineered["Stratification_key"]   # Composite key combining 'Stain' + 'Substrate_source' (present in development set, due to splitting strategy in Factorial_design.py)

X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, 
                                                  test_size = 0.2,
                                                  random_state = 42, 
                                                  stratify = stratification_key)    # Splits 80% for training and cross-validation and 20% for validaiton, preserving 'stratification_key' proportions in both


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


# ---------- DECISION THRESHOLD TUNING: ON VALIDATION SET ----------
print("\n TUNING DECISION THRESHOLD: on Validation Set")

lda.fit(X_train, y_train)                                   # Train LDA model using training set
lda_val_preds = lda.predict_proba(X_val)[:, 1]              # Predict class (parent = 1) for LDA on X_val

rf_best_model.fit(X_train, y_train)                         # Train RF model using training set
rf_val_preds = rf_best_model.predict_proba(X_val)[:, 1]     # Predict class (parent = 1) for RF on X_val

xgb_best_model.fit(X_train, y_train)                        # Train XGBoost model using training set
xgb_val_preds = xgb_best_model.predict_proba(X_val)[:, 1]   # Predict class (parent = 1) for XGBoost on X_val

threshold = np.linspace(0.01, 0.99, 99) # Creates 99 evenly spaced probability thresholds [0.01 - 0.99]
optimized_threshold = {}                # Create dictionary to story the best threshold per classifier

for name, preds in [("LDA", lda_val_preds), ("RF", rf_val_preds), ("XGB", xgb_val_preds)]: # Loop over models validation probabilities
    f05_scores = [fbeta_score(y_val, (preds >= t).astype(int), beta = 0.5, zero_division = 0) for t in threshold]   # Computes F0.5 at every threshold t
    best_t = threshold[np.argmax(f05_scores)]                                                                       # Picks threshold t that achieves highest F0.5 score 
    optimized_threshold[name] = best_t                                                                              # Saves optimal threshold per classifier in dictionary
    print(f"{name} Optimal threshold: {best_t:.4f} (Max F0.5: {max(f05_scores):.4f})")


# ---------- ERROR ANALYSIS: ON HOLD-OUT TEST SET ----------
print("\n RUNNING ERROR ANALYSIS: on Test Set")

lda_test_preds = lda.predict_proba(X_test)[:, 1]            # Predict class (parent = 1) for LDA on hold-out test set
rf_test_preds = rf_best_model.predict_proba(X_test)[:, 1]   # Predict class (parent = 1) for RF on hold-out test set
xgb_test_preds = xgb_best_model.predict_proba(X_test)[:, 1] # Predict class (parent = 1) for XGBoost on hold-out test set

# Combine validation features, true labels and tuned model predictions
df_error = X_test.copy()                # Copy test features into new dataframe to attach predictions and error flags
df_error["True_label"] = y_test.values  # Add true predictions labels of the target variable (parent = 1, satellite = 0)

for name, test_preds in [("LDA", lda_test_preds), 
                         ("RF", rf_test_preds), 
                         ("XGB", xgb_test_preds)]:                  # Loops through each classifier's test probability 
    df_error[f"{name}_prob"] = test_preds                           # Stores raw predicited probabilty for target class (parent = 1)
    best_t = optimized_threshold[name]                              # Use optimal decision threshold for current classifier
    df_error[f"{name}_pred"] = (test_preds >= best_t).astype(int)   # Convert probability to binary predictions (1 if >= optimal threshold, else 0)

# RAW confusion matrix counts (TP, TN, FP, FN) for each model
print("\n RAW CONFUSION MATRIX COUNTS....")

for name in ["LDA", "RF", "XGB"]:   # Loop over the three classifiers
    tn, fp, fn, tp = confusion_matrix(df_error["True_label"],           # Compute confusion matrix for current classifier comparing true vs. predicted labels
                                      df_error[f"{name}_pred"]).ravel() # Flatten matrix into, TN, FP, FN, TP
    print(f"{name} --> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")         # Print confusion matrix for current classifier

# Shared errors between the models 
df_error["Shared_Error_All"] = ((df_error["LDA_pred"] != df_error["True_label"]) &          # Shared error is TRUE when LDA predict wrong label...
                                (df_error["RF_pred"] != df_error["True_label"]) &           # ... RF predicts wrong label...
                                (df_error["XGB_pred"] != df_error["True_label"]))           # ... and XGBoost predicts wrong label for the same instance in the hold-out test set

print(f"  - Errors made by ALL models simultaneously: {df_error['Shared_Error_All'].sum()}")# Count of all instances misclassified by all three classifiers

# Possible misclassification triggers based on key features
"""
The key features are based on the features that have the most influence on the model training
This is based on the feature importance plot for RF/XGBoost and the coefficient plot for LDA (Thesis_Plots.py)
"""
key_features_to_check = ["Perim._log", "Area_log", "Minor_log", "Major_log", "Elongation", "Round", "Compactness"]  # Subset of feature to check
summary_dfs = []                                                                                                    # Create list to collect the feature mean tables per classifier 

for name in ["LDA", "RF", "XGB"]:   # Loop over each classifier to group test instances by outcome
    temp_col = f"{name}_Error_type" # Column name for model specific error category
    df_error[temp_col] = "Correct"  # Default all instances to 'Correct'
    df_error.loc[(df_error["True_label"] == 0) & (df_error[f"{name}_pred"] == 1), temp_col] = f"{name}_False_Positive"  # Marks false positives 
    df_error.loc[(df_error["True_label"] == 1) & (df_error[f"{name}_pred"] == 0), temp_col] = f"{name}_False_Negative"  # Marks false negatives
    
    model_summary = df_error.groupby(temp_col)[key_features_to_check].mean().T  # Calculate mean of each feature per outcome <-- transposed (Features are now instances)
    summary_dfs.append(model_summary)                                           # Appends models summary table to list 

multi_model_error_summary = pd.concat(summary_dfs, axis = 1)    # Combine LDA, RF and XGBoost mean summaries side by side

# Impact of substrates on errors
sub_cols = [c for c in df_error.columns if "Substrate" in c]                                    # Find one-hot encoded substrate columns in df_error
df_error["Substrate"] = df_error[sub_cols].idxmax(axis = 1).str.replace("Substrate_source_", "")# Rename substrate labels for dummy columns, excluding the digits

sub_error_records = []  # Create list to collect errors for each substrate per model

for sub, grp in df_error.groupby("Substrate"):  # Loop through each instance by substrate
    for name in ["LDA", "RF", "XGB"]:           # Loop through each model with current substrate group
        tn, fp, fn, tp = confusion_matrix(grp["True_label"], grp[f"{name}_pred"],   # Compute confusion matrix for current classifier comparing true vs. predicted labels
                                          labels = [0, 1]).ravel()                  # Flatten matrix into, TN, FP, FN, TP
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0                              # Calculate false negative rate (missed parent class out of all true parents)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0                              # Calculate false positive rate (false alarms out of all true satellites)
        sub_error_records.append({"Substrate": sub,                                 # Current substrate
                                  "Model": name,                                    # Current classifier
                                  "Total_N": len(grp),                              # Total amount of instances for current substrate
                                  "TP": tp,                                         # Amount of true positives
                                  "FN": fn,                                         # Amount of false negatives
                                  "FP": fp,                                         # Amount of false positives
                                  "TN": tn,                                         # Amount of true negatives
                                  "FNR (Missed Parents)": round(fnr, 4),            # Calculated false negative rate, rounded to 4 decimals
                                  "FPR (False Alarms)": round(fpr, 4)})             # Calculated false positive rate, rounded to 4 decimals
df_substrate_errors = pd.DataFrame(sub_error_records)   # Convert substrate error records list into a pandas dataframe


# ---------- QUANTITATIVE EFFECT SIZE (COHEN'S D): ON HOLD-OUT TEST SET ----------
# Create cohens_d function
"""
This function computes standardized mean difference using Cohen's d
It is a measure of effect size that expresses the difference between two group means in std. units
It tells how meaningful the difference is
"""
def cohens_d(group1, group2):
    n1, n2 = len(group1), len(group2)                                       # Sample sizes of two comparison groups
    if n1 < 2 or n2 < 2:                                                    # Needs at least 2 observations per group to be able to compute sample variance
        return np.nan                                                       # Return NaN if the requirement of 2 observations is not met
    var1, var2 = np.var(group1, ddof = 1), np.var(group2, ddof = 1)         # Unbiased sample variance for both groups
    pooled_std = np.sqrt(((n1-1) * var1 + (n2-1) * var2) / (n1 + n2 -2))    # Pooled std. across both groups
    return (np.mean(group1) - np.mean(group2)) / (pooled_std + 1e-8)        # Difference in means divided by pooled Std. 

effect_size_records = []            # Create list to store Cohens's d results
for name in ["LDA", "RF", "XGB"]:   # Loops over each classifier 
    tp_df = df_error[(df_error["True_label"] == 1) & (df_error[f"{name}_pred"] == 1)]   # True positive 
    fn_df = df_error[(df_error["True_label"] == 1) & (df_error[f"{name}_pred"] == 0)]   # False negative
    tn_df = df_error[(df_error["True_label"] == 0) & (df_error[f"{name}_pred"] == 0)]   # True negative
    fp_df = df_error[(df_error["True_label"] == 0) & (df_error[f"{name}_pred"] == 1)]   # False positive

    for feat in key_features_to_check:  # Loops over each feature for the selected features and computes it's effect sizes
        effect_size_records.append({"Model": name,                                                      # Current classifier
                                    "Feature": feat,                                                    # Feature currently computed
                                    "Cohen_d_FN_vs_TP": round(cohens_d(fn_df[feat], tp_df[feat]), 3),   # Effect size comparing missed positives againt true positives
                                    "Cohen_d_FP_vs_TN": round(cohens_d(fp_df[feat], tn_df[feat]), 3)})  # Effect size comparing false alarms against true negatives

df_effect_sizes = pd.DataFrame(effect_size_records) # Convert list with effect sizes into a pandas dataframe


# ---------- EXPORTING ERROR ANALYSIS RESULTS AND COHEN'S D RESULTS TO EXCEL ----------
output_dir = r"E:\Tilburg_University\Master_Thesis_2026\Output_Error_Analysis"                                   # Folder name for exported output files
excel_path = os.path.join(output_dir, "Error_Analysis_Test_Set.xlsx")   # Builds path to output the Excel workbook

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    for name in ["LDA", "RF", "XGB"]:   # Loops over every model to write FP and FN sheets for each separately
        df_error[(df_error["True_label"] == 0) & (df_error[f"{name}_pred"] == 1)].to_excel(writer, sheet_name = f"{name}_False_Positives", index = False) # Write FP rows for current classifier
        df_error[(df_error["True_label"] == 1) & (df_error[f"{name}_pred"] == 0)].to_excel(writer, sheet_name = f"{name}_False_Negatives", index = False) # Write FN rows for current classifier
    
    multi_model_error_summary.to_excel(writer, sheet_name = "Multi_Model_Error_Summary", index = True)  # Write feature mean error table
    df_substrate_errors.to_excel(writer, sheet_name = "Substrate_Disparate_Impact", index = False)      # Write substrate FNR and FPR table

    df_effect_sizes.to_excel(writer, sheet_name = "Effect_Sizes_Cohens_d", index = False)               # Write Cohen'd effect size table

print(f"\nError analysis successfully completed on the test set and exported to:\n{excel_path}")