# ---------------------------------------------------------------------------------------------------------------------------------------------
# Factorial design 
# Last modified: 10 November 2026
# ---------------------------------------------------------------------------------------------------------------------------------------------


# ---------- LIBRARIES ----------
import itertools
import pandas as pd
import os

from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, fbeta_score, precision_score, recall_score
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, RandomOverSampler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split


# ---------- LOADING THE PATH ----------
file_dir = r"E:\Tilburg_University\Master_Thesis_2026\Datasets\excel_files\Combined_files_26-08-2026\Combined_dataset_master_thesis.csv"    # Stores CSV filename
df = pd.read_csv(file_dir)                          # Reading CSV file into pandas dataframe


# ---------- CONVERT STRING LABEL OF TARGET VARIABLE ('STAIN) ----------
df["Stain"] = (df["Stain"].str.strip().map({"parent": 1, "satellite": 0}).astype(int))  # Target variable ('Stain') to binary integers (1 = parent, 0 = satellite)


# ---------- CREATE COMPOSITE STRATIFICATION KEY ----------
df["Stratification_key"] = (df["Stain"].astype(str) + "-" + df["Substrate_source"].astype(str))  # Stratification key: 'Stain' + 'Substrate_source'


# ---------- ONE-HOT ENCODING ON NON-NUMERICAL CATEGORICAL FEATURES ----------
df = df.drop(columns = "Pattern")  # Drop 'Pattern' variable 

cat_cols = df.select_dtypes(include = ["object", "category", "str"]).columns
cat_cols = [c for c in cat_cols if c not in ["Stain", "Stratification_key"]]  # Identify non-numeric categorical variables, excluding the target variable 'Stain'

if len(cat_cols) > 0:
    print("\n" + "=" * 70)
    print("Variables to which one-hot encoding is applied:\n", cat_cols)
    df = pd.get_dummies(df, columns = cat_cols, drop_first = True)         # Application of one-hot encoding via dummies


# ---------- GENERATE FEATURE FUNCTION  ----------
# Define base feature sets
shape_columns = ["Circ.", "AR", "Round", "Solidity", "Angle", "Major", "Minor"] # Lists morphological shape related variables
size_columns = ["Area", "%Area", "Mean", "StdDev", "Min", "Max", "X", "Y"]      # Lists size and intensity related variables

"""
Function creates features subsets(shape, size, combined) for a given condition
It includes the substrate_source as dummy column for the main effects
"""
def generate_feature_set(df, feature_option = "combined"):
    substrate_cols = [c for c in df.columns if c.startswith("Substrate_source")]        # Finds all columns created from the 'substrate_source' variable

    if feature_option == "shape features":
        base_features = [c for c in shape_columns if c in df.columns]                   # Select shape variables if factorial condition uses feature set = Shape
    elif feature_option == "size features":
        base_features = [c for c in size_columns if c in df.columns]                    # Select size variables if factorial condition uses feature set = Size
    elif feature_option == "combined(shape + size) features":
        base_features = [c for c in(shape_columns + size_columns) if c in df.columns]   # Select all variables if factorial condition uses feature set = Combined
    else:
        raise ValueError("Unknown feature_option:", feature_option)                     # Raises an error of the feature set does not exist

    x_final = pd.concat([df[base_features], df[substrate_cols]], axis=1)                # Select base features and substrate indicator columns side-by-side
    
    return x_final


# ---------- IN-FOLD DATA AUGMENTATION TECHNIQUES FUNCTION ----------
"""
Applies data augmentation techniques strictly inside the training fold
So evaluation will remain uncontaminated with no data leakage
"""
def apply_data_augmentation(X_train, y_train, method = "none", random_state = 42):
    if method == "none":
        return X_train, y_train                                     # No data augmentation will be applied
    elif method == "SMOTE":
        sampler = SMOTE(random_state = random_state)                # SMOTE: synthesizes new minority instances by interpolating between the nearest minority neighbours
        return sampler.fit_resample(X_train, y_train)
    elif method == "Borderline SMOTE":
        sampler = BorderlineSMOTE(random_state = random_state)      # Borderline SMOTE: Synthesizes new minority instances near class boundary where misclassification is more likely
        return sampler.fit_resample(X_train, y_train)
    elif method == "Random OverSampling":
        sampler = RandomOverSampler(random_state = random_state)    # ROS: Randomly duplicates existing minority-class rows to balance classes
        return sampler.fit_resample(X_train, y_train)
    else:
        raise ValueError("Unknown resampling method:", method)      # Raises an error of the data augmentation technique does not exist


# ---------- COMPREHENSIVE METRIC EVALUATION FUNCTION ----------
"""
Calculates evaluation metrics from true label (y_true), predicted classes (y_pred) and predicated positive-class probabilities (y_prob)
Metrics: precision, recall, false positives, false negatives, PR-AUC, F0.5-score and accuracy
"""
def evaluate_predictions(y_true, y_pred, y_prob):
    cm = confusion_matrix(y_true, y_pred)
    TrueNeg, FalsePos, FalseNeg, TruePos = cm.ravel() # Retrieves TN, FP, FN and TP from the predictions

    metrics = {"Precision": precision_score(y_true, y_pred, zero_division = 0),             # Share of positive predictions that are truly positive
               "Recall": recall_score(y_true, y_pred, zero_division = 0),                   # Share of correctly identified positives
               "False Positive": FalsePos,                                                  # Number of negative instances predicted as positive
               "False Negative": FalseNeg,                                                  # Number of positive instances predicted as negative 
               "PR-AUC": average_precision_score(y_true, y_prob),                           # PR-AUC from predicted probabilities
               "F0.5-Score": fbeta_score(y_true, y_pred, beta = 0.5, zero_division = 0),    # F-beta (0.5) score weighting precision above recall    
               "Accuracy": accuracy_score(y_true, y_pred)}                                  # Overall proportion of correct predictions

    return metrics


# ---------- DATASET SPLITTING: 85% DEVELOPMENT AND 15% HOLD-OUT TEST ----------
# Splitting full data set in 85% development set and 15% hold-out test set
df_develop, df_test = train_test_split(df, test_size = 0.15, random_state = 42, stratify = df["Stratification_key"])    # Preserve target and substrate ratio's 

test_set_path = r"E:\Tilburg_University\Master_Thesis_2026\Output_Factorial_Design\test_set_(15%)"           # Path for stored test set 
develop_set_path = r"E:\Tilburg_University\Master_Thesis_2026\Output_Factorial_Design\development_set_(85%)" # Path for stored development set

df_test.to_csv(test_set_path, index = False)        # Saving test set in order to use it for final model evaluation (Model_Evaluation_Test_Set.py)
df_develop.to_csv(develop_set_path, index = False)  # Saving development set

print("\n" + "=" * 70)
print("Dataset splitting completed;")
print("Development set (85%):", len(df_develop))
print("Test set (15%):", len(df_test))


# ---------- DEFINE FACTORIAL GRID ----------
feature_options = ["shape features", "size features", "combined(shape + size) features"]    # Factor 1: Feature set (3 options)
data_augmentation_methods = ["none", "SMOTE", "Borderline SMOTE", "Random OverSampling"]    # Factor 2: Data augmentation technique (4 options)
model_options = ["Linear Discriminant Analysis", "Random Forest", "XGBoost"]                # Factor 3: Classification model (3 options)


# ---------- FACTORIAL DESIGN LOOP: 36 CONDITIONS ----------
results_list = []       # output storage for each condition 
all_fold_details = []   # detailed output storage for every single fold (5 folds per condition * 36 conditions)

stratified_fold = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)  # Stratified cross-validation using kfold = 5 on development set

condition_counter = 1
total_conditions = (len(feature_options) * len(data_augmentation_methods) * len(model_options)) # 3 feature options x 4 data augmentation methods x 3 model options

print("\n" + "=" * 70)
print(f"Starting Factorial Experiment of {total_conditions} conditions across 5 folds...\n")

# Loop through all 36 conditions of feature sets, augmentation methods and classifiers
for feature_option, data_augmentation_method, model_option in itertools.product(feature_options, data_augmentation_methods, model_options):
    print(f"[{condition_counter}/{total_conditions}] running condition:")
    print(f"Features = {feature_option} | Data augmentation = {data_augmentation_method} | Model = {model_option}")

    X_develop = generate_feature_set(df_develop, feature_option = feature_option) # Get corresponding feature matrix for current condition
    y_develop = df_develop["Stain"].values                                        # Get target variable (same at all conditions)                      
    stratification_key_develop = df_develop["Stratification_key"].values          # Get 'stratification_key' (same at all conditions)   

    fold_metrics = []   # lists to store fold-level metrics across the 5 folds for this condition

    for fold, (train_index, val_index) in enumerate(stratified_fold.split(X_develop, stratification_key_develop), start = 1):                       # stratified K-fold loop using composite stratification key ('Stain' + 'Substrate_source')
        X_train, X_val = X_develop.iloc[train_index].copy(), X_develop.iloc[val_index].copy()   # Extract training and validation X-values (feature set)
        y_train, y_val = y_develop[train_index], y_develop[val_index]                           # Extract training and validation y-values (target variables)

        scaler = StandardScaler()   
        X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns = X_train.columns, index = X_train.index)  # Fit and transform scaler strictly on X_train to a common scale and prevent leakage
        X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns = X_val.columns, index = X_val.index)              # Transform X_val to a common scale

        X_train_resample, y_train_resample = apply_data_augmentation(X_train_scaled, y_train, method = data_augmentation_method, random_state = 42 + fold)   # Apply in fold resamping only to scaled training data

        if model_option == "Linear Discriminant Analysis":              # LDA pipeline 
            model = LinearDiscriminantAnalysis()                                                                                 
        elif model_option == "Random Forest":                           # RF pipeline 
            model = RandomForestClassifier(n_estimators = 100,          # Number of trees
                                           max_depth = None,            # Expand tree untile leaves are pure
                                           class_weight='balanced',     # Weight class are equal
                                           random_state = 42,           
                                           n_jobs = -1)                 # Parallelize across all availble CPU cores                
        elif model_option == "XGBoost":                                                                     # XGBoost pipeline 
            positive_weight = ( (len(y_train_resample) - sum(y_train_resample)) / sum(y_train_resample)
                               if sum(y_train_resample) > 0
                               else 1)                                                                      # Compute ratio of negative to positive samples in resamples training labels: back to 1 if none positive
            model = XGBClassifier(n_estimators = 100,                                                       # Number of trees (boosting)
                                  max_depth = 6,                                                            # Maximum depth per boosted tree
                                  learning_rate = 0.3,                                                      # Step-size shrinkage applied to each tree's contribution
                                  scale_pos_weight = positive_weight,                                       # Balanced positive vs. negative gradient weights
                                  random_state = 42,
                                  n_jobs = -1)                                                              # Parallelize across all availble CPU cores  
        
        model.fit(X_train_resample, y_train_resample)  # Fitting the model on resampled training fold

        y_pred = model.predict(X_val_scaled)                           # predict on untouched validation fold
        y_probability = model.predict_proba(X_val_scaled)[:, 1]        # probability on untouched validation fold for positive class (parent = 1)

        metrics = evaluate_predictions(y_val, y_pred, y_probability)   # Compute validation fold metrics 
        metrics["Fold"] = fold                                         # Include fold number
        metrics["Feature_Set"] = feature_option                        # Include current feature set
        metrics["data_augmentation"] = data_augmentation_method        # Include current augmentation method
        metrics["Model"] = model_option                                # Include current classifier
        metrics["Condition_ID"] = condition_counter                    # Include current condition

        fold_metrics.append(metrics)        # Add metrics to fold_metrics list
        all_fold_details.append(metrics)    # Add metrics to all_fold_details list

    df_develop_fold = pd.DataFrame(fold_metrics)    # Summarize cross-validation performance across all 5 folds for the current condition

    summary_dictionary = {"Condition_ID": condition_counter,                                # Current condition
                          "Feature_Set": feature_option,                                    # Feature set for current condition
                          "data_Augmentation": data_augmentation_method,                    # Augmentation method for current condition
                          "Model": model_option,                                            # Classifier for current condition
                          "PR-AUC_Mean": df_develop_fold["PR-AUC"].mean(),                  # Average PR-AUC across 5 folds for this condition
                          "PR_AUC_Std": df_develop_fold["PR-AUC"].std(),                    # Average PR-AUC std. across 5 folds for this condition
                          "F0.5-Score_Mean": df_develop_fold["F0.5-Score"].mean(),          # Average F0.5-score across 5 folds for this condition
                          "F0.5-Score_Std": df_develop_fold["F0.5-Score"].std(),            # Average F0.5-score std. across 5 folds for this condition
                          "Precision_Mean": df_develop_fold["Precision"].mean(),            # Average Precision across 5 folds for this condition
                          "Recall_Mean": df_develop_fold["Recall"].mean(),                  # Average Recall across 5 folds for this condition
                          "False Positive_Mean": df_develop_fold["False Positive"].mean(),  # Average False Positives across 5 folds for this condition
                          "False Negative_Mean": df_develop_fold["False Negative"].mean(),  # Average False Negatives across 5 folds for this condition
                          "Accuracy_mean": df_develop_fold["Accuracy"].mean()}                   # Average accuracy across 5 folds for this condition
                          
    results_list.append(summary_dictionary) # Add summary_dictionary to result_list
    condition_counter += 1                  # Go to the next condition


# ---------- COMPLETE FINAL SUMMARY EXCEL RESULT ----------
df_factorial_results = pd.DataFrame(results_list)       # Create dataframe of factorial design result_list
df_all_folds = pd.DataFrame(all_fold_details)           # Create dataframe of all fold from the factorial design from all_fold_details

df_factorial_results = df_factorial_results.round(3)    # Round numerical columns in output file to 3 decimals
df_all_folds = df_all_folds.round(3)                    # Round numerical columns in output file to 3 decimals

excel_path = os.path.join(r"E:\Tilburg_University\Master_Thesis_2026\Output_Factorial_Design\Factorial_design_results.xlsx") # Create Excel workbook path

with pd.ExcelWriter(excel_path, engine = "openpyxl") as writer:
    df_factorial_results.to_excel(writer, sheet_name = "Factorial_Design_36_Conditions", index = False) # Export summary table in a separate excel sheet
    df_all_folds.to_excel(writer, sheet_name = "All_Folds_Details", index = False)                      # Export in-fold details in another separate excel sheet, but same workbook