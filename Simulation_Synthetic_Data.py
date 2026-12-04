# ---------------------------------------------------------------------------------------------------------------------------------------------
# Model evaluation on synthetic test data
# Last modified: 20 November 2026
# ---------------------------------------------------------------------------------------------------------------------------------------------


# ---------- LIBRARIES ----------
import numpy as np
import pandas as pd

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, fbeta_score, accuracy_score, confusion_matrix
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

df_develop_eng = featuring_engineering(df_dev)  # Apply feature_engineering function on the development set 
df_test_eng = featuring_engineering(df_test)    # Apply feature_engineering function on the test set


# ---------- PREPARE DATAFRAMES ----------
drops_columns = ["Stain", "Huang_s", "pixels/mm", "Stratification_key", "Area", "Perim.", "Major", "Minor", "AR"]   # Columns to be dropped from the dataframes

X_train = df_develop_eng.drop(columns = drops_columns) # Dropping columns from training set based on drops_columns
y_train = df_develop_eng["Stain"]                      # Set y in training set to target feature

X_test = df_test_eng.drop(columns = drops_columns) # Dropping columns from test set based on drops_columns
y_test = df_test_eng["Stain"]                      # Set y in test set to target feature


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


# ---------- GENERATION OF SYNTHETIC DATA THROUGH TEST SET ----------
# Separate test data by class (parent = 1, satellite = 0)
print("\n" + "=" * 70)
print("Generate Synthetic Data from Test Set Distribution...")
print("=" * 70)

X_test_df = X_test.select_dtypes(include = [np.number]).copy() # Keep only numerical columns from X_test and copies to avoid mutating X_test
y_test_series = pd.Series(y_test)                              # Ensure y_test as pandas Series for boolean indexing

X_parent_test = X_test_df[y_test_series == 1].values    # Filters numeric test instances where true label is 1 (parent) and converts to numpy array
X_satellite_test = X_test_df[y_test_series == 0].values # Filters numeric test instances where true label is 0 (satellite) and converts to numpy array

print(f"Parent class samples available for modeling: {X_parent_test.shape[0]}")         # Amount of parent samples used to fit class distribution
print(f"Satellite class samples available for modeling: {X_satellite_test.shape[0]}")   # Amount of satellite samples used to fit class distribution

# Compute mean and covariance for multivariate normal distribution
jitter = 1e-5   # Small regulaization value to keep covariance matrices

mean_parent = np.mean(X_parent_test, axis = 0)                                                  # Compute feature-wise mean vector across parent test samples
cov_parent = np.cov(X_parent_test, rowvar = False) + np.eye(X_parent_test.shape[1]) * jitter    # Compute parent feature covarience matrix + jitter

mean_satellite = np.mean(X_satellite_test, axis = 0)                                                    # Compute feature-wise mean vector across satellite test samples
cov_satellite = np.cov(X_satellite_test, rowvar = False) + np.eye(X_satellite_test.shape[1]) * jitter   # Compute satellite feature covarience matrix + jitter

# Simulate new synthetic data points
n_synthetic_per_class = 1000    # Set amount of synthetic samples to be created per class (1,000 parent stains and 1,000 satellite stains)

np.random.seed(42)                                                                                          # Set random seed
synthetic_parent = np.random.multivariate_normal(mean_parent, cov_parent, n_synthetic_per_class)            # Get 1,000 synthetic parent vectors from multivariate normal
synthetic_satellite = np.random.multivariate_normal(mean_satellite, cov_satellite, n_synthetic_per_class)   # Get 1,000 synthetic satellite vectors from multivariate normal

X_simulated = np.vstack([synthetic_parent, synthetic_satellite])                    # Vertically stacking synthetic instance arrays into one feature matrix (synthetic parent + synthetic satellite)
y_simulated = np.array([1] * n_synthetic_per_class + [0] * n_synthetic_per_class)   # Create matching gorund truth label array

# Convert back to DataFrame to preserve feature names (using X_test_df)
X_simulated_df = pd.DataFrame(X_simulated, columns = X_test_df.columns)             # Transform array in a dataframe including numeric test feature names
X_simulated_df = X_simulated_df.reindex(columns = X_test.columns, fill_value = 0)   # Allign columns to X_test, Any non-numeric column will receive a 0 value

print(f"\nSuccessfully generated {n_synthetic_per_class * 2} synthetic test samples ({n_synthetic_per_class} parents, {n_synthetic_per_class} satellites).")


# ---------- MODEL EVALUATION ON SYNTHETIC DATA----------
models_to_test = {"Linear Discriminant Analysis": lda_model,    # Maps model name to fitted LDA pipeline
                  "Random Forest": rf_model,                    # Maps model name to fitted RF pipeline
                  "XGBoost": xgb_model}                         # Maps model name to fitted XGBoost pipeline

simulation_results = [] # Creates list to collect metric dictionaries for each classifiers on synthetic data

for name, model in models_to_test.items():                  # Loop over each model and trained pipeline
    print(f"\nEvaluating {name} on simulated data...")
    
    y_pred = model.predict(X_simulated_df)                  # Predict binary class labels (parent = 1, satellite = 0) on synthetic dataset
    y_prob = model.predict_proba(X_simulated_df)[:, 1]      # Predict probability of target class (parent = 1) on synthetic dataset
    
    pr_auc = average_precision_score(y_simulated, y_prob)   # PR-AUC using synthetic labels and predicted probabilities
    F05score = fbeta_score(y_simulated, y_pred, beta = 0.5, zero_division = 0)  # F0.5 score on synthetic predictions
    accuracy = accuracy_score(y_simulated, y_pred)          # Overall accuracy of synthetic predictions
    cm = confusion_matrix(y_simulated, y_pred)              # Confusion matrix (TN, FP, FN, TP) 
    tn, fp, fn, tp = cm.ravel()                             # Precision using confusion matrix
    precision = tp / (tp + fp)                              # Recall using confusion martrix
    recall = tp / (tp + fn)
        
    simulation_results.append({"Model": name,               # Current model
                               "Simulated_PR-AUC": pr_auc,  # Synthetic PR-AUC score
                               "F0.5-score": F05score,      # Synthetic F0.5 score
                               "Accuracy": accuracy,        # Synthetic accuracy
                               "True_Negatives": tn,        # Synthetic TN
                               "False_Positives": fp,       # Synthetic FN
                               "False_Negatives": fn,       # Synthetic FP
                               "True_Positives": tp,        # Synthetic TP
                               "precision": precision,      # Synthetic precision
                               "recall": recall})           # Synthetic recall

df_sim_results = pd.DataFrame(simulation_results)   # Convert list of results into a pandas dataframe

# Export Simulation Results
sim_output_path = r"E:\Tilburg_University\Master_Thesis_2026\Output_simulation\Simulation_Synthetic_Data.xlsx" # Set output Excel filename for simulated results

df_sim_results.to_excel(sim_output_path, index = False) # Export results dataframe to Excel workbook