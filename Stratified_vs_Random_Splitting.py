# ---------------------------------------------------------------------------------------------------------------------------------------------
# Random splitting vs. Stratified splitting
# Last modified: 15 October 2026
# ---------------------------------------------------------------------------------------------------------------------------------------------


# ---------- LIBRARIES ----------
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import RobustScaler
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns


# ---------- LOADING THE PATH ----------
file_dir = r"E:\Tilburg_University\Master_Thesis_2026\Datasets\excel_files\Combined_files_26-08-2026\Combined_dataset_master_thesis.csv"            # Stores CSV filename
full_df = pd.read_csv(file_dir, dtype = {"Pattern": str})   # Reading CSV file into pandas dataframe and forces 'Pattern' to be read as a string


# ---------- CONVERT STRING LABEL OF TARGET VARIABLE ('STAIN')----------
full_df["Stain"] = (full_df["Stain"].str.strip().map({"parent": 1, "satellite": 0}).astype(int))    # Target variable ('Stain') to binary integers (1 = parent, 0 = satellite)


# ---------- DROP 'PATTERN' VARIABLE ----------
full_df = full_df.drop(columns = "Pattern") # Drop 'pattern' variable


# ---------- ONE-HOT ENCODING FOR NON-NUMERICAL CATEGORICAL FEATURE COLUMNS ----------
cat_cols = full_df.select_dtypes(include=["object", "category", "str"]).columns
cat_cols = [c for c in cat_cols if c != "Stain"]                                    # Identify non-numeric categorical variables, excluding the target variable 'Stain'

if len(cat_cols) > 0:
    print("VARIABLES TO WHICH APPLY ONE-HOT ENCODING:\n", cat_cols)
    full_df = pd.get_dummies(full_df, columns = cat_cols, drop_first = True)        # Application of one-hot encoding via dummies


# ---------- CREATE 10% REPRESENTATIVE SUBSET FROM FULL DATASET ----------
_, subset_df = train_test_split(full_df, test_size = 0.10, stratify = full_df["Stain"], random_state = 42)    # Extracting 10% of the full_df using a random_state to maintain minority ratio (1.95%)

X = subset_df.drop(columns = ["Stain"]) # Isolating all predictor feature columns by dropping the target variable 'Stain'
y = subset_df["Stain"]                  # Extract the binary target (1 = parent, 0 = satellite)


# ---------- EXPERIMENTAL PARAMETERS ----------
# 20 runs times 5 splits = 100 evaluations per strategy (Random splitting vs. Stratified splitting)
n_runs = 20   # Number of Monte Carlo iterations to test stability
n_splits = 5  # 5-fold cross-validation
results = []  # List to collect fold metrics

# Summary of data
total_subset_size = len(y)                      # Total amount of instances in subset
amount_Pstains = y.sum()                        # Total amount of parent stains in subset
percentage_Pstains = y.mean()                   # Percentage of parent stains in subset
amount_Sstains = len(y) - y.sum()               # Total amount of satellite stains in subset
percentage_Sstains = 1 - percentage_Pstains     # Percentage of satellite stains in subset
total_features = X.shape[1]                     # Total amount of features in subset after dropping 'Pattern applying one-hot encoding

print("\nDATA INITIALIZATION SUMMARY:")
print("Total samples: ", total_subset_size)
print(f"Parent stains:, {amount_Pstains:,} ({percentage_Pstains:.2%})")
print(f"Satellite stains:, {amount_Sstains:,} ({percentage_Sstains:.2%})")
print("Total features: ", total_features)


# ---------- STRATEGY A: STANDARD RANDOM SPLITTING USING K-FOLD LOOP ----------
print("\nRUNNING STRATEGY A: Standard Random K-Fold...")

for run_Random in range(n_runs):
    random_split = KFold(n_splits=n_splits, shuffle=True, random_state=run_Random)  # loops across 20 monte carlo runs, using kfold = 5 and changing random state

    for fold, (train_idx, val_idx) in enumerate(random_split.split(X, y)):          # Iterate through each fold (5 in total) 
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]                         # Splitting feature matrix into isolated training and validation sets
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]                         # Splitting target vector into isolated training and validation sets

        class_proportion = y_val.mean()                 # Compute proportion of parent stains (1) inside the current y_val 

        # Impute missing values (median imputation fit ONLY on train set)
        imputer = SimpleImputer(strategy = "median")    # compute the median imputer 
        X_train_imp = imputer.fit_transform(X_train)    # fit the median imputer on the current X_train
        X_val_imp = imputer.transform(X_val)            # transform the current X_val (prevents data leakage in validation set)

        # Scale features using RobustScaler
        scaler = RobustScaler()                             # compute robustscaler 
        X_train_scaled = scaler.fit_transform(X_train_imp)  # fit the robustscaler on the current imputed X_train
        X_val_scaled = scaler.transform(X_val_imp)          # transform the current imputed X_val

        # Fit regularized LDA model to handle high feature-to-sample ratio
        model = LinearDiscriminantAnalysis(solver = "lsqr", shrinkage = "auto") # basic linear model
        model.fit(X_train_scaled, y_train)                                      # fitting the model with training set
        predictions_probability = model.predict_proba(X_val_scaled)[:, 1]       # computes predicted class-1 probabilities for the validation samples

        pr_auc_random = average_precision_score(y_val, predictions_probability) # calculate current PR-AUC score for the current fold

        results.append({"Strategy": "Random",
                        "Run": run_Random,
                        "Fold": fold,
                        "Minority probability": class_proportion,
                        "PR-AUC": pr_auc_random,})                      # appending fold data, class proptions and PR-AUC to results list

print("-"*60)
print("Strategy A completed")


# ---------- STRATEGY B: STRATIFIED SPLITTING USING K-FOLD LOOP ----------
print("\nRUNNING STRATEGY B: Stratified splitting K-Fold...")

for run_Stratified in range(n_runs):
    stratified_split = StratifiedKFold(n_splits = n_splits, shuffle = True, random_state = run_Stratified)  # loops across 20 monte carlo runs, using kfold = 5 and stratified splitting

    for fold, (train_idx, val_idx) in enumerate(stratified_split.split(X, y)):  # Iterate through each fold (5 in total) 
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]                     # Splitting feature matrix into isolated training and validation sets
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]                     # Splitting target vector into isolated training and validation sets                   

        class_proportion = y_val.mean()                 # Compute proportion of parent stains (1) inside the current y_val 

        # Impute missing values (median imputation fit ONLY on train set)
        imputer = SimpleImputer(strategy = "median")    # compute the median imputer 
        X_train_imp = imputer.fit_transform(X_train)    # fit the median imputer on the current X_train
        X_val_imp = imputer.transform(X_val)            # transform the current imputed X_val

        # Scale features using RobustScaler
        scaler = RobustScaler()                             # compute robustscaler 
        X_train_scaled = scaler.fit_transform(X_train_imp)  # fit the robustscaler on the current imputed X_train
        X_val_scaled = scaler.transform(X_val_imp)          # transform the current imputed X_val

        # Fit regularized LDA model to handle high feature-to-sample ratio
        model = LinearDiscriminantAnalysis(solver = "lsqr", shrinkage = "auto") # basic linear model
        model.fit(X_train_scaled, y_train)                                      # fitting the model with training set
        predictions_probability = model.predict_proba(X_val_scaled)[:, 1]       # computes predicted class-1 probabilities for the validation samples

        pr_auc_stratified = average_precision_score(y_val, predictions_probability) # calculate current PR-AUC score for the current fold

        results.append({"Strategy": "Stratified",
                        "Run": run_Stratified,
                        "Fold": fold,
                        "Minority probability": class_proportion,
                        "PR-AUC": pr_auc_stratified})               # appending fold data, class proptions and PR-AUC to results list

print("-"*60)
print("Strategy B completed")


# ---------- SUMMARY STATISTICS ----------
print("\n EXPERIMENTAL RESULTS SUMMARY (RANDOM SPLTTING VS. STRATIFIED SPLITTING):")
df_results = pd.DataFrame(results) # Convert results list to DataFrame

summary = df_results.groupby("Strategy").agg(                  
    Mean_Minority_Prop=("Minority probability", "mean"),
    Std_Minority_Prop=("Minority probability", "std"),
    Min_Minority_Prop=("Minority probability", "min"),
    Max_Minority_Prop=("Minority probability", "max"),
    Mean_PR_AUC=("PR-AUC", "mean"),
    Std_PR_AUC=("PR-AUC", "std"))                           # compute descriptive statistics for fold class proportions and PR-AUC scores, splitting by strategy(random splitting vs. stratified splitting)

print(summary)  # Display descriptive statistics 


# ---------- PLOT COMPARATIVE VISUALISATION OF THE STRATEGIES IN BOXPLOTS ----------
plt.style.use("seaborn-v0_8-whitegrid")           # configures matplotlib styling
fig, axes = plt.subplots(1, 2, figsize = (13, 5)) # initializes figure containing two subplots

# Plot 1: Visualisation of variance of the minority class
sns.boxplot(data = df_results, x = "Strategy", y = "Minority probability", ax = axes[0], 
            palette = ["#5024f0", "#1de831"])                                           # create boxplot comparing minority class distributions for random vs. stratified strategies

axes[0].axhline(y = 0.0195, color = "#ef1010", linestyle = "--", label = "True Dataset Minority (1.95%)") # adds reference line at 1.95% representing true dataset population ratio
axes[0].set_title("Fold Target Distribution Stability", fontsize = 12, fontweight = "bold")                 # adds boxplot title
axes[0].set_ylabel("Validation Minority Class Proportion", fontsize = 11)                                   # adds y-axis title
axes[0].legend(loc = "upper right")                                                                         # adds legenda 

# Plot 2: Model Performance Metric Volatility (PR-AUC)
sns.boxplot(data = df_results, x = "Strategy", y = "PR-AUC", ax = axes[1])                              # create boxplot comparing PC-AUC score stability between the strategies 

axes[1].set_title("PR-AUC Score Volatility", fontsize = 12, fontweight = "bold")                        # adds boxplot title
axes[1].set_ylabel("PR-AUC Score", fontsize = 11)                                                       # adds y-axis title  
axes[0].legend(loc = "upper right")                                                                     # adds legenda              

plt.tight_layout()                                                                                      # Adjust figure to reduce overlap elements
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\Stratified_vs_Random_split\boxplots.png", 
            dpi = 300, bbox_inches = "tight")                                                           # Saves figure as high resolution PNG 


# ---------- PLOT COMPARATIVE VISUALISATION IN VIOLIN PLOTS AND JITTERED SCATTERPLOTS ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 5)) # initializes figure containing two subplots

# Plot 1: Visualisation of variance of the minority class
sns.violinplot(data = df_results, x = "Strategy", y = "Minority probability", ax = axes[0],
    inner="quartile", palette=["#5024f0", "#1de831"])                                           # create violin plot comparing minority class distributions for random vs. stratified strategies

axes[0].yaxis.set_major_formatter(PercentFormatter(xmax = 1.0, decimals = 2))                                 # changing the y-axis to show the percentages
axes[0].axhline(y = 0.0195, color = "#ef1010", linestyle = "--", label = "True Dataset Minority (1.95%)")   # adds reference line at 1.95% representing true dataset minority proportion
axes[0].set_title("Validation Class Density Distribution", fontsize = 12, fontweight = "bold")                # adds violin plot title
axes[0].legend(loc = "upper right")                                                                           # adds legenda 

# Plot 2: Jittered Stripplot for PR-AUC Scores
sns.stripplot(data = df_results, x = "Strategy", y = "PR-AUC", ax = axes[1], jitter = 0.2, alpha = 0.6, 
    palette=["#5024f0", "#1de831"])                                                                 # create jitter scatterplot comparing density of the PC-AUC scores between the different strategies

axes[1].set_title("PR-AUC Score Volatility", fontsize = 12, fontweight = "bold")                        # add jitter scatterplot title

plt.tight_layout()                                                                                                  # Adjust figure to reduce overlap elements
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\Stratified_vs_Random_split\violin_jitter_plots.png", 
            dpi = 300, bbox_inches = "tight")                                                                       # Saves figure as high resolution PNG 
plt.show()                                                                                                          # Showing all plots                         