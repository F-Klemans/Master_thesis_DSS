# ---------------------------------------------------------------------------------------------------------------------------------------------
# Plots used For Thesis
# Last modified: 26 November 2026
# ---------------------------------------------------------------------------------------------------------------------------------------------


# ---------- LIBRARIES ----------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm

# Additions libraries for feature importance plots 
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


# ---------- GLOBAL TYPOGRAPHY SETUP FOR LATEXT DOCUMENT ----------
# Setting default maplotlib global settings for the plots
plt.rcParams.update({"font.family": "sans-serif",   # Font family for text, unless specified differently
                     "font.sans-serif": "Arial",    # Set arial as preferred sans-serif
                     "font.size": 18,               # Fontsize for text  
                     "axes.titlesize": 20,          # Fontsize plot titles
                     "axes.labelsize": 18,          # Fontsize axis labels
                     "xtick.labelsize": 20,         # Tick values x-axis
                     "ytick.labelsize": 20,         # Tick values y-aixs
                     "legend.fontsize": 16,         # Fontsize legend text
                     "legend.title_fontsize": 13})  # Fontsize legend title


# ---------- LOADING THE PATH ----------
file_dir = r"E:\Tilburg_University\Master_Thesis_2026\Datasets\excel_files\Combined_files_26-08-2026\Combined_dataset_master_thesis.csv"             # Stores CSV filename
full_df = pd.read_csv(file_dir, dtype={"Pattern": str})      # Reading CSV file into pandas dataframe and forces 'Pattern' to be read as a string


# ---------- PLOT DISTRIBUTION OF FEATURE 'STAIN' (PARENT VS. SATELLITE) OVER DIFFERENT SUBSTRATES ----------
# Stain distrubtion count
print("\nDISTRIBUTION FEATURE 'STAIN'")     

count_STAIN = full_df["Stain"].value_counts(dropna = False)                                     # Count each value for 'Stain'                                 
print("Feature stain count:", count_STAIN)      

count_STAIN_percentage = full_df["Stain"].value_counts(normalize = True, dropna = False) * 100  # Calculate the proportion (percentage) of each stain value
print("Feature stain count(%):", count_STAIN_percentage)                                    

# Prepare data
full_df["Substrate_clean"] = (full_df["Substrate_source"].astype(str).str.replace(r'\d+', "", regex = True).str.strip().str.capitalize())   # Creates Substrate_clean converting values to strings, remove digits, remove whitespace, capitalize strings
full_df["Stain_clean"] = full_df["Stain"].astype(str).str.strip().str.lower()                                                               # Creates Stain_clean converting values to strings, remove whitespace and convert to lowercase

classes = ["satellite", "parent"]                   # Define target ('Stain') classes 
substrates = ["Paper", "Grass", "Snow", "Tile"]     # Define substrate classes

ct = pd.crosstab(full_df["Stain_clean"], full_df["Substrate_clean"]).reindex(
    index = classes, columns = substrates, fill_value = 0)                          # Create stain-by-substrate contingency table

inner_counts = ct.sum(axis = 1).values  # Sum substrate counts within each target class to get the inner-ring total
outer_counts = ct.values.flatten()      # Flatten contingency table into one-dimensional sequence for outer-ring
total_n = inner_counts.sum()            # Calculates the total number of observations in the plot

# Two-Column layout 
fig = plt.figure(figsize = (7.2, 3.3))                                      # Create figure
gs = fig.add_gridspec(1, 2, width_ratios = [1.15, 1.0], wspace = -0.05)     # Ceate one-row, two column grid

ax_pie = fig.add_subplot(gs[0])     # Add donut chart axes in the first grid cell
ax_leg = fig.add_subplot(gs[1])     # Add separate axes panel for legends in second grid cell
ax_leg.axis("off")                  # Hide axes frame, ticks and labels in legend panel

# Color palette for donut rings
inner_colors = ["#53a2f7", "#fd1921"]                           # Inner ring; red = parent, blue = satellite 
outer_colors = ["#2b5c8f", "#4e79a7", "#769ec6", "#9fc1e0", # Outer ring satellite across substrates colors: Paper, Grass, Snow, Tile
                "#a83232", "#d95f5f", "#e15759", "#f28b8b"] # Outer ring parent across substrates colors: Paper, Grass, Snow, Tile

# Plot donut rings
wedges_in, _ = ax_pie.pie(inner_counts, radius = 0.72, colors = inner_colors, startangle = 90, counterclock = False, 
                          wedgeprops = dict(width = 0.22, edgecolor = "white", linewidth = 1.5, alpha = 0.90))          # Draws inner ring: distribution of target feature (parent vs. satellite)

wedges_out, _ = ax_pie.pie(outer_counts, radius = 0.88, colors = outer_colors, startangle = 90, counterclock = False,
                           wedgeprops = dict(width = 0.14, edgecolor = "white", linewidth = 1.2, alpha = 0.85))         # Draws outer ring: distribution of target feature over different substrates (grass, tile, paper, snow)

ax_pie.text(0, 0, f"Total Stains\nN = {total_n:,}", 
            ha = "center", va = "center", fontweight = "bold", 
            color = "#222222")                                       # Placing total sample count in the center of the donut

ax_pie.set_title("Distribution of Target Classes Across Substrates",
                 fontweight = "bold", pad = 8)                         # Add title to the donut plot

# Legends centered in right panel
sat_total = inner_counts[0]     # Total count of satellite stains
par_total = inner_counts[1]     # Total count of parent stains   

# Top legend: target classes
leg1 = ax_leg.legend(list(wedges_in), 
                     [f"Satellite: {sat_total:,} ({sat_total / total_n * 100:.1f}%)",                           # Total of satellite stains
                      f"Parent: {par_total:,} ({par_total / total_n * 100:.1f}%)"],                             # Total of parent stains
                      title = "Target Classes", loc = "center left", bbox_to_anchor = (0.0, 0.62),              # Set title, position and anchor points
                      frameon = True, facecolor = "#fafafa", edgecolor = "#dddddd", labelspacing = 0.15)    # Enable legend frame and background
ax_leg.add_artist(leg1)                                                                                         # Add legend to second grid as an artist

# Bottom legend: substrates distributions
sub_handles = list(wedges_out[:4]) + list(wedges_out[4:])
sub_text_labels = [f"Satellite {sub} ({ct.loc["satellite", sub] / sat_total * 100:.1f}%)" for sub in substrates] + [    # Amount of satellite stains for given substrate
    f"Parent {sub} ({ct.loc["parent", sub] / par_total * 100:.1f}%)" for sub in substrates]                             # Amount of parent stains for given substrate

leg2 = ax_leg.legend(sub_handles, sub_text_labels, title = "Substrates Breakdown", loc = "center left", 
                     bbox_to_anchor = (0.0, 0.28), frameon = True, facecolor = "#fafafa", 
                     edgecolor = "#dddddd", labelspacing = 0.12)                                                      # Creates legend 

plt.tight_layout()                                                                                  # Adjust figure to reduce overlap elements
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\Thesis_plots\Class_distribution.png", 
            dpi = 300, bbox_inches = "tight", pad_inches = 0.02)                                    # Saves figure as high resolution PNG 
plt.close()                                                                                         # Close figure to prevent affecting later plots


# ---------- PLOT CLASS OVERLAP OF FEATURE 'STAIN' ----------
# Log transform 'Area' and 'AR' features
full_df["log_Area"] = np.log1p(full_df["Area"]) # Creates log_Area using log(Area + 1)
full_df["log_AR"] = np.log1p(full_df["AR"])     # Creates log_AR using log(AR + 1)

full_df_sorted = full_df.sort_values(by = "Stain", ascending = False)   # Sorts rows by target variable in descending order before plotting

plt.figure(figsize = (8, 6))                                                                    # Create new figure
sns.scatterplot(data = full_df_sorted, x = "log_Area", y = "log_AR",                            
                hue = "Stain", palette = {"satellite": "#53a2f7", "parent": "#fd1921"}, 
                alpha = 0.65, s = 20)                                                           # Draws each observation using log_Area on x-axis and log_AR on y-axis

plt.title("Class Overlap Diagnostic: Log(Area) vs. Log(Aspect Ratio)", fontweight = "bold")     # Add plot title
plt.xlabel("Log(Area + 1)")                                                                     # Add x-axis title
plt.ylabel("Log(Aspect Ratio + 1)")                                                             # Add y-axis title
plt.grid(True, linestyle = "--", alpha = 0.4)                                                   # Add transparent grid in background
plt.legend(title = "Stain", loc = "upper right", frameon = True)                                # Add legend for identifying 'Stain' categories

plt.tight_layout()                                                                              # Adjust figure to reduce overlap elements
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\Thesis_plots\Class_overlap.png", 
            dpi = 300, bbox_inches = "tight", pad_inches = 0.02)                                # Saves figure as high resolution PNG 
plt.close()                                                                                     # Close figure to prevent affecting later plots


# ---------- PLOT HISTOGRAMS OF FEATURE 'AREA' (RAW VS. LOG-TRANSFORMED) ----------
fig, axes = plt.subplots(1, 2, figsize = (8.5, 3.5))         # Create new figure

# Left plot: raw 'Area' distribution
sns.histplot(full_df["Area"].dropna(), kde = False, stat = "density", 
             bins = 30, color = "#4e79a7", alpha = 0.8, edgecolor = "white", ax = axes[0])              # Draws histogram using density for raw 'Area'
mu_r, std_r = norm.fit(full_df["Area"].dropna())                                                          # Fits normal distribution and estimates mean and std.
xmin, xmax = axes[0].get_xlim()                                                                           # Reads x-axis limits
x_r = np.linspace(xmin, xmax, 100)                                                                        # Create evenly spaced x-axis values   
axes[0].plot(x_r, norm.pdf(x_r, mu_r, std_r), color = "#a83232", linewidth = 1.5, label = "Normal fit") # Plots normal distribution curve on histogram

axes[0].set_title("Raw Distribution: Area", fontweight = "bold")    # Add histogram title
axes[0].set_xlabel("Area")                                          # Add x-axis title                
axes[0].set_ylabel("Density")                                       # Add y-axis title
axes[0].grid(True, linestyle = "--", alpha = 0.4)                   # Add transparent grid in background

# Right plot: log-transformed 'Area' distribution
sns.histplot(full_df["log_Area"].dropna(), kde = False, stat = "density", 
             bins = 30, color = "#53a2f7", alpha = 0.8, edgecolor = "white", ax = axes[1])              # Draws histogram using density for log-transformed 'Area'
mu_l, std_l = norm.fit(full_df["log_Area"].dropna())                                                      # Fits normal distribution and estimates mean and std.
xmin, xmax = axes[1].get_xlim()                                                                           # Reads x-axis limits
x_l = np.linspace(xmin, xmax, 100)                                                                        # Create evenly spaced x-axis values   
axes[1].plot(x_l, norm.pdf(x_l, mu_l, std_l), color = "#a83232", linewidth = 1.5, label = "Normal fit") # Plots normal distribution curve on histogram

axes[1].set_title("Log-Transformed Distribution: ln(Area + 1)", fontweight = "bold")    # Add histogram title
axes[1].set_xlabel("ln(Area + 1)")                                                      # Add x-axis title
axes[1].set_ylabel("Density")                                                           # Add y-axis title    
axes[1].grid(True, linestyle = "--", alpha = 0.4)                                       # Add transparent grid in background

plt.tight_layout()                                                                              # Adjust figure to reduce overlap elements
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\Thesis_plots\Histograms_Area.png", 
            dpi = 300, bbox_inches = "tight", pad_inches = 0.02)                                # Saves figure as high resolution PNG 
plt.close()                                                                                     # Close figure to prevent affecting later plots


# ---------- PLOT CONFUSION MATRIX OF LDA, RF AND XGBOOST FOR ERROR ANALYSIS ----------
# Test set confusion matrix counts: [[TN, FP], [FN, TP]] based on Detail_Error_Analysis.py
cms = {"LDA": np.array([[4449, 3], [7, 82]]),           # Stores LDA confusion matrix
       "RF": np.array([[4447, 5], [6, 83]]),            # Stores RF confusion matrix
       "XGBoost": np.array([[4449, 3], [7, 82]])}       # Stores XGBoost confusion matrix

class_names = ["Satellite (0)", "Parent (1)"]           # Defines class labels: satellite = 0, parent = 1

# Create side-by-side subplots
fig, axes = plt.subplots(1, 3, figsize = (15, 6))       # Create new figure

# Loop through each model and its confusion matrix
for idx, (model_name, cm) in enumerate(cms.items()):
    ax = axes[idx]                                                      # Select axes corresponding to current model
    cm_pct = cm.astype(float) / cm.sum(axis = 1)[:, np.newaxis] * 100   # Convert count to floating point (in percentage)
    annot = np.empty_like(cm, dtype = object)                           # Create object array with same shape as confusion matrix for text labels
    
    for i in range(2):      # Loop over two true classes (rows)
        for j in range(2):  # Loop over two predicted classes (columns)
            annot[i, j] = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"        # Formats each cell as a count followed by it's percentage
            
    sns.heatmap(cm_pct, annot = annot, fmt = "", cmap = "Blues", cbar = False, vmin = 0, vmax = 100,
                xticklabels = class_names, yticklabels = class_names, ax = ax,
                annot_kws = {"size": 22, "weight": "bold"}, linewidths = 1.2, linecolor = "white")      # Draw heatmap of the confusion matrices for each current model
    
    ax.set_title(model_name, fontweight = "bold", pad = 12)                 # Set heatmap title for current model
    ax.set_xlabel("Predicted Label", fontweight = "bold", labelpad = 8)     # Set x-axis for the predictive class 
    
    if idx == 0:                                                            # Checks if current subplot is the first subplot
        ax.set_ylabel("True Label", fontweight = "bold", labelpad = 8)      # Yes? --> Adds true class labels on y-axis
    else:
        ax.set_ylabel("")                                                   # For remaining plots, no y-axis titles

plt.tight_layout()                                                                                  # Adjust figure to reduce overlap elements
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\Thesis_plots\Confusion_Matrics.png", 
            dpi = 300, bbox_inches = "tight", pad_inches = 0.02)                                    # Saves figure as high resolution PNG 
plt.close()                                                                                         # Close figure to prevent affecting later plots


# ---------- PLOT FEATURE IMPORTANCES FOR LDA, RF AND XGBOOST----------
fig, axes = plt.subplots(1, 2, figsize=(18, 7))     # Create new image

# Loading the path: uUsing only development set for this plot
Develop_dir = r"E:\Tilburg_University\Master_Thesis_2026\Output_Factorial_Design\development_set_(85%)"  # Stores development set CSV filename
df = pd.read_csv(Develop_dir)           # Loads development set CSV into pandas dataframe

# Advanced feature engineering based on Hyperparameter_Tuning_Model.py
skewed_cols = ["Area", "Perim.", "Major", "Minor", "AR"]    # Heavily right skewed columns
for col in skewed_cols:                                     # Loop over selected skewed columns
    df[f"{col}_log"] = np.log1p(df[col])                    # Apply log transformation on right-skewed columns to normalize distribution 

df["Elongation"] = df["Major"] / (df["Minor"] + 1e-5)                       # Create elongation feature using 'Major' and 'Minor'
df["Compactness"] = (4 * np.pi * df["Area"]) / ((df["Perim."] ** 2) + 1e-5) # Crearte compactness feature using circularity formula with small stablizing constant
df["Solidity_inverted"] = 1.0 - df["Solidity"]                              # Create solidity_inverted to isolate irregular boundaries
df["Intensity_range"] = df["Max"] - df["Min"]                               # Create intensity_range as difference between 'Min' and 'Max' intensities
df["Intensity_ratio"] = df["Max"] / (df["Min"] + 1e-5)                      # Create intensity_ratio as 'Max' divided by 'Min' with a small stabalizing constance

# Preparation of dataframe
X = df.drop(columns = ["Stain", "Huang_s", "pixels/mm", "Stratification_key", "Area", "Perim.", "Major", "Minor", "AR"])  # Drop columns that should not be included in the models
y = df["Stain"]                                                                                                           # Set y to target feature  

# Training Models based on Model_Evaluation_Test_Set.py
lda = make_pipeline(StandardScaler(), 
                    LinearDiscriminantAnalysis())               # Build LDA pipeline
lda.fit(X, y)                                                   # Fit LDA pipeline on development predictors and target labels
lda_best_model = lda.named_steps["lineardiscriminantanalysis"]  # Extract fitted LDA estimator     

rf_best_model = RandomForestClassifier(n_estimators = 200, 
                                       max_depth = 15,
                                       min_samples_split = 2,
                                       min_samples_leaf = 1,
                                       criterion = "gini",
                                       max_features = "log2",
                                       random_state = 42,
                                       class_weight = "balanced")   # Inititialize RF classifier and set main hyperparameters
rf_best_model.fit(X, y)                                             # Fit RF on development predictors and target labels

xgb_best_model = XGBClassifier(n_estimators = 100,
                               learning_rate = 0.01,
                               max_depth = 6,
                               min_child_weight = 1,
                               gamma = 0.2,
                               random_state = 42,
                               eval_metric = "logloss") # Inititialize XGBoost classifier and set main hyperparameters
xgb_best_model.fit(X, y)                                # Fit XGBoost on development predictors and target labels

# Extract important features from RF and XGBoost
feature_names = X.columns                               # Store predictor column names in original order
rf_important_F = rf_best_model.feature_importances_     # Retrieve RF feature-importance scores
xgb_important_F = xgb_best_model.feature_importances_   # Retrieve XGBoost feature-importance scores

# build summary dataframe
df_importance_F = pd.DataFrame({"Feature": feature_names,
                                "Random Forest": rf_important_F,
                                "XGBoost": xgb_important_F})        # Create dataframe with feature names and the feature importance scores of both models

top_n = 15                                                                          # Set number of top-ranked features to display 
df_top = df_importance_F.sort_values(by = "XGBoost", ascending = False).head(top_n) # Sort features by XGBoost importance, highest first

# Plot A: Random Forest vs. XGBoost Feature Importance Comparison
df_melted = df_top.melt(id_vars = "Feature",
                        var_name = "Model",
                        value_name = "Importance")  # Reshape importance table from wide to long format for seaborn

sns.barplot(data = df_melted, x = "Importance", y = "Feature",
            hue = "Model", palette = ["#087B08", "#e77606"], ax = axes[0])  # Draws horizontal grouped bar chaty comparing models importance scores for RF and XGBoost

axes[0].set_title(f"Feature Importances: RF vs. XGBoost", fontweight = "bold", pad = 15, fontsize = 25) # Add title for RF vs. XGBoost panel
axes[0].set_xlabel("Relative Importance Score", fontweight = "bold", fontsize = 22)                     # Add X-axis 
axes[0].set_ylabel("")                                                                                  # Remove y-axis (bars identify the model)
axes[0].legend(loc = "lower right", frameon = True, facecolor = "white", title = "", fontsize = 18)     # Add legend
axes[0].grid(True, linestyle = "--", alpha = 0.4)                                                       # Add transparent grid background

# Plot B: Feature Importance for LDA
lda_coefs = lda_best_model.coef_[0]                                 # Extract the row LDA coefficients
df_lda_imp = pd.DataFrame({"Feature": feature_names, 
                           "Coefficient": lda_coefs, 
                           "Abs_Coefficient": np.abs(lda_coefs)})   # Create dataframe based on LDA coefficients

df_lda_top = df_lda_imp.sort_values(by = "Abs_Coefficient", ascending = False).head(top_n)  # Sort importance by absolute coefficient magnitude for LDA

colors = ["#53a2f7" if c < 0 else "#fd1921" for c in df_lda_top["Coefficient"][::-1]]   # Assign color pallet: blue = negative coefficient, red = positive coefficient

plt.barh(df_lda_top["Feature"][::-1], df_lda_top["Coefficient"][::-1], 
         color = colors, edgecolor = "black", alpha = 0.85)                                     # Plot horizontal bars for the LDA coefficients in reverse order
axes[1].axvline(0, color = "black", linestyle = "--", linewidth = 0.8)                          # Draw a vertical line at coefficient 0
axes[1].set_title(f"Feature Importances LDA", fontweight = "bold", pad = 15, fontsize = 25)     # Add barplot title
axes[1].set_xlabel("Coefficient Value [Class 0, Class 1]", fontweight = "bold", fontsize = 22)  # Add Add x-axis title 
axes[1].grid(True, linestyle = "--", alpha = 0.4)                                               # Add transparent grid background

plt.tight_layout()                                                                                  # Adjust figure to reduce overlap elements
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\Thesis_plots\Feature_Comparison.png", 
            dpi = 300, bbox_inches = "tight", pad_inches = 0.02)                                    # Saves figure as high resolution PNG 
plt.close()                                                                                         # Close figure to prevent affecting later plots


# ---------- PLOT VIOLIN PLOTS FOR MOST INFLUENTIAL FEATURES (AREA_LOG, PERIM._LOG, MAJOR_LOG AND MINOR_LOG)----------
# Create log transformations for skewed data in from full_df
full_df["Area_log"] = np.log1p(full_df["Area"])     # Creates Area_log using log(Area + 1)
full_df["Perim._log"] = np.log1p(full_df["Perim."]) # Creates Perim._log using log(Perim. + 1)
full_df["Minor_log"] = np.log1p(full_df["Minor"])   # Creates Minor_log using log(Minor + 1)
full_df["Major_log"] = np.log1p(full_df["Major"])   # Creates Major_log using log(Major + 1)

# Create violin plots for log transformed features
fig, axes = plt.subplots(2, 2, figsize = (12, 10))  # Create new figure
axes = axes.flatten()                               # Flattens two-dimensional axes into one-dimensional sequence for iterations

palette_colors = {"satellite": "#53a2f7", "parent": "#fd1921"}  # Color palette: blue = satellite, red = parent

features = [("Area_log", "Area_log Separation"),
            ("Perim._log", "Perim._log Separation"),
            ("Minor_log", "Minor_log Separation"),
            ("Major_log", "Major_log Separation")]      # Create list pairing each log-transformed feature with its plot title

for ax, (col, title) in zip(axes, features):    # Loops over each subplot and its corresponding title
    sns.violinplot(data = full_df, x = "Stain", y = col, hue = "Stain", ax = ax, palette = palette_colors, legend = False)  # Draw violin plot for current log-transformed feature
    ax.set_title(title, fontweight = "bold")                                                                                # Add title for current log-transformed feature    
    ax.grid(True, linestyle = "--", alpha = 0.4)                                                                            # Add transparent grid background    

plt.tight_layout()                                                                              # Adjust figure to reduce overlap elements
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\Thesis_plots\Violin_Plots.png", 
            dpi = 300, bbox_inches = "tight", pad_inches = 0.02)                                # Saves figure as high resolution PNG 