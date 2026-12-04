# ---------------------------------------------------------------------------------------------------------------------------------------------
# Exploratory Data Analysis
# Last modified: 07 September 2026
# ---------------------------------------------------------------------------------------------------------------------------------------------


# ---------- LIBRARIES ----------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as ticker
import sys 
from datetime import datetime


# ---------- OVERALL VISUALISATION STYLE ----------
sns.set_theme(style = "white")  # Setting background 


# ---------- LOADING THE PATH ----------
file_dir = r"E:\Tilburg_University\Master_Thesis_2026\Datasets\excel_files\Combined_files_26-08-2026\Combined_dataset_master_thesis.csv"          # Stores CSV filename
df = pd.read_csv(file_dir, dtype = {"Pattern": str})      # Reading CSV file into pandas dataframe and forces 'Pattern' to be read as a string


# ---------- SETTING UP TEXT FILE FOR ALL PRINTED DATA ----------
summary_file_dir = r"E:\Tilburg_University\Master_Thesis_2026\Output_EDA\EDA_summary_report.txt"                # Stores text filename   

class DualLogger(object):                                   # Creating a custom class
    def __init__(self, filepath):                           # Class constructer that automatically runs when creating an instance
        self.terminal = sys.stdout                          # Stores the original systems terminal, so the message also appear in the terminal itself
        self.log = open(filepath, "w", encoding = "utf-8")  # Opens the textfile in writing mode

    def write(self, message):                               # Overrides standard write method 
        self.terminal.write(message)                        # Passes printed messages to te original terminal
        self.log.write(message)                             # Passes the same printed messages to the text file

    def flush(self):                                        # Handeling buffer management
        self.terminal.flush()                               # Flushes the terminal buffer to display live outputs instantely
        self.log.flush()                                    # Flushes the file buffer to write all text to disk

    def close(self):                                        # Defines closing method
        self.log.close()                                    # Safely closing the file streaming when the logging is completed

logger = DualLogger(summary_file_dir)  # Utilizing DualLogger class for the specific textfile
sys.stdout = logger                    # Replacing python´s default setting for standard output to the dualLogger

current_date = datetime.now().strftime("%d-%m-%Y")  # Adding the current date of printing to the title of the textfile

print("=" * 80)
print(f"EXPLORATORY DATA ANALYSIS (EDA) REPORT {current_date}") # Title of the EDA textfile, including the current date
print("=" * 80)


# ---------- DATASET STRUCTURE AND TYPES ----------
print("DATASET STRUCTURE AND TYPES")    

df_rows = df.shape[0]                   # Amount of rows in dataframe
print("Amount of rows:", df_rows)       # Print amount of rows 
df_columns = df.shape[1]                # Amount of columns in dataframe
print("Amount of columns:", df_columns) # Print amount of columns


# ---------- IDENTIFYING NUMERICAL AND CATEGORICAL COLUMNS ----------
print("\nIDENTIFICATION OF NUMERICAL AND CATEGORICAL COLUMNS")

print("Data type of each feature:")     
print(df.dtypes)                     # Printing data type of each feature

numerical_columns = df.select_dtypes(include = [np.number]).columns    # Selecting all of the numerical columns from dataset
print("Continuous features:", numerical_columns.values)

categorical_columns = df.select_dtypes(include = ["string",  "object", "category"]).columns    # Selecting all of the categorical columns from dataset
print("Categorical features:", categorical_columns.values)


# ---------- DATA QUALITY AND MISSING VALUES ----------
print("\nDATA QUALITY AND MISSING VALUES")    

missing_values = df.isnull().sum()                    # Amount of missing values in dataframe
missing_values = missing_values[missing_values > 0]   # Only show the feature with the missing values

if missing_values.empty:
    print("There are no missing values in the dataset")            # In case of no missing values at all
else: 
    missing_values_percentage = (missing_values / len(df)) * 100   # Missing values in percentages
    print("Only missing values for:", "\n", missing_values)        # Print the amount of missing values per feature
    print("Missing values (%):", "\n", missing_values_percentage)  # Print amount of missing values in % per feature


# ---------- PLOTTING MISSING VALUES IN BARPLOT ----------
plot_data = missing_values_percentage   # Storing missing values % into easier variable

plt.figure(figsize = (8,5))                                                       # Create figure 8x5 inches                                                         
bars_MV = plt.barh(plot_data.index, plot_data.values,                             # Index = Y-axis categories; Values = determine the length of each bar
                   color = ["#3493f9", "#64acf9"], height = 0.75, alpha = 0.6)# Create horizontal bars
plt.grid(True, linestyle = "--", linewidth = 0.4, 
         alpha = 0.6, axis = 'x')                                                 # Adding gridlines to the barchart

plt.title("Percentage of Missing Values per Feature", 
          fontsize = 16, fontweight = "bold")           # Adding title to the figure
plt.ylabel("Features", fontsize = 14)                   # Naming the Y-axis
plt.xlabel("Missing Values(%)", fontsize = 14)          # Naming the X-axis
plt.yticks(fontsize = 12)                               # Fontsize for the labels on the Y-axis
plt.xticks(fontsize = 12)                               # Fontsize for the labels on the X-axis
plt.xlim(0, max(plot_data.values) * 1.15)               # Creating the limit on the X-axis (+0.15% of the maximum value)

for bar_MV in bars_MV:
    xval = bar_MV.get_width()                        # Get the length of the bar
    plt.text(xval + 0.015,                           # Position text at horizontal center of the bar
             bar_MV.get_y() + bar_MV.get_height()/2, # Centering the text in the middel of the bar (vertically) 
             f'{xval:.2f}%',                         # Formatting the text with 2 decimals behind the comma
             va ='center', ha ='center',             # Vertical and horizontal alignment
             fontweight ='bold', fontsize = 12)      # Font weight and size

for spine in plt.gca().spines.values():
    spine.set_visible(False)                # Hiding each border from the plot

plt.tight_layout()                                                                                      # Automatically adjust spacing around the chart
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\EDA_figures\Missing_values_barplot.png", 
            dpi = 300, bbox_inches ="tight")                                                            # Saving the image without excessive whitespace
plt.show()                                                                                              # Displaying the figure


# ---------- CHECKING FOR DUBPLICATED ROWS ----------
duplicate_rows = df.duplicated().sum()    # Checking for duplicated rows
                                          # Unlikely, but checked to be certain

if duplicate_rows == 0:
    print("\nThere are no dublicated rows in the dataset")  # In case of no dublicated rows
else:
    print("\nDuplicate rows:", duplicate_rows)              # Print amount of duplicated rows


# ---------- DISTRIBUTION OF TARGET FEATURE 'STAIN' (PARENT VS. SATELLITE) ----------
print("\nDISTRIBUTION FEATURE 'STAIN'")     

count_STAIN = df["Stain"].value_counts(dropna = False)                                      # Counting the amount each unique variable is present for Stain
print("Feature stain count:", count_STAIN)                                                  # Print count 
count_STAIN_percentage = df["Stain"].value_counts(normalize = True, dropna = False) * 100   # Obtaining the percentage of each unique variable for Stain
print("Feature stain count(%):", count_STAIN_percentage)                                    # Print percentage


# ---------- PLOTTING TARGET FEATURE IN BARPLOT ----------
plt.figure(figsize = (6,4))                                                     # Create figure 6x4 inches
bars_S = plt.bar(count_STAIN.index.astype(str), count_STAIN.values,             # Index = Y-axis categories; Values = determine the length of each bar
                 color = ["#489efa", "#66adf9"], width = 0.75, alpha = 0.6) # Create vertical bars
plt.grid(True, linestyle = "--", linewidth = 0.4, 
         alpha = 0.6, axis = 'y')                                               # Adding gridlines to the barchart

plt.title("Distribution of Stain Types", 
          fontsize = 16, fontweight = "bold")   # Adding title to the figure 
plt.ylabel("Count", fontsize = 14)              # Naming the Y-axis
plt.xlabel("Stain Category", fontsize = 14)     # Naming the X-axis
plt.yticks(fontsize = 12)                       # Fontsize for the labels on the Y-axis
plt.xticks(fontsize = 12)                       # Fontsize for the labels on the X-axis
plt.ylim(0, max(count_STAIN.values) * 1.15)     # Creating the limit on the Y-axis (+0.15% of the maximum value)

for bar_S in bars_S:
    yval_S = bar_S.get_height()                     # Get the height of the bar
    plt.text(bar_S.get_x() + bar_S.get_width()/2,   # Position text at horizontal center of the bar
             yval_S + 200,                          # Positioning the text above each bar
             round(yval_S),                         # The value as round number
             ha='center',                           # Horizontal alignment
             fontweight = 'bold', fontsize = 12)    # Font weight and size

for spine in plt.gca().spines.values():
    spine.set_visible(False)            # Hiding each border from the plot

plt.tight_layout()                                                                                      # Automatically adjust spacing around the chart
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\EDA_figures\Feature_Stain_barplot.png", 
            dpi = 300, bbox_inches = "tight")                                                           # Saving the image without excessive whitespace
plt.show()                                                                                              # Displaying the figure


# ---------- SUBSTRATE DISTRIBUTIONS ----------
print("\nDISTRIBUTION OF THE SUBSTRATES")  

count_SUBSTRATE = df["Substrate_source"].value_counts(dropna = False)                                       # Counting the amount each unique variable is present for Substrate_source
print("Feature substrate_source count:", count_SUBSTRATE)                                                   # Print count
count_SUBSTRATE_precentage = df["Substrate_source"].value_counts(normalize = True, dropna = False) * 100    # Obtaining the percentage of each unique variable for Substrate_source
print("Feature substrate_source count(%):", count_SUBSTRATE_precentage)                                     # Print percentage


# ---------- PLOTTING SUBSTRATE DISTRIBUTIONS ('SUBSTRATE_SOURCE') IN BARPLOT ----------
plt.figure(figsize = (8,6))                                                 # Create figure 8x6 inches         
bars_SS = plt.bar(count_SUBSTRATE.index.astype(str), count_SUBSTRATE.values,# Index = Y-axis categories; Values = determine the length of each bar  
                 color = "#5faafa", width = 0.75, alpha = 0.6)            # Create vertical bars
plt.grid(True, linestyle = "--", linewidth = 0.4,       
         alpha = 0.6, axis = 'y')                                           # Adding gridnlines to the barchart

plt.title("Distribution of Substrate Sources", 
          fontsize = 16, fontweight = "bold")           # Adding title to the figure
plt.ylabel("Count", fontsize = 14)                      # Naming the Y-axis
plt.xlabel("Substrate Source", fontsize = 14)           # Naming the X-axis
plt.yticks(fontsize = 12)                               # Fontsize for the labels on the Y-axis
plt.xticks(fontsize = 12, rotation = 35, ha = "right")  # Fontsize for the labels on the X-axis, including rotation to prevent overlapping labels
plt.ylim(0, max(count_SUBSTRATE.values) * 1.15)         # Creating the limit on the Y-axis (+0.15% of the maximum value)

for bar_SS in bars_SS:
    yval_SS = bar_SS.get_height()                   # Get the height of the bar
    plt.text(bar_SS.get_x() + bar_SS.get_width()/2, # Position text at horizontal center of the bar
             yval_SS + 200,                         # Positioning the text above each bar
             int(yval_SS),                          # The value as round number
             ha='center', va = "bottom",            # Horizontal and vertical alignment
             fontweight = 'bold', fontsize = 12)    # Font weight and size

for spine in plt.gca().spines.values():
    spine.set_visible(False)            # Hiding each border from the plot

plt.tight_layout()                                                                                              # Automatically adjust spacing around the chart
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\EDA_figures\Feature_SubstrateSource_barplot.png", 
            dpi = 300, bbox_inches = "tight")                                                                   # Saving the image without excessive whitespace
plt.show()                                                                                                      # Displaying the figure


# ---------- NUMERICAL FEATURE SUMMARIES ----------
print("\nNUMERICAL FEATURES SUMMARIES") 

pd.set_option("display.max_columns", None)      # Show all columns without truncation
pd.set_option("display.width", 1000)            # Ensuring horizontal formatting

print(df[numerical_columns].describe().T)       # Print summary statistics for each of the numerical columns 


# ---------- VISUALISING DISTRIBUTION WITH NORMAL DISTRIBUTION OVERLAYS FOR NUMERICAL FEATURES ----------
num_features = len(numerical_columns)       # Count numer of numerical features
ncols = 3                                   # Num of columns in the subplot grid
nrows = int(np.ceil(num_features / ncols))  # Calculate num of row is subplot grid

fig, axes = plt.subplots(nrows, ncols, 
                         figsize = (15, 4 * nrows)) # Create subplot grid 15x4*nrows inches
axes = axes.flatten()                               # Flatten axes to 1D array

for i, column in enumerate(numerical_columns):
    data = df[column].dropna()  # Drop missing values
    mu = data.mean()            # Calculate mean              
    sigma = data.std()          # Calculate Std 
    
    count, bins, ignored = axes[i].hist(data, bins = 30, density = True, 
                                        alpha = 0.7, color = "#53a2f7", edgecolor = "white")  # Plot histogram, density=True normalises area to 1 for overlay
    
    if sigma > 0:                                                                          # Only calculate normal curve if data has variation
        pdf = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((bins - mu) / sigma)**2) # Calculate normal distribution curve (Probability Density Function)
        axes[i].plot(bins, pdf, linewidth = 2, color = "crimson", label = "Normal Fit")    # Plotting normal distribution in histogram
    
    axes[i].set_title(f"Feature: {column}", 
                      fontsize=12, fontweight = "bold")           # Adding title to the specific histogram
    axes[i].set_xlabel(column, fontsize = 10)                     # Naming the X-axis
    axes[i].set_ylabel("Density", fontsize = 10)                  # Naming the Y-axis
    axes[i].grid(True, linestyle = '--', linewidth = 0.3, alpha = 0.4)# Creating gridlines for each histogram

    axes[i].spines['top'].set_visible(False)    # Hiding the top border of each plot
    axes[i].spines['right'].set_visible(False)  # Hiding the right border of each plot

for j in range(num_features, len(axes)):
    fig.delaxes(axes[j])                    # Remove unused subplots (if any)

plt.tight_layout()                                                                                                  # Automatically adjust spacing around the figures
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\EDA_figures\Numerical_features_histograms_norm.png", 
            dpi = 300, bbox_inches="tight")                                                                         # Saving the image without excessive whitespace
plt.show()                                                                                                          # Displaying the figure


# ---------- VISUALISING POTENTIAL OUTLIERS AND OTHER STATISTIC USING BOXPLOTS FOR THE NUMERICAL FEATURES ----------
num_features = len(numerical_columns)       # Count numer of numerical features
ncols = 3                                   # Num of columns in the subplot grid
nrows = int(np.ceil(num_features / ncols))  # Calculate num of row is subplot grid

fig, axes = plt.subplots(nrows, ncols, 
                         figsize = (15, 2 * nrows),
                         sharey = False, sharex = False)    # Create subplot grid 15x2*nrows inches, without sharing X-axis and Y-axis 
axes = axes.flatten()                                       # Flatten axes to 1D array

boxprops = dict(linestyle = "-", linewidth = 1, color = "#3152f7")      # Border of the box, the interquartile range (IQR)
medianprops = dict(linestyle = "-", linewidth = 2, color="#fd1921")     # Median of each box, the 50th percentile 
whiskerprops = dict(linestyle = "--", linewidth = 2, color = "black")     # Whiskers of each boxplot, 1.5xIQR
capprops = dict(linestyle = "-", linewidth = 2, color = "grey")           # Mark the extreme non-outlier limits
flierprops = dict(marker = "o", markersize = 2, alpha = 0.4, 
                  markeredgecolor = "none", markerfacecolor = "#5ca2ee")# Outliers beyond the whiskers

for i, column in enumerate(numerical_columns):
    data_to_boxplot = df[column].dropna()   # Extract nuermical features data en removes missing data values

    axes[i].boxplot(data_to_boxplot, vert = False, widths = 0.4,               # Vert = False, creates horizontal boxplot, with widthds = 4 as costumized height tickness
                    patch_artist = True, boxprops = boxprops,                  # patch_artist = True, enabling filling colours in the boxplot
                    medianprops = medianprops, whiskerprops = whiskerprops, 
                    capprops = capprops, flierprops = flierprops)                       
    
    axes[i].set_title(f"Feature: {column}", fontsize = 12, fontweight = "bold")     # Adding title to the specific boxplot
    axes[i].set_ylabel("", fontsize=10)                                             # No label for y-axis as name already in title
    axes[i].set_xlabel("Value", fontsize = 10)                                      # Naming the X-axis
    axes[i].set_yticks([])                                                          # Hide y-ticks since title names the feature
    axes[i].set_ylim(0.5, 1.5)                                                      # Crops excessive whitespaces around the boxplot
    axes[i].xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f'{x:g}'))  # Making X-axis values to standard integer notation

    axes[i].grid(True, linestyle = '--', linewidth = 0.3, alpha = 0.4, axis = 'x')  # Creating gridlines for each boxplot
    
    axes[i].spines['top'].set_visible(False)    # Hiding the top border of each plot
    axes[i].spines['right'].set_visible(False)  # Hiding the right border of each plot
    axes[i].spines['left'].set_visible(False)   # Hiding the left border of each plot

for j in range(num_features, len(axes)):
    fig.delaxes(axes[j])                    # Remove unused subplots (if any)

plt.tight_layout()                                                                           # Automatically adjust spacing around the figures
plt.savefig(r"EDA_figures\Numerical_features_boxplot.png", dpi = 300, bbox_inches = "tight") # Saving the image without excessive whitespace
plt.show()                                                                                   # Showing the figure                                                                      


# ---------- UNDERSTANDING FEATURE CORRELATIONS USING HEATMAP ----------
correlation_matrix = df[numerical_columns].corr()   # Get CM from the numerical features

plt.figure(figsize = (10, 10))    # Create figure 10X10 inches 

ax = sns.heatmap(correlation_matrix, annot = True, fmt = ".2f",         # Creating the heatmap, with 2 decimals behind comma for each correlation value
                 cmap = "coolwarm", center = 0, vmin = -1, vmax = 1,    # Centering the text and having a range [-1, 1]
                 square = True, cbar_kws = {"shrink": 0.8},             # colourbar alignment scaling down to 80% of the square heatmap
                 annot_kws = {"size":8, "color":"black"})               # Controlling individual labels within the heatmap

plt.title('Numerical feature Correlation Matrix', fontsize = 16, 
          fontweight = "bold", pad = 15)                            # Title of the heatmap, pad controlling the spacing between title and top border
plt.xticks(fontsize = 10, rotation = 90)                            # X-axis fontsize and rotationi
plt.yticks(fontsize = 10, rotation = 0)                             # Y-axis fontsize without rotation

for spine in ax.spines.values():    # Adding a border around the heatmap
    spine.set_visible(True)

plt.tight_layout()                                                                                                      # Automatically adjust spacing around the figures
plt.savefig(r"E:\Tilburg_University\Master_Thesis_2026\Figures\EDA_figures\Numerical_features_correlation_heatmap.png", 
            dpi = 300, bbox_inches = "tight")                                                                           # Saving the image without excessive whitespace
plt.show()                                                                                                              # Showing the figure   


# ---------- CLOSING THE LOGGER ----------
sys.stdout = logger.terminal
logger.close()