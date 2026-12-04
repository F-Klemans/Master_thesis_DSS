# ---------------------------------------------------------------------------------------------------------------------------------------------
# Combining sub-dataset into one big dataset
# Last modified: 26 August 2026
# ---------------------------------------------------------------------------------------------------------------------------------------------


# ---------- LIBRARIES ----------
from datetime import datetime
import glob
import os
import pandas as pd


# ---------- LOADING THE PATH ----------
excel_dir = r"E:\Tilburg_University\Master_Thesis_2026\Datasets\excel_files"             # Working directory where Excel files are stored
csv_dir = os.path.join(excel_dir, "CSV_files")                                           # New working directory where the CSV files go to

current_date = datetime.now().strftime("%d-%m-%Y")                                 # Get the current date as day-month-year
combined_dir = os.path.join(excel_dir, "Combined_files_", current_date)            # New working directory where the combined file goes to

os.makedirs(csv_dir, exist_ok = True)             # Only create the CSV_dir if it doesn't exist already                      
os.makedirs(combined_dir, exist_ok = True)        # Only create the combined_dir if it doesn't exist already 


# ---------- CONVERT ORIGINAL EXCEL FILES TO CSV FILES ----------
excel_files = glob.glob(os.path.join(excel_dir, "*Combined*.xls*"))                 # Search for all files in excel_dir with 'combined' in filename
print("Step 1: Converting", len(excel_files), "Excel files converted to CSV...")    # Print number of Excel file with 'combined' that will convert to CSV files

# Loop through all Excel files that are found
for file in excel_files:
    filename = os.path.basename(file)                       # Extract filename from complete path
    base_name = os.path.splitext(filename)[0]               # Remove extensions from filename
    df_temp = pd.read_excel(file, dtype = {"Pattern": str}) # Read Excel file into a pandas dataframe
    csv_path = os.path.join(csv_dir, f"{base_name}.csv")    # Create the output for individual CSV file
    df_temp.to_csv(csv_path, index = False)                 # Save the dataframe as CSV file


# ---------- COMBINING THE CSV FILES INTO A SINGLE COMBINED FILE ----------
generated_csvs = glob.glob(os.path.join(csv_dir, "*Combined*.csv"))             # Search for CSV files in CSV folder
print("Step 2: Combining", len(generated_csvs),"CSV files into single file...") # Print number of CSVs file with 'combined' that will aggregate

df_list = []    # Create an empty list to store each individual dataframe before aggregation 

# Looping through all CSVS that are found
for file in generated_csvs:
    df = pd.read_csv(file, dtype={"Pattern": str})              # Read CSV file into a pandas dataframe
    filename_str = os.path.splitext(os.path.basename(file))[0]  # Extract filename without any extensions (dir and .csv)
    source_label = filename_str.split("Combined")[0]            # Extrat filename before word 'combined'
    df.insert(0, "Substrate_source", source_label)              # Insert new column 'Substrate_source' to dataframe
    df_list.append(df)                                          # Ass current dataframe to 'df_list'

# Checking if 'df_list' contains at least one dataframe
# Prevents an error if no CSV file is found
if df_list:
    Combined_dataset_master_thesis = pd.concat(df_list, ignore_index=True)                              # Combine all dataframes in 'df_list' vertically
    Combined_dataset_master_thesis["Pattern"] = (Combined_dataset_master_thesis["Pattern"].astype(str)) # Convert 'Pattern' column in dataframe to a string

    csv_output_path = os.path.join(combined_dir, "Combined_dataset_master_thesis.csv")  # Create complete output for aggregated dataframe 
    Combined_dataset_master_thesis.to_csv(csv_output_path, index=False)                 # Save the aggregated dataframe as CSV file

    xlsx_output_path = os.path.join(combined_dir, "Combined_dataset_master_thesis.xlsx")            # Create complete aggregated output for Excel file
    with pd.ExcelWriter(xlsx_output_path, engine = "openpyxl") as writer:
        Combined_dataset_master_thesis.to_excel(writer, index = False, sheet_name = "Combined_Data")# Write the combined dataframe into an Excel file
        ws = writer.sheets["Combined_Data"] # Access thr Excel worksheet 'Combined_Data'                 
        for cell in ws["B"]:                
            cell.number_format = "@"        # Set the Excel format for each column B ('Pattern') to @ (string)

    # Printing final information
    print("CSV saved (for Python processing):", csv_output_path)    # Print complete location of the generated CSV file
    print("Excel saved (for viewing in Excel):", xlsx_output_path)  # Print complete location of the generated Excel file
    print("Dataset Shape:", Combined_dataset_master_thesis.shape)   # Print the dimensions of the aggregated dataset

    # Display the total number and names of the features 
    feature_list = list(Combined_dataset_master_thesis.columns) # Extract all column names
    print("Total Features", len(feature_list))                  # Print the total number of features
    for idx, feature_name in enumerate(feature_list, 1):            
        print(idx,")", feature_name)                            # Printing each feature with corresponding index