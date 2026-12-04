# Master Thesis: Parent vs. Satellite Bloodstain Classification

Machine learning pipeline developed for a Master's thesis in Data Science & Society focusing on Bloodstain Pattern Analysis (BPA). 
Evaluates Linear Discriminant Analysis (LDA), Random Forest (RF), and Extreme Gradient Boosting (XGBoost) across 30,273 bloodstain instances on indoor (`paper`, `tile`) and outdoor (`grass`, `snow`) substrates.
Includes, Log-transformed morphological and intensity features, factorial experimentation for class imbalance, F-0.5 threshold tuning, statistical comparison, and substrate-level error analysis.

## Pipeline Overview
1. **Data Preparation & Splitting**
   - `Combining_Datasets.py` — Combines and prepares the bloodstain datasets.
   - `EDA_Initial_Inspection.py` — Performs exploratory data analysis and initial feature/distribution inspection.
   - `Stratified_vs_Random_Splitting.py` — Compares and applies stratified splitting to preserve class and substrate proportions.

2. **Modeling & Tuning**
   - `Factorial_Design.py` — Runs the factorial experiments evaluating feature sets, class imbalance strategies, and augmentation options.
   - `Hyperparameter_Tuning_Models.py` — Tunes hyperparameters and decision thresholds F-0.5 for LDA, Random Forest, and XGBoost.
   - `Model_evaluation_test_set.py` — Evaluates the final tuned models on the withheld hold-out test set.

3. **Validation, Error & Simulation Analysis**
   - `Statistical_Analysis.py` — Performs non-parametric statistical testing (Friedman test) across cross-validation folds.
   - `Error_Analysis.py` — Examines misclassifications, false negative/positive rates, and substrate-specific patterns (`paper`, `tile`, `grass`, `snow`).
   - `Simulation_Synthetic_Data.py` — Runs synthetic stress-testing simulations.

4. **Visualization**
   - `Thesis_Plots.py` — Generates figures and plots used in the thesis and presentation.
