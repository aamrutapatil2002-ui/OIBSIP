# House Price Prediction Using Linear Regression

## Project overview
This project builds machine-learning regression models to estimate residential sale prices using the Ames Housing training dataset.

## Dataset
- File expected: `train.csv`
- Dataset size: 1,460 rows and 81 columns
- Target column: `SalePrice`

Place `train.csv` in the project folder and update the file path in the notebook/script if your folder location is different.

## Workflow
1. Load and explore the dataset.
2. Review missing values and descriptive statistics.
3. Prepare numerical and categorical features.
4. Split the data into training and testing sets (80:20, random_state=42).
5. Apply median and most-frequent imputation and one-hot encoding.
6. Train Linear Regression and Ridge Regression models.
7. Evaluate using MSE, RMSE, and R-squared.
8. Review the visualizations and model results.

## Recorded results
| Metric | Linear Regression | Ridge Regression |
|---|---:|---:|
| MSE | 979,376,460.09 | 1,194,778,185.40 |
| RMSE | 31,294.99 | 34,565.56 |
| R-squared | 0.8723 | 0.8442 |

Linear Regression performed better on the recorded test split.

## Files
- `Amruta_Task5.ipynb` — executed Jupyter Notebook
- `Amruta_Task5.py` — Python script exported from notebook code cells
- `Amruta_Task5_House_Price_Prediction_Report.pdf` — final project report
- `requirements.txt` — Python dependencies

## Technologies
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Jupyter Notebook.
