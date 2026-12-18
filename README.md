# Task 3 – Data Cleaning

## Project Overview
This project focuses on cleaning and preparing the Adult Census Income dataset using Python. The objective is to improve data quality by identifying and handling missing values, duplicate records, inconsistent text values, incorrect data types, and potential outliers.

## Dataset Information
- **Dataset:** Adult Census Income Dataset
- **Source:** UCI Machine Learning Repository
- **Original Records:** 32,561
- **Columns:** 15
- **Tools:** Python, Pandas, NumPy, Jupyter Notebook

## Data Cleaning Activities

1. **Data Inspection**
   - Examined dataset structure, columns, and data types.
   - Checked missing values and duplicate records.

2. **Missing Value Handling**
   - Identified missing values in workclass, occupation, and native_country.
   - Replaced missing categorical values using the mode.

3. **Duplicate Removal**
   - Identified and removed 24 duplicate records.

4. **Text Standardization**
   - Removed leading and trailing spaces from categorical columns.

5. **Outlier Detection**
   - Applied the Interquartile Range (IQR) method.
   - Identified potential outliers in numerical columns.
   - Retained them because they may represent valid observations.

6. **Data Type Conversion**
   - Converted categorical columns to category data types.
   - Verified numerical and categorical data types.

7. **Export**
   - Saved the cleaned dataset as a CSV file.

## Before and After Cleaning

| Metric | Before Cleaning | After Cleaning |
|---|---:|---:|
| Total Rows | 32,561 | 32,537 |
| Total Columns | 15 | 15 |
| Missing Values | 4,262 | 0 |
| Duplicate Records | 24 | 0 |

## Project Files
- `Amruta_Task3.ipynb` – Jupyter Notebook containing the code and outputs.
- `Amruta_Task3.py` – Python script.
- `Amruta_Task3_Cleaned_Dataset.csv` – Cleaned dataset.
- `Amruta_Task3.pdf` – Project report.

## Key Outcomes
- Successfully handled all identified missing values.
- Removed duplicate records.
- Standardized categorical text values.
- Detected and documented potential outliers.
- Improved dataset consistency and quality.
- Exported a cleaned dataset for further analysis.

## Conclusion
The project demonstrates the importance of data cleaning in the data analytics process. The cleaned dataset is more consistent and ready for further exploratory data analysis and machine learning applications.

## Internship
**Oasis Infobyte Internship Program – Data Analytics**

**Task 3: Data Cleaning**

**Created by:** 
Amruta Arvind Patil