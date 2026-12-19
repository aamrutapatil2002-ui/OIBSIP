# Credit Card Fraud Detection

A machine learning project that detects potentially fraudulent credit card transactions using Logistic Regression, Random Forest, and Decision Tree.

## Project Overview
The project covers exploratory data analysis, class-imbalance handling with SMOTE, stratified train/test splitting, model training, evaluation, confusion matrices, ROC curve comparison, and feature importance.

## Repository Contents
- `Credit_Card_Fraud_Detection.ipynb` – completed Jupyter Notebook
- `report/Credit_Card_Fraud_Detection_Report.pdf` – project report
- `charts/` – exported analysis charts and model evaluation visuals
- `model_results.csv` – Precision, Recall, F1 Score, and ROC-AUC comparison
- `requirements.txt` – Python dependencies
- `.gitignore` – excludes the large raw dataset from Git

## Dataset Setup
The original `creditcard.csv` dataset is not stored in this repository because it is approximately 143.8 MB and exceeds GitHub's standard 100 MB per-file limit.

Download the Credit Card Fraud Detection dataset from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

After downloading, place `creditcard.csv` in the same folder as this notebook:

```text
Credit-Card-Fraud-Detection/
├── Credit_Card_Fraud_Detection.ipynb
├── creditcard.csv
├── README.md
├── requirements.txt
├── model_results.csv
├── charts/
└── report/
```

The dataset file is intentionally ignored by Git through `.gitignore`.

## Installation
Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the Notebook
1. Download the dataset and place `creditcard.csv` beside the notebook.
2. Open this repository folder in Jupyter Notebook or JupyterLab.
3. Open `Credit_Card_Fraud_Detection.ipynb`.
4. Run the notebook cells from top to bottom.

## Model Results

| Model | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.1341 | 0.8980 | 0.2334 | 0.9765 |
| Random Forest | 0.8351 | 0.8265 | 0.8308 | 0.9644 |
| Decision Tree | 0.1343 | 0.8673 | 0.2326 | 0.9231 |

Random Forest achieved the highest Precision and F1 Score. Logistic Regression achieved the highest Recall and ROC-AUC.

## Scalability Note
The report discusses a proposed architecture for handling one million transactions per hour using streaming, distributed processing, scalable deployment, and monitoring. This throughput was not benchmarked in this project.

## Disclaimer
This is an educational machine learning project. Predictions should not be used as the sole basis for real financial decisions.
