# Wine Quality Prediction – Machine Learning Project

## 1. Project Overview
This project predicts wine quality using physicochemical properties of red wine. Machine learning classification models are trained and compared to identify the most suitable model.

## 2. Objective
- Analyze the Wine Quality dataset.
- Clean and prepare the data.
- Explore relationships between chemical properties and wine quality.
- Classify wine into Low, Medium, and High quality categories.
- Train and compare three machine learning models.

## 3. Dataset
**Dataset:** UCI Wine Quality – Red Wine Dataset

- Original dataset: `winequality-red.csv`
- Cleaned dataset: `winequality-red-cleaned.csv`
- Original records: 1,599
- Records after duplicate removal: 1,359
- Input features: 11 physicochemical properties

## 4. Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## 5. Data Cleaning and Exploratory Data Analysis
- Checked dataset structure and data types.
- Identified missing values and duplicate records.
- Removed 240 duplicate records.
- Created feature distribution charts.
- Generated a correlation heatmap.
- Examined wine quality class distribution.

## 6. Quality Categories
The original quality scores were converted into three categories:

- Low: Scores 3–4
- Medium: Scores 5–6
- High: Scores 7–8

## 7. Machine Learning Models
The following models were trained and evaluated:

1. Random Forest Classifier
2. SGD Classifier
3. Support Vector Classifier (SVC)

The dataset was divided into training and testing sets using stratified sampling.

## 8. Model Performance

| Model | Accuracy | Macro F1 Score |
|---|---:|---:|
| Random Forest | 81.6% | 0.505 |
| SGD Classifier | 80.5% | 0.483 |
| SVC | 84.6% | 0.432 |

Random Forest achieved the highest macro F1 score, while SVC achieved the highest accuracy.

## 9. Final Conclusion
Random Forest was the most suitable model among the three tested when balanced performance across quality categories was considered, based on its highest macro F1 score and macro recall.

SVC achieved the highest overall accuracy. The results also highlight the challenge of class imbalance in wine quality classification.

## 10. Project Files
- Jupyter Notebook (`.ipynb`)
- Python script (`.py`)
- Original dataset (`.csv`)
- Cleaned dataset (`.csv`)
- EDA charts (`.png`)
- Random Forest feature importance chart (`.png`)
- Model performance comparison (`.csv`)

## 11. Learning Outcomes
- Data cleaning and preprocessing
- Exploratory data analysis
- Feature engineering
- Classification model training
- Model evaluation and comparison
- Data visualization

**Project Type:** Data Analytics and Machine Learning  
**Level:** Internship Task
