# Task 4: Sentiment Analysis

**Oasis Infobyte – Data Analytics Internship | Data Analytics | Level 1**

## Project overview
This project analyzes airline customer tweets and classifies each tweet as **negative**, **neutral**, or **positive**. It demonstrates text cleaning, TF-IDF feature extraction, supervised machine learning, model evaluation, and visual communication of results.

## Dataset
- File: `Tweets.csv`
- Original size: 14,640 rows and 15 columns
- Analysis fields: `text` and `airline_sentiment`
- Full-row duplicates removed: 36
- Final analysis records after cleaning: 14,556

## Tools and libraries
Python, Pandas, Matplotlib, Seaborn, scikit-learn, WordCloud, Jupyter Notebook.

## Workflow
1. Load and inspect the dataset.
2. Remove exact duplicate rows and retain the tweet text and sentiment label.
3. Check and handle missing values in the required columns.
4. Clean tweets by lowercasing, removing URLs and mentions, removing non-letter characters, and filtering common English stop words while retaining `no`, `nor`, and `not`.
5. Remove tweets that become empty after cleaning.
6. Split the text into training and testing sets using stratification.
7. Fit TF-IDF **only on the training text**, then transform the test text. This avoids data leakage.
8. Train and evaluate Multinomial Naive Bayes and Logistic Regression.
9. Compare model accuracy, inspect confusion matrices, create word clouds, and review misclassified examples.

## Results from the reproducible project run

| Model | Test accuracy |
|---|---:|
| Multinomial Naive Bayes | 74.42% |
| Logistic Regression | 78.33% |

The model with the higher test accuracy performed better on this particular test split. Accuracy alone does not capture all class-level performance, so the notebook also prints precision, recall, F1-score, and confusion matrices.

### Sentiment distribution
- Negative: 9,150 (62.86%)
- Neutral: 3,059 (21.02%)
- Positive: 2,347 (16.12%)

## Project files
- `Amruta_Task4.ipynb` – executed notebook with code and outputs
- `Amruta_Task4.py` – standalone Python script
- `Tweets.csv` – source dataset
- `Amruta_Task4.pdf` – project report
- `Sentiment_Distribution.png`
- `Model_Accuracy_Comparison.png`
- `Confusion_Matrix_Comparison.png`
- `Sentiment_WordClouds.png`
- `Misclassified_Tweets_Sample.csv`
- `requirements.txt`

## How to run
1. Place all project files in one folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `Amruta_Task4.ipynb` in Jupyter and run all cells, or run:
   ```bash
   python Amruta_Task4.py
   ```

## Reproducibility note
This revised version uses scikit-learn's built-in English stop-word list, retaining `no`, `nor`, and `not`, so it does not require downloading the NLTK stopwords corpus. The stop-word list differs from NLTK's list; therefore, results may differ slightly from an earlier notebook run that used NLTK. The accuracy values above were recalculated using the included implementation and fixed random seed (`42`).

## Internship details
- Organization: Oasis Infobyte
- Track: Data Analytics
- Level: 1
- Task: Sentiment Analysis
