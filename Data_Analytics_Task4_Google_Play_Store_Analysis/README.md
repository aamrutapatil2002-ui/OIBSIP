# Google Play Store Data Analysis

**Oasis Infobyte Data Analytics Internship — Task 4**  
**Created by:** Amruta Arvind Patil

## Overview
Analyzed Google Play Store application metadata and user reviews to explore app categories, ratings, pricing, installs, estimated revenue, and review sentiment.

## Tools
Python, Jupyter Notebook, Pandas, NumPy, Matplotlib, Seaborn, and NLTK VADER.

## Dataset and workflow
The project uses the Google Play Store apps dataset and user reviews dataset. Work includes data cleaning, exploratory analysis, rating and category comparisons, free-versus-paid analysis, paid-app price analysis, estimated revenue by category, and VADER sentiment analysis.

## Key findings
- Applications analyzed: **10,357**
- User reviews analyzed: **29,692**
- Average app rating: **4.19**
- Most common category: **FAMILY**
- Free apps: **9,592 (92.61%)**
- Paid apps: **765 (7.39%)**
- Highest average-rating category: **EVENTS (4.44)**
- Lowest average-rating category: **DATING (3.97)**
- App size vs. installs correlation: **0.169** (weak positive relationship)

### Review sentiment
| Sentiment | Reviews | Share |
|---|---:|---:|
| Positive | 20,129 | 67.79% |
| Negative | 5,852 | 19.71% |
| Neutral | 3,711 | 12.50% |

The FAMILY category had the highest estimated revenue among paid apps. Revenue is a rough estimate calculated as listed price multiplied by reported installs; it is not actual revenue.

## Files
- `Amruta_Task4.ipynb` — complete analysis notebook
- `Amruta_Task4.py` — exported Python script
- `Amruta_Task4.pdf` — project report
- `Amruta_Task4.zip` — project archive
- `Sentiment_Distribution.png` — sentiment visualization

## Run
Install dependencies:
```bash
pip install pandas numpy matplotlib seaborn nltk
```
Download the VADER lexicon:
```python
import nltk
nltk.download("vader_lexicon")
```
Open the notebook in Jupyter and run cells in order. Update local dataset paths if needed.

## Conclusion
The analysis indicates that free apps dominate the dataset and that most analyzed user reviews are positive. Category, rating, pricing, and sentiment patterns provide useful context for understanding the app marketplace.
