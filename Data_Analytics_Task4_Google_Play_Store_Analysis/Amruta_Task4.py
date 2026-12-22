"""
Oasis Infobyte Data Analytics Internship
Task 4: Sentiment Analysis
Run this script in the same folder as Tweets.csv.
"""
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load and inspect the data
df = pd.read_csv("Tweets.csv")
print("Original shape:", df.shape)
print("Full-row duplicates:", df.duplicated().sum())

# 2. Remove full-row duplicates and keep analysis columns
df = df.drop_duplicates().loc[:, ["text", "airline_sentiment"]].copy()
print("Missing values:\n", df.isnull().sum())
df = df.dropna(subset=["text", "airline_sentiment"]).copy()

# 3. Clean tweet text. Retain negation words (no, nor, not).
stop_words = set(ENGLISH_STOP_WORDS) - {"no", "nor", "not"}

def clean_tweet(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_tweet)
empty_count = (df["clean_text"].str.strip() == "").sum()
print("Empty tweets after cleaning:", empty_count)
df = df[df["clean_text"].str.strip() != ""].copy()
print("Final analysis shape:", df.shape)

# 4. Sentiment distribution
sentiment_counts = df["airline_sentiment"].value_counts().reindex(
    ["negative", "neutral", "positive"], fill_value=0
)
print("\\nSentiment counts:\\n", sentiment_counts)
print("\\nSentiment percentages:\\n", sentiment_counts / len(df) * 100)

plt.figure(figsize=(8, 5))
sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values,
            hue=sentiment_counts.index, palette="Set2", legend=False)
plt.title("Sentiment Distribution of Airline Tweets")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")
plt.tight_layout()
plt.savefig("Sentiment_Distribution.png", dpi=220)
plt.show()

# 5. Split BEFORE fitting TF-IDF to prevent data leakage
X_train_text, X_test_text, y_train, y_test = train_test_split(
    df["clean_text"], df["airline_sentiment"],
    test_size=0.2, random_state=42,
    stratify=df["airline_sentiment"]
)
print("Training records:", len(X_train_text))
print("Testing records:", len(X_test_text))

# 6. Fit TF-IDF only on training text
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train = tfidf.fit_transform(X_train_text)
X_test = tfidf.transform(X_test_text)
print("Training feature shape:", X_train.shape)
print("Testing feature shape:", X_test.shape)

# 7. Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
y_pred_nb = nb_model.predict(X_test)
nb_accuracy = accuracy_score(y_test, y_pred_nb)
print("\\nNaive Bayes accuracy:", round(nb_accuracy * 100, 2), "%")
print(classification_report(y_test, y_pred_nb, zero_division=0))

# 8. Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, y_pred_lr)
print("\\nLogistic Regression accuracy:", round(lr_accuracy * 100, 2), "%")
print(classification_report(y_test, y_pred_lr, zero_division=0))

# 9. Accuracy comparison
plt.figure(figsize=(8, 5))
models = ["Naive Bayes", "Logistic Regression"]
accuracies = [nb_accuracy * 100, lr_accuracy * 100]
bars = plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
for bar, value in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, value + 1,
             f"{value:.2f}%", ha="center")
plt.tight_layout()
plt.savefig("Model_Accuracy_Comparison.png", dpi=220)
plt.show()

# 10. Confusion matrices
labels = ["negative", "neutral", "positive"]
cm_nb = confusion_matrix(y_test, y_pred_nb, labels=labels)
cm_lr = confusion_matrix(y_test, y_pred_lr, labels=labels)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(cm_nb, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels, ax=axes[0])
axes[0].set_title("Naive Bayes Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
sns.heatmap(cm_lr, annot=True, fmt="d", cmap="Greens",
            xticklabels=labels, yticklabels=labels, ax=axes[1])
axes[1].set_title("Logistic Regression Confusion Matrix")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
plt.tight_layout()
plt.savefig("Confusion_Matrix_Comparison.png", dpi=220)
plt.show()

# 11. Word clouds
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, sentiment in zip(axes, labels):
    words = " ".join(df.loc[df["airline_sentiment"] == sentiment, "clean_text"])
    wordcloud = WordCloud(width=700, height=450, background_color="white",
                          collocations=False).generate(words or "no data")
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.set_title(sentiment.title() + " Tweets")
    ax.axis("off")
plt.tight_layout()
plt.savefig("Sentiment_WordClouds.png", dpi=220)
plt.show()

# 12. Error analysis
error_analysis = pd.DataFrame({
    "Actual Sentiment": y_test.values,
    "Predicted Sentiment": y_pred_lr,
    "Tweet": df.loc[y_test.index, "text"].values
})
misclassified = error_analysis[
    error_analysis["Actual Sentiment"] != error_analysis["Predicted Sentiment"]
]
print("\\nTotal Logistic Regression misclassifications:", len(misclassified))
print(misclassified.head(5).to_string(index=False))
misclassified.head(10).to_csv("Misclassified_Tweets_Sample.csv", index=False)

print("\\nProject completed. Generated charts and error-analysis CSV are saved in this folder.")
