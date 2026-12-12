"""
Project 1: Exploratory Data Analysis on Retail Sales Data
Run from the folder containing retail_sales_dataset.csv.
Install dependencies: %pip install pandas numpy matplotlib seaborn
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("retail_sales_dataset.csv")
df["Date"] = pd.to_datetime(df["Date"])

print("Shape:", df.shape)
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

numeric_cols = ["Age", "Quantity", "Price per Unit", "Total Amount"]
print("\nDescriptive statistics:")
print(df[numeric_cols].describe())
print("\nMean:\n", df[numeric_cols].mean())
print("\nMedian:\n", df[numeric_cols].median())
print("\nMode:\n", df.mode().iloc[0])
print("\nStandard deviation:\n", df[numeric_cols].std())

df["Month"] = df["Date"].dt.to_period("M")
monthly_sales = df.groupby("Month")["Total Amount"].sum()
print("\nMonthly sales:\n", monthly_sales)
monthly_sales.index = monthly_sales.index.astype(str)
monthly_sales.plot(kind="line", marker="o", figsize=(10, 5), title="Monthly Retail Sales Trend")
plt.xlabel("Month"); plt.ylabel("Total Sales"); plt.xticks(rotation=45); plt.grid(True); plt.tight_layout(); plt.show()

df["Quarter"] = df["Date"].dt.to_period("Q")
quarterly_sales = df.groupby("Quarter")["Total Amount"].sum()
print("\nQuarterly sales:\n", quarterly_sales)
quarterly_sales.index = quarterly_sales.index.astype(str)
quarterly_sales.plot(kind="bar", figsize=(8, 5), title="Quarterly Retail Sales")
plt.xlabel("Quarter"); plt.ylabel("Total Sales"); plt.xticks(rotation=0); plt.tight_layout(); plt.show()

bins = [0, 20, 30, 40, 50, 60, 100]
labels = ["Below 20", "20-30", "31-40", "41-50", "51-60", "Above 60"]
df["Age Group"] = pd.cut(df["Age"], bins=bins, labels=labels)
age_counts = df["Age Group"].value_counts().sort_index()
print("\nAge group transaction counts:\n", age_counts)
age_counts.plot(kind="bar", figsize=(8, 5), title="Transaction Count by Age Group")
plt.xlabel("Age Group"); plt.ylabel("Transactions"); plt.xticks(rotation=0); plt.tight_layout(); plt.show()

gender_counts = df["Gender"].value_counts()
print("\nGender counts:\n", gender_counts)
print("\nGender percentages:\n", df["Gender"].value_counts(normalize=True) * 100)
gender_counts.plot(kind="pie", autopct="%1.1f%%", startangle=90, figsize=(6, 6), title="Gender Distribution")
plt.ylabel(""); plt.tight_layout(); plt.show()

category_sales = df.groupby("Product Category")["Total Amount"].sum().sort_values(ascending=False)
print("\nSales by product category:\n", category_sales)
category_sales.plot(kind="bar", figsize=(8, 5), title="Sales by Product Category")
plt.xlabel("Category"); plt.ylabel("Total Sales"); plt.xticks(rotation=0); plt.tight_layout(); plt.show()

corr = df[["Age", "Quantity", "Price per Unit", "Total Amount"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap"); plt.tight_layout(); plt.show()

plt.figure(figsize=(8, 5))
plt.hist(df["Total Amount"], bins=20, edgecolor="black")
plt.title("Distribution of Retail Transaction Amounts")
plt.xlabel("Total Amount"); plt.ylabel("Frequency"); plt.tight_layout(); plt.show()

# Limitation: this dataset has Product Category, but no individual product name/ID.
# Therefore, a genuine top-10 individual products-by-revenue ranking cannot be calculated.
