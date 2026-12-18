#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().run_line_magic('pip', 'install pandas numpy matplotlib seaborn scikit-learn openpyxl')


# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

print("All libraries imported successfully!")


# In[3]:


df = pd.read_excel("Amruta_Task2_Dataset.xlsx")

print("Dataset loaded successfully!")
df.head()


# In[4]:


print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


# In[5]:


# Check duplicate records

duplicate_count = df.duplicated().sum()

print("Total Duplicate Rows:", duplicate_count)


# In[6]:


# Remove duplicate records

df = df.drop_duplicates()

print("Duplicate records removed successfully!")
print("Dataset Shape After Removing Duplicates:", df.shape)

print("Remaining Duplicate Rows:", df.duplicated().sum())


# In[7]:


# Check missing values before cleaning

print("Missing values before cleaning:")
print(df.isnull().sum())

# Remove rows with missing CustomerID

df = df.dropna(subset=["CustomerID"])

print("\nMissing CustomerID rows removed successfully!")
print("Dataset Shape After Removing Missing CustomerID:", df.shape)

# Check missing values again

print("\nMissing values after cleaning:")
print(df.isnull().sum())


# In[8]:


print("Dataset Shape:", df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())


# In[9]:


# Check cancelled transactions

cancelled = df[df["InvoiceNo"].astype(str).str.startswith("C")]

print("Cancelled Transactions:", len(cancelled))

# Check negative or zero quantities

print("Negative Quantity Rows:", (df["Quantity"] < 0).sum())
print("Zero Quantity Rows:", (df["Quantity"] == 0).sum())

# Check negative or zero prices

print("Negative UnitPrice Rows:", (df["UnitPrice"] < 0).sum())
print("Zero UnitPrice Rows:", (df["UnitPrice"] == 0).sum())


# In[10]:


# Remove cancelled invoices

df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

# Remove invalid purchase quantities and prices

df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

print("Invalid transactions removed successfully!")

print("Final Dataset Shape:", df.shape)

print("\nRemaining Negative Quantities:", (df["Quantity"] < 0).sum())
print("Remaining Zero Prices:", (df["UnitPrice"] == 0).sum())


# In[11]:


# Calculate total purchase amount

df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

print("TotalAmount column created successfully!")

df[["InvoiceNo", "CustomerID", "Quantity",
    "UnitPrice", "TotalAmount"]].head()


# In[12]:


# Find the latest transaction date

print("First Transaction Date:", df["InvoiceDate"].min())
print("Last Transaction Date:", df["InvoiceDate"].max())

# Set reference date as one day after the last transaction

reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

print("\nReference Date:", reference_date)


# In[13]:


# Calculate RFM values for each customer

rfm = df.groupby("CustomerID").agg({

    "InvoiceDate": lambda x: (reference_date - x.max()).days,

    "InvoiceNo": "nunique",

    "TotalAmount": "sum"

})

# Rename columns

rfm.rename(columns={

    "InvoiceDate": "Recency",

    "InvoiceNo": "Frequency",

    "TotalAmount": "Monetary"

}, inplace=True)

# Display RFM table

print("RFM Table Created Successfully!")

print("RFM Shape:", rfm.shape)

rfm.head()


# In[14]:


# Calculate Average Purchase Value

rfm["AveragePurchaseValue"] = (
    rfm["Monetary"] / rfm["Frequency"]
)

# Calculate historical Customer Lifetime Value

rfm["CLV"] = (
    rfm["AveragePurchaseValue"] * rfm["Frequency"]
)

# Display customer metrics

print("Average Purchase Value and CLV calculated successfully!")

rfm.head()


# In[15]:


# Select RFM features

rfm_features = rfm[["Recency", "Frequency", "Monetary"]]

# Apply StandardScaler

scaler = StandardScaler()

rfm_scaled = scaler.fit_transform(rfm_features)

# Convert scaled data into DataFrame

rfm_scaled_df = pd.DataFrame(
    rfm_scaled,
    columns=["Recency", "Frequency", "Monetary"],
    index=rfm.index
)

print("RFM Features Standardized Successfully!")

rfm_scaled_df.head()


# In[16]:


# Elbow Method

inertia = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(rfm_scaled_df)
    inertia.append(kmeans.inertia_)

# Plot Elbow Graph

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia, marker="o")

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(range(1, 11))
plt.grid(True)
plt.show()


# In[17]:


# Display inertia values for each K

for k, value in zip(range(1, 11), inertia):
    print(f"K = {k}, Inertia = {value:.2f}")


# In[18]:


# Apply K-Means with 3 clusters

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(rfm_scaled_df)

print("K-Means Clustering Completed Successfully!")

print("\nCustomer Count in Each Cluster:")
print(rfm["Cluster"].value_counts().sort_index())

rfm.head()


# In[19]:


# Calculate average RFM values for each cluster

cluster_summary = rfm.groupby("Cluster").agg({
    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": "mean",
    "AveragePurchaseValue": "mean",
    "CLV": "mean"
}).round(2)

# Add customer count

cluster_summary["CustomerCount"] = rfm.groupby("Cluster").size()

print("Customer Cluster Profile:")
cluster_summary


# In[20]:


print("Total Customers:", len(rfm))

print("\nCluster Counts:")
print(rfm["Cluster"].value_counts().sort_index())

print("\nCluster Profile Counts:")
print(rfm.groupby("Cluster").size())

print("\nCluster Summary Shape:")
print(cluster_summary.shape)


# In[21]:


cluster_summary = rfm.groupby("Cluster").agg(
    Recency=("Recency", "mean"),
    Frequency=("Frequency", "mean"),
    Monetary=("Monetary", "mean"),
    AveragePurchaseValue=("AveragePurchaseValue", "mean"),
    CLV=("CLV", "mean"),
    CustomerCount=("Cluster", "count")
).round(2)

print("Final Customer Cluster Profile:")
cluster_summary


# In[22]:


# Customer Count by Cluster

plt.figure(figsize=(8, 5))

sns.countplot(
    data=rfm.reset_index(),
    x="Cluster",
    hue="Cluster",
    palette="viridis",
    legend=False
)

plt.title("Customer Count by Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()


# In[24]:


plt.figure(figsize=(8, 5))

sns.countplot(
    data=rfm.reset_index(),
    x="Cluster",
    hue="Cluster",
    palette="viridis",
    legend=False
)

plt.title("Customer Count by Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    "Customer_Count_by_Cluster.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# In[25]:


plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=rfm,
    x="Recency",
    y="Monetary",
    hue="Cluster",
    palette="viridis",
    s=60
)

plt.title("Customer Segmentation: Recency vs Monetary")
plt.xlabel("Recency (Days)")
plt.ylabel("Monetary Value")
plt.legend(title="Customer Cluster")

plt.tight_layout()
plt.show()


# In[26]:


plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=rfm,
    x="Recency",
    y="Monetary",
    hue="Cluster",
    palette="viridis",
    s=60
)

plt.title("Customer Segmentation: Recency vs Monetary")
plt.xlabel("Recency (Days)")
plt.ylabel("Monetary Value")
plt.legend(title="Customer Cluster")

plt.tight_layout()

plt.savefig(
    "Recency_vs_Monetary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# In[27]:


plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=rfm,
    x="Frequency",
    y="Monetary",
    hue="Cluster",
    palette="viridis",
    s=60
)

plt.title("Customer Segmentation: Frequency vs Monetary")
plt.xlabel("Purchase Frequency")
plt.ylabel("Monetary Value")
plt.legend(title="Customer Cluster")

plt.tight_layout()
plt.show()


# In[28]:


plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=rfm,
    x="Frequency",
    y="Monetary",
    hue="Cluster",
    palette="viridis",
    s=60
)

plt.title("Customer Segmentation: Frequency vs Monetary")
plt.xlabel("Purchase Frequency")
plt.ylabel("Monetary Value")
plt.legend(title="Customer Cluster")

plt.tight_layout()

plt.savefig(
    "Frequency_vs_Monetary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# In[ ]:


### Customer Segmentation – Key Business Insights

1. The analysis identified 4,338 unique customers and grouped them into three segments using the K-Means clustering algorithm.

2. Cluster 0 contains 1,082 customers (24.94%). These customers have high recency and low purchase frequency, indicating a need for re-engagement campaigns.

3. Cluster 1 contains 3,230 customers (74.46%). These are regular customers who show relatively recent purchasing activity and moderate spending.

4. Cluster 2 contains 26 customers (0.60%). These customers have very high purchase frequency and monetary value, making them an important high-value segment.

### Marketing Recommendations

- Cluster 0: Offer personalized discounts and win-back campaigns.
- Cluster 1: Encourage repeat purchases through loyalty programs and product recommendations.
- Cluster 2: Provide VIP rewards, exclusive offers and premium customer support.

### Conclusion

K-Means clustering helped identify different customer purchasing behaviours using Recency, Frequency and Monetary values. These segments can help businesses develop targeted marketing strategies, improve customer retention and increase revenue.


# In[29]:


# Save final customer segmentation results

rfm.to_csv("Amruta_Task2_RFM_Results.csv")

print("RFM Results CSV saved successfully!")


# In[30]:


import os

print("File exists:", os.path.exists("Amruta_Task2_RFM_Results.csv"))


# In[31]:


plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia, marker="o")
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.grid(True)

plt.savefig("Elbow_Method.png", dpi=300, bbox_inches="tight")
plt.show()


# In[32]:


df.to_csv("Amruta_Task2_Cleaned_Dataset.csv", index=False)

print("Cleaned dataset saved successfully!")


# In[33]:


import os

print(os.path.exists("Amruta_Task2_Cleaned_Dataset.csv"))


# In[ ]:




