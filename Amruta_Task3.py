#!/usr/bin/env python
# coding: utf-8

# In[6]:


import os

for root, folders, files in os.walk(r"C:\Users\ammu\Downloads"):
    for file in files:
        if file == "Amruta_Task3_Dataset.data":
            print(os.path.join(root, file))


# In[7]:


import pandas as pd
import numpy as np

file_path = r"C:\Users\ammu\Downloads\Amruta_Task3\Amruta_Task3_Dataset.data"

df = pd.read_csv(
    file_path,
    header=None,
    skipinitialspace=True,
    na_values="?"
)

print("Dataset Shape:", df.shape)
df.head()


# In[8]:


df.columns = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income"
]

print("Column Names:")
print(df.columns.tolist())

df.head()


# In[9]:


print("Dataset Information:")
df.info()


# In[10]:


missing_values = df.isnull().sum()

missing_report = pd.DataFrame({
    "Missing Values": missing_values,
    "Missing Percentage": (missing_values / len(df)) * 100
})

print(missing_report)


# In[11]:


for column in ["workclass", "occupation", "native_country"]:
    df[column] = df[column].fillna(df[column].mode()[0])

print("Missing values after cleaning:")
print(df.isnull().sum())


# In[12]:


duplicate_count = df.duplicated().sum()

print("Total Duplicate Records:", duplicate_count)


# In[13]:


print("Rows before removing duplicates:", len(df))

df = df.drop_duplicates()

print("Rows after removing duplicates:", len(df))

print("Duplicates remaining:", df.duplicated().sum())


# In[14]:


categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:
    print("\n", column)
    print(df[column].unique()[:20])


# In[15]:


for column in categorical_columns:
    df[column] = df[column].str.strip()

print("Text standardization completed.")

for column in categorical_columns:
    print(column, ":", df[column].str.contains(r"^\s|\s$", regex=True).sum())


# In[16]:


numerical_columns = df.select_dtypes(include=np.number).columns

outlier_report = []

for column in numerical_columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    outlier_report.append({
        "Column": column,
        "Outlier Count": len(outliers),
        "Lower Limit": lower_limit,
        "Upper Limit": upper_limit
    })

outlier_df = pd.DataFrame(outlier_report)
print(outlier_df)


# In[17]:


print("Data Types Before Conversion:")
print(df.dtypes)


# In[18]:


# Convert numerical columns
numerical_columns = [
    "age", "fnlwgt", "education_num",
    "capital_gain", "capital_loss", "hours_per_week"
]

for column in numerical_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Convert categorical columns
categorical_columns = [
    "workclass", "education", "marital_status",
    "occupation", "relationship", "race",
    "sex", "native_country", "income"
]

for column in categorical_columns:
    df[column] = df[column].astype("category")

print("Updated Data Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum().sum())


# In[19]:


cleaning_summary = pd.DataFrame({
    "Metric": [
        "Total Rows",
        "Total Columns",
        "Missing Values",
        "Duplicate Records"
    ],
    "Before Cleaning": [
        32561,
        15,
        4262,
        24
    ],
    "After Cleaning": [
        len(df),
        df.shape[1],
        df.isnull().sum().sum(),
        df.duplicated().sum()
    ]
})

print(cleaning_summary)


# In[20]:


output_file = "Amruta_Task3_Cleaned_Dataset.csv"

df.to_csv(output_file, index=False)

print("Cleaned dataset saved successfully!")
print("File name:", output_file)


# In[21]:


import os

print("File exists:", os.path.exists(output_file))
print("File size:", round(os.path.getsize(output_file) / 1024, 2), "KB")


# In[22]:


import os

print("Current folder:", os.getcwd())
print("\nCSV file location:")

print(os.path.abspath("Amruta_Task3_Cleaned_Dataset.csv"))


# In[23]:


import os
print(os.getcwd())


# In[ ]:




