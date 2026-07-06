import pandas as pd

# Read the dataset
df = pd.read_csv("data/UpdatedResumeDataSet.csv")

print("===== First 5 Rows =====")
print(df.head())

print("\n===== Shape =====")
print(df.shape)

print("\n===== Columns =====")
print(df.columns)

print("\n===== Data Types =====")
print(df.dtypes)

print("\n===== Missing Values =====")
print(df.isnull().sum())

print("\n===== Duplicate Rows =====")
print(df.duplicated().sum())

print("\n===== First Resume =====")
print(df["Resume_str"][0])

print("\n===== First Category =====")
print(df["Category"][0])

print(df.shape)

print("\n===== All Job Categories =====")
print(df["Category"].unique())

print(df["Category"].nunique())

print(df["Category"].value_counts())