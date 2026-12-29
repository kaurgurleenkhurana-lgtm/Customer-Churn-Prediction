
import pandas as pd

# Step 1: Load the dataset
data = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Step 2: Display first five rows
print("\n FIRST FIVE CUSTOMERS")
print(data.head())

# Step 3: Check number of rows and columns
print("\n DATASET SHAPE")
print(data.shape)

# Step 4: Display column names
print("\n COLUMN NAMES")
print(data.columns)

# Step 5: Check dataset information
print("\n DATASET INFORMATION")
data.info()

# Step 6: Check missing values
print("\n MISSING VALUES")
print(data.isnull().sum())
