import pandas as pd

data = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Convert blank spaces into missing values
data["TotalCharges"] = data["TotalCharges"].str.strip()

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"],
    errors="coerce"
)

# Find rows with missing TotalCharges
missing_rows = data[data["TotalCharges"].isnull()]

print("Missing TotalCharges Records:")
print(missing_rows[["tenure", "TotalCharges"]])

print("\nNumber of missing values:")
print(data["TotalCharges"].isnull().sum())

# Check whether missing records have zero tenure
print("Tenure values of missing records:")
print(missing_rows["tenure"].value_counts())

# Fill missing TotalCharges with 0
data["TotalCharges"] = data["TotalCharges"].fillna(0)

print("\nMissing values after cleaning:")
print(data.isnull().sum())

data = data.drop("customerID", axis=1)

print(data.columns)

# Separate target variable
y = data["Churn"].map({
    "Yes": 1,
    "No": 0
})

# Separate input features
X = data.drop("Churn", axis=1)

# Apply One-Hot Encoding
X = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)

print("\nEncoded Dataset:")
print(X.head())

print("\nNumber of features after encoding:")
print(X.shape)

# Save cleaned dataset
data.to_csv("data/cleaned_customer_churn.csv", index=False)

print("\nCleaned dataset saved successfully!")