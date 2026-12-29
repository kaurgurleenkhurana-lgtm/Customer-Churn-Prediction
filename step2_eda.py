
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# 1. Basic information
print("\nDATASET SHAPE")
print(data.shape)

print("\nDATASET INFORMATION")
data.info()

# 2. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(data.describe())

# 3. Missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# 4. Blank values in TotalCharges
print("\nBLANK TOTAL CHARGES")
print((data["TotalCharges"].astype(str).str.strip() == "").sum())

# 5. Duplicate records
print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())

# 6. Churn distribution
print("\nCUSTOMER CHURN COUNT")
print(data["Churn"].value_counts())

print("\nCUSTOMER CHURN PERCENTAGE")
print(data["Churn"].value_counts(normalize=True) * 100)

# Graph 1: Churn distribution
sns.countplot(data=data, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

# Graph 2: Contract vs Churn
sns.countplot(data=data, x="Contract", hue="Churn")
plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# Graph 3: Monthly Charges vs Churn
sns.boxplot(data=data, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.tight_layout()
plt.show()
