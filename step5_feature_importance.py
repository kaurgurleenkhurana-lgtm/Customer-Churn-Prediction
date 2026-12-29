
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load saved model
model = joblib.load("models/best_model.pkl")

# Extract preprocessing and classifier
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Get feature names
feature_names = preprocessor.get_feature_names_out()

# Get importance scores
importance = classifier.feature_importances_

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort features
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Select top 15 features
top_features = importance_df.head(15)

print("\nTOP 15 IMPORTANT FEATURES")
print(top_features.to_string(index=False))

# Plot graph
plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Customer Features")
plt.title("Customer Churn - Feature Importance")

plt.gca().invert_yaxis()
plt.tight_layout()

# Save graph
plt.savefig("models/feature_importance.png", dpi=300)

plt.show()

print("\nFeature importance graph saved successfully!")
