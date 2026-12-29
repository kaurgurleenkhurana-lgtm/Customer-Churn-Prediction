
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# STEP 1: Load cleaned dataset
data = pd.read_csv("data/cleaned_customer_churn.csv")

# STEP 2: Separate features and target
X = data.drop("Churn", axis=1)
y = data["Churn"].map({"Yes": 1, "No": 0})

# STEP 3: Identify categorical and numerical columns
categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include="number"
).columns.tolist()

print("Categorical columns:", categorical_columns)
print("Numerical columns:", numerical_columns)

# STEP 4: Create preprocessing system
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numerical_columns),
    ("cat", categorical_transformer, categorical_columns)
])

# STEP 5: Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# STEP 6: Decision Tree Pipeline
dt_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

dt_parameters = {
    "classifier__max_depth": [3, 5, 8],
    "classifier__min_samples_split": [2, 10],
    "classifier__class_weight": [None, "balanced"]
}

dt_search = GridSearchCV(
    dt_pipeline,
    dt_parameters,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

print("\nTraining Decision Tree...")
dt_search.fit(X_train, y_train)

print("Best Decision Tree parameters:", dt_search.best_params_)
print("Decision Tree CV F1:", dt_search.best_score_)

# STEP 7: Gradient Boosting Pipeline
gb_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", GradientBoostingClassifier(random_state=42))
])

gb_parameters = {
    "classifier__n_estimators": [100, 150],
    "classifier__learning_rate": [0.05, 0.1],
    "classifier__max_depth": [2, 3]
}

gb_search = GridSearchCV(
    gb_pipeline,
    gb_parameters,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

print("\nTraining Gradient Boosting...")
gb_search.fit(X_train, y_train)

print("Best Gradient Boosting parameters:", gb_search.best_params_)
print("Gradient Boosting CV F1:", gb_search.best_score_)

# STEP 8: Compare models
models = {
    "Decision Tree": dt_search.best_estimator_,
    "Gradient Boosting": gb_search.best_estimator_
}

best_name, best_model = max(
    [
        ("Decision Tree", dt_search.best_estimator_),
        ("Gradient Boosting", gb_search.best_estimator_)
    ],
    key=lambda item: (
        dt_search.best_score_
        if item[0] == "Decision Tree"
        else gb_search.best_score_
    )
)

print("\nBEST MODEL:", best_name)

# STEP 9: Evaluate both models on unseen test data
for name, model in models.items():

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\n==============================")
    print(name)
    print("==============================")

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions, zero_division=0))
    print("Recall:", recall_score(y_test, predictions, zero_division=0))
    print("F1 Score:", f1_score(y_test, predictions, zero_division=0))
    print("ROC-AUC:", roc_auc_score(y_test, probabilities))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# Create models folder if it doesn't exist
os.makedirs("models", exist_ok=True)

# Save the selected model
joblib.dump(best_model, "models/best_model.pkl")

print("\nBest model saved successfully!")