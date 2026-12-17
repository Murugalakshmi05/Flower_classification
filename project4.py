# IRIS FLOWER CLASSIFICATION

# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Step 2: Load Iris Dataset
iris = load_iris()

X = iris.data
y = iris.target

print("Iris Flower Classification")
print("--------------------------")

df = pd.DataFrame(X, columns=iris.feature_names)
df["Target"] = y

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nFlower Names:")
print(iris.target_names)

# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Step 4: Create Three Models
models = {
    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Step 5: Train and Evaluate Models
results = {}

for name, model in models.items():

    print("\n==============================")
    print(name)
    print("==============================")

    # Train Model
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = accuracy

    print("Accuracy:", round(accuracy * 100, 2), "%")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    # Classification Report
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=iris.target_names,
            zero_division=0
        )
    )

    # Confusion Matrix Visualization
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names
    )

    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.show()

# Step 6: Compare Model Accuracy
print("\n===== MODEL COMPARISON =====")

for name, accuracy in results.items():
    print(name, ":", round(accuracy * 100, 2), "%")

# Step 7: Find Best Model
best_model = max(results, key=results.get)

print("\nBest Performing Model:", best_model)
print("Best Accuracy:", round(results[best_model] * 100, 2), "%")

# Step 8: Accuracy Comparison Graph
plt.figure(figsize=(8, 5))

plt.bar(
    results.keys(),
    [value * 100 for value in results.values()]
)

plt.title("Iris Classification - Model Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)

plt.tight_layout()
plt.show()