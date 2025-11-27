import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

#Loading Data
bcancer = load_breast_cancer()

df = pd.DataFrame(bcancer.data, columns=bcancer.feature_names)
df["target"] = bcancer.target

print("Columns in the DataFrame:")
print(df.columns)
print()

print("First 3 rows:")
print(df.head(3))
print()

# Features and labels
X = df[bcancer.feature_names]
y = df["target"]  # same as bcancer.target, but clearer

#Testing and training split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("X_train shape:", X_train.shape)
print("X_test shape: ", X_test.shape)
print()

#Building model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=500, random_state=42)
)

model.fit(X_train, y_train)

#Predicting training and testing accuracy
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"Train accuracy: {train_acc:.3f}")
print(f"Test accuracy:  {test_acc:.3f}")
print()

#Printing Classification
print("Classification report (test set):")
print(classification_report(y_test, y_test_pred, target_names=bcancer.target_names))

#Plotting Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=bcancer.target_names)
disp.plot()
plt.title("Confusion Matrix (Test Set)")
plt.tight_layout()
plt.show()
