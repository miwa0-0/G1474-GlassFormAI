import xgboost as xgb
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np

# Load a sample dataset
data = pd.read_csv("/content/dataset_01.csv")

# Prepare features and labels
# We drop 'gfa' (target), 'Unnamed: 0' (index), and 'Composition' (text formulas)
X= data.drop(columns=['gfa', 'Unnamed: 0', 'Composition'], axis=1)
y = data['gfa']

# Split the updated data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


xgb_classifier = xgb.XGBClassifier(
    objective='multi:softmax',  # Specify the multi-class classification task
    num_class=2,                # Number of classes (3 in the case of Iris)
    max_depth=5,                # Maximum depth of the trees
    learning_rate=0.3,          # Learning rate for the model
    n_estimators=150,            # Number of boosting rounds (iterations)
    random_state=42             # Set random state for reproducibility
)

# Initialize and train the model
xgb_classifier.fit(X_train, y_train)

# Predict and evaluate
y_pred = xgb_classifier.predict(X_test)
print(f"#Accuracy: {accuracy_score(y_test, y_pred)} n_estimators={xgb_classifier.get_params()['n_estimators']}")
