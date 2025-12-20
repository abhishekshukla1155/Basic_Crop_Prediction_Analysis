import pandas as pd 
import numpy as np

from sklearn.metrics import accuracy_score


crop =pd.read_csv('/Users/abhishekshukla/Documents/UNI_PROJECT/CROP_PREDICTION_ANALYSIS/ml/Crop_recommendation.csv')

crop["annual_rain"] = 1200
crop["winter_rain"] = 40
crop["pre_monsoon"] = 120
crop["monsoon"] = 900
crop["post_monsoon"] = 150

crop["annual_temp"] = 24
crop["winter_temp"] = 19
crop["pre_may_temp"] = 26
crop["monsoon_temp"] = 27
crop["post_monsoon_temp"] = 22

from sklearn.preprocessing import LabelEncoder #

le = LabelEncoder()
crop["label"] = le.fit_transform(crop["label"])

X = crop.drop("label", axis=1)
Y = crop["label"]

from sklearn.model_selection import train_test_split #

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

from sklearn.linear_model import LogisticRegression  #
from sklearn.tree import DecisionTreeClassifier #
from sklearn.svm import SVC #

from sklearn.preprocessing import StandardScaler #

scaler = StandardScaler()

from sklearn.pipeline import Pipeline

pipe_lr = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=42
        ))
    ],
    memory=None,
    verbose=False
)

pipe_svm = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("svm", SVC(
            probability=True,
            kernel="rbf",
            C=1.0,
            gamma="scale",
            random_state=42
        ))
    ],
    memory=None,
    verbose=False
)

model_dt = DecisionTreeClassifier(
    random_state=42,
    ccp_alpha=0.0
)

final_lr = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            max_iter=5000,
            solver="saga",
            random_state=42
        ))
    ],
    memory=None,
    verbose=False
)

from sklearn.ensemble import RandomForestClassifier, StackingClassifier

stack_model = StackingClassifier(
    estimators=[
        ("lr", pipe_lr),
        ("dt", model_dt),
        ("svm", pipe_svm)
    ],
    final_estimator=final_lr,
    passthrough=False
)

pipe_lr.fit(X_train, Y_train)
model_dt.fit(X_train, Y_train)
pipe_svm.fit(X_train, Y_train)
stack_model.fit(X_train, Y_train)

rf_model = RandomForestClassifier(
    random_state=42,
    min_samples_leaf=1,
    max_features="sqrt"
)
rf_model.fit(X_train, Y_train)

print("\n===== CLEAN MODEL ACCURACY COMPARISON =====")

acc_lr = accuracy_score(Y_test, pipe_lr.predict(X_test))
print(f"1. Logistic Regression Accuracy: {acc_lr}")

acc_dt = accuracy_score(Y_test, model_dt.predict(X_test))
print(f"2. Decision Tree Accuracy:       {acc_dt}")

acc_svm = accuracy_score(Y_test, pipe_svm.predict(X_test))
print(f"3. SVM Accuracy:                 {acc_svm}")

acc_stack = accuracy_score(Y_test, stack_model.predict(X_test))
print(f"4. STACKING Model Accuracy:      {acc_stack}")

acc_rf = accuracy_score(Y_test, rf_model.predict(X_test))
print(f"5. Random Forest Accuracy:       {acc_rf}")

import pickle

with open("stack_model.pkl", "wb") as f:
    pickle.dump(stack_model, f)

print("\nStacking model saved as stack_model.pkl")