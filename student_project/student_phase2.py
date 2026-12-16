import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, f1_score
from student_project import load_data, preprocess_data, RandomForest, train_gb_pipeline

# -------------------------
# Phase 2, this is used for the implementations
# -------------------------
df = load_data(path="datasets/student-mat.csv") # the larger dataset
processed_df = preprocess_data(df)

# similar to tests in testing for phase 1
X = processed_df.drop(columns=["at_risk", "G3"], errors="ignore")
X = pd.get_dummies(X)  # converts any text columns to 0/1
y = processed_df["at_risk"]

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# -------------------------
# Phase 2: feature selection
# -------------------------
## gradient boosting and random forest functions 
def evaluation_gb(train, test, ytr, yte):
    model = train_gb_pipeline(train, ytr)
    preds = model.predict(test)
    accuracy = accuracy_score(yte, preds)
    f1 = f1_score(yte, preds, zero_division=0)
    return accuracy, f1

def evaluation_rf(train, test, ytr, yte):
    rf = RandomForest(n_estimators=50, max_depth=6,
                      sample_size=len(train), random_state=42)
    rf.fit(train.values, ytr.values)
    preds = rf.predict(test.values)
    accuracy = accuracy_score(yte, preds)
    f1 = f1_score(yte, preds, zero_division=0)
    return accuracy, f1

##### feature seleciton comparisons
# before feature selection 
gb_acc_before, gb_f1_before = evaluation_gb(Xtr, Xte, ytr, yte)
rf_acc_before, rf_f1_before = evaluation_rf(Xtr, Xte, ytr, yte)

# after feature selection
# variance threshold onyl removes columns 
# that aren't as useful for identifying at-risk studnets
binary = [c for c in Xtr.columns if Xtr[c].nunique() <= 2]
numeric = [c for c in Xtr.columns if c not in binary]

fs = VarianceThreshold(threshold=0.8 * (1 - 0.8))
fs.fit(Xtr[binary])
kept = numeric + list(fs.get_feature_names_out())

gb_acc_after, gb_f1_after = evaluation_gb(Xtr[kept], Xte[kept], ytr, yte)
rf_acc_after, rf_f1_after = evaluation_rf(Xtr[kept], Xte[kept], ytr, yte)

print("===phase 2: feature selection====")
print(f"before ({Xtr.shape[1]} features):")
print("gradient boost")
print(f"accuracy: {gb_acc_before:.4f}, f1: {gb_f1_before:.4f}")
print("random forest")
print(f"accuracy: {rf_acc_before:.4f}, f1: {rf_f1_before:.4f}")

print(f"After ({len(kept)} features):")
print("gradient boost")
print(f"accuracy: {gb_acc_after:.4f}, f1: {gb_f1_after:.4f}")
print("random forest")
print(f"accuracy: {rf_acc_after:.4f}, f1: {rf_f1_after:.4f}")


# -------------------------
# Phase 2: Stacking
# -------------------------

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

models = [
    ("gb", train_gb_pipeline(Xtr, ytr)),
    ("rf", RandomForest(n_estimators=50, max_depth=6,
                      sample_size=len(ytr), random_state=42))
]

# create and train stacker
stack = StackingClassifier(
    estimators=models,
    final_estimator=LogisticRegression(random_state=42),
)
stack.fit(Xtr, ytr)

# make predictinos
y_train_pred = stack.predict(Xtr)
y_test_pred = stack.predict(Xte)

accuracy = accuracy_score(yte, y_test_pred)
f1 = f1_score(yte, y_test_pred, zero_division=0)

print("===phase 2: stacking ====")
print(f'Accuracy of the stacking model: {accuracy:.2f}')
print(f'F1 of the stacking model: {f1:.2f}')


# -------------------------
# Phase 2: Online Learning
# -------------------------


