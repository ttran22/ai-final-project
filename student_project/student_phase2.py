import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, Perceptron, SGDClassifier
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

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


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
    rf = RandomForest(max_depth=6,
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

print("===phase 2: feature selection: variance threshold ====")
print(f"before ({Xtr.shape[1]} features) and after ({len(kept)} features):")
print("gradient boost")
print(f"before accuracy: {gb_acc_before:.4f}, f1: {gb_f1_before:.4f}")
print(f"after accuracy: {gb_acc_after:.4f}, f1: {gb_f1_after:.4f}")
print("Random Forest")
print(f"before accuracy: {rf_acc_before:.4f}, f1: {rf_f1_before:.4f}")
print(f"after accuracy: {rf_acc_after:.4f}, f1: {rf_f1_after:.4f}")


# -------------------------
# Phase 2: feature selection: corrwith()
# -------------------------
## gradient boosting and random forest functions 
def evaluation_gb(train, test, ytr, yte):
    model = train_gb_pipeline(train, ytr)
    preds = model.predict(test)
    accuracy = accuracy_score(yte, preds)
    f1 = f1_score(yte, preds, zero_division=0)
    return accuracy, f1

def evaluation_rf(train, test, ytr, yte):
    rf = RandomForest(max_depth=6,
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
# takes the top ten
scores = Xtr.corrwith(ytr).abs()
kept = scores.sort_values(ascending=False).head(10).index.tolist()

gb_acc_after, gb_f1_after = evaluation_gb(Xtr[kept], Xte[kept], ytr, yte)
rf_acc_after, rf_f1_after = evaluation_rf(Xtr[kept], Xte[kept], ytr, yte)

print("===phase 2: feature selection: corrwith()====")
print(f"before ({Xtr.shape[1]} features) and after ({len(kept)} features):")
print("gradient boost")
print(f"before accuracy: {gb_acc_before:.4f}, f1: {gb_f1_before:.4f}")
print(f"after accuracy: {gb_acc_after:.4f}, f1: {gb_f1_after:.4f}")
print("Random Forest")
print(f"before accuracy: {rf_acc_before:.4f}, f1: {rf_f1_before:.4f}")
print(f"after accuracy: {rf_acc_after:.4f}, f1: {rf_f1_after:.4f}")


# -------------------------
# Phase 2: Stacking
# -------------------------
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

models = [
    ("gb", train_gb_pipeline(Xtr, ytr)),
    ("rf", RandomForest(max_depth=6,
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

stacking_accuracy = accuracy_score(yte, y_test_pred)
stacking_f1 = f1_score(yte, y_test_pred, zero_division=0)

print("===phase 2: stacking ====")
print(f'Accuracy of the stacking model: {stacking_accuracy:.4f}')
print(f'F1 of the stacking model: {stacking_f1:.4f}')


# -------------------------
# Phase 2: Online Learning: perceptron
# -------------------------
model = Perceptron()
batch_size = 25

perception_acc = []
perception_f1 = []
# faking the sequential data by abtchign
for batch in range(0, len(Xtr), batch_size):
    X_chunk = Xtr.iloc[batch:batch + batch_size]
    Y_chunk = ytr.iloc[batch:batch + batch_size]

    model.partial_fit(X_chunk, Y_chunk, classes=[0, 1])
    predictions = model.predict(Xte)
    perception_acc.append(accuracy_score(yte, predictions))
    perception_f1.append(f1_score(yte, predictions))

print("Online Learning: perceptron")
print("accuracy:", accuracy_score(yte, predictions))
print("f1:", f1_score(yte, predictions))

### graph for report
batches = range(1, len(perception_acc) + 1)
plt.figure(figsize=(10, 5))
plt.plot(batches, perception_acc, marker='o', label='Accuracy')
plt.plot(batches, perception_f1, marker='o', label='F1 Score')
plt.xlabel("Training Batch")
plt.ylabel("Performance")
plt.title("Online Learning: Perceptron Performance")
plt.legend()
plt.tight_layout()

# savign graph
plt.savefig("student_project/student_images/sgd.png", dpi=300)

# -------------------------
# Phase 2: Online Learning: stochastic gradient descent
# -------------------------
model = SGDClassifier(
    loss="log_loss",
    learning_rate="optimal",
    random_state=42
)

sgd_acc = []
sgd_f1 = []
# faking the sequential data by abtchign
for batch in range(0, len(Xtr), batch_size):
    X_chunk = Xtr.iloc[batch:batch + batch_size]
    Y_chunk = ytr.iloc[batch:batch + batch_size]

    model.partial_fit(X_chunk, Y_chunk, classes=[0, 1])

    predictions = model.predict(Xte)
    sgd_acc.append(accuracy_score(yte, predictions))
    sgd_f1.append(f1_score(yte, predictions))

print("Online Learning: stochastic gradient descent")
print("accuracy:", accuracy_score(yte, predictions))
print("f1:", f1_score(yte, predictions))

### graph for report
batches = range(1, len(sgd_acc) + 1)

plt.figure(figsize=(10, 5))
plt.plot(batches, sgd_acc, marker='o', label='Accuracy')
plt.plot(batches, sgd_f1, marker='o', label='F1 Score')
plt.xlabel("Training Batch")
plt.ylabel("Performance")
plt.title("Online Learning: SGD Performance")
plt.legend()
plt.tight_layout()
# savign graph
plt.savefig("student_project/student_images/sgd.png", dpi=300)