# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.

    if path is not None:
        paths = [Path(path)]
    else:
        # get the file to exist
        paths = [
            Path("datasets/student-mat-mini.csv"),
            Path("datasets/student-mat.csv"),
        ]

    for fbPath in paths:
        if fbPath.exists():
            return pd.read_csv(fbPath, sep=None, engine='python')
    
    raise FileNotFoundError(
        "No dataset found. Looked for:\n" + "\n".join(map(str, paths))
    )


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    # load data
    df = load_data()
    
    # get the needed values
    g3_values = []
    g3_values = df["G3"].to_list()
    mean_g3 = (sum(g3_values)/len(g3_values))

    # absences 
    absences = []
    absences = df["absences"].to_list()
    sorted(absences)
    median_idx = (len(absences)) // 2
    median_absence = absences[median_idx]

    return {
        "mean_G3": mean_g3,
        "median_absences" : median_absence
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.copy() # safe
    df["at_risk"] = (df['G3'] < 10).astype(int)
    df = df.drop(columns=["G1","G2","G3"])

    # categorical -- so no object types remmain
    cat_col = df.select_dtypes(include=["object", "string", "category"]).columns
    # one hot 
    df =  pd.get_dummies(df, columns=cat_col, dtype=int)

    # impute missing values - check if empty then replace
    df = df.replace("", np.nan)

    # scaling numeric values -- find a way to scale everything down
    num_col = df.select_dtypes(include="number").columns

    col_min = df[num_col].min()
    col_max = df[num_col].max()
    # this is the new 0 and 1 
    col_range = (col_max - col_min).replace(0,1)

    # numbers will be distributed
    col_range = col_range.replace(0, 1)
    df[num_col] = (df[num_col] - col_min) / col_range
    processed_df = df.select_dtypes(include="number")
    return processed_df


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    transformer = [('num', SimpleImputer(strategy='median'), X_train.columns.tolist())]
    preprocessor = ColumnTransformer(transformers=transformer)
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42)
        )])
    
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        self.tree = self.build_tree(X_arr, y_arr, 0)
        return self

    # helper function to build the decision tree
    def build_tree(self, X, y, curr_depth):
        # knowing when to stop
        if (self.max_depth is not None and curr_depth >= self.max_depth) or (len(set(y)) == 1):
            # returns the majority 
            return Counter(y).most_common(1)[0][0]
       
        # finding the split
        feature, threshold = self.split(X,y)
        if feature is None:
            #returns the majority 
            return Counter(y).most_common(1)[0][0]


        # split the data based on threshlod
        # build the left and right trees
        left_idx = X[:, feature] <= threshold
        right_idx = X[:, feature] > threshold

        # no splitting if either branch is empty
        if not left_idx.any() or not right_idx.any():
            return Counter(y).most_common(1)[0][0]
        return {
            "feature": feature,
            "threshold": threshold,
            "left": self.build_tree(X[left_idx], y[left_idx], curr_depth + 1),
            "right": self.build_tree(X[right_idx], y[right_idx], curr_depth + 1)
        }

    def calc_gini_impurity(self, y):
        """
        1 - sum of probabilities squared
        """
        if len(y) == 0:
            return 0.0
        counts = np.array(list(Counter(y).values()))
        probability = counts / len(y)
        return (1 - np.sum(probability**2))

    
    def split(self, X, y):
        best_feature, best_threshold = None, None
        best_gini = float("inf")
        # build the left and right trees

        for feature in range(X.shape[1]):
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_idx = X[:, feature] <= threshold
                right_idx = X[:, feature] > threshold

                left = self.calc_gini_impurity(y[left_idx])
                right = self.calc_gini_impurity(y[right_idx])

                weighted_gini = (
                    ((np.sum(left_idx)/len(y)) * left) + ((np.sum(right_idx)/len(y)) * right)
                )

                # pick the lower gini score to split
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature, best_threshold = feature, threshold
        return best_feature, best_threshold

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        predictions = []

        for row in X: # goes over and traverses aech row 
            node = self.tree 
            while isinstance(node, dict): # at decision
                if row[node["feature"]] <= node["threshold"]: # compare to the threadhold
                    node = node["left"]
                else:
                    node = node["right"]
            predictions.append(node)
        return predictions


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    # phase 1
    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        self.trees = []
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        features = len(X)
        sample = self.sample_size
        random_num = np.random.default_rng(self.random_state)

        for _ in range(self.n_estimators):
            # for each dataset we run a decision tree on it 
            # sampling with replacement
            indices = random_num.choice(features, sample, replace=True)
            X_sample, y_sample = X_arr[indices], y_arr[indices]
            # each subset trains a separate tree
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X_sample, y_sample)

            # store it 
            self.trees.append(tree)
        return self

    def predict(self, X):

        """Student: implement majority-vote across self.trees"""
        predictions = []
        X = np.asarray(X) # sklearn (e.g. stacking) may pass a DataFrame
        for row in X:
            tree_predictions = []
            for tree in self.trees:
                # going through on decision tree
                prediction = tree.predict([row])[0]
                tree_predictions.append(prediction)
            # majority as output
            majority = Counter(tree_predictions).most_common(1)[0][0]
            predictions.append(majority)
        return np.array(predictions)  # array (not list) so sklearn stacking works

    ## for stacking in phase 2 ##
    def get_params(self, deep=True):
        return {
        "n_estimators": self.n_estimators,
        "max_depth": self.max_depth,
        "sample_size": self.sample_size,
        "random_state": self.random_state,
    }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self