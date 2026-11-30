"""Decision Tree that predicts whether serial or parallel hashing will be faster.

The model only uses facts known BEFORE running (workload size and process
count). Measured times are used to create the correct answers (labels) for
training, never as model inputs.

Run from the project folder:  python ai_prediction.py
"""

from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

from benchmark import DATASET_PATH, machine_info

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "performance_model.pkl"

FEATURES = ["operations", "rounds", "processes", "total_work"]
CLASSES = ["Parallel", "Serial"]
FEATURE_NAMES = {
    "operations": "number of passwords",
    "rounds": "SHA-256 rounds",
    "processes": "process count",
    "total_work": "total SHA-256 computations",
}


def add_features(data):
    data = data.copy()
    data["total_work"] = data["operations"] * data["rounds"]
    return data


def load_dataset(path=DATASET_PATH):
    if not Path(path).exists():
        raise FileNotFoundError("No benchmark data yet. Run the benchmark first.")
    return add_features(pd.read_csv(path))


def new_tree():
    return DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, random_state=42)


def train_model(dataset_path=DATASET_PATH, model_path=MODEL_PATH):
    """Train on 75% of the configurations and evaluate on the other 25%."""
    data = load_dataset(dataset_path)
    counts = data["better"].value_counts()
    if len(counts) < 2 or counts.min() < 4:
        raise ValueError(
            "The benchmark needs at least 4 'Serial' and 4 'Parallel' results to "
            f"train. Found: {counts.to_dict()}. Run the full benchmark on a "
            "computer with 2 or more processors."
        )

    train, test = train_test_split(
        data, test_size=0.25, random_state=42, stratify=data["better"])
    model = new_tree().fit(train[FEATURES], train["better"])
    predictions = model.predict(test[FEATURES])

    # Baseline: always answer with the most common training label.
    majority = train["better"].mode()[0]
    folds = StratifiedKFold(
        n_splits=min(5, int(counts.min())), shuffle=True, random_state=42)
    cv_scores = cross_val_score(new_tree(), data[FEATURES], data["better"], cv=folds)

    # Which machine produced the data (may differ from the one training now).
    data_machine = {
        key: data[key].iloc[0].item() if hasattr(data[key].iloc[0], "item")
        else data[key].iloc[0]
        for key in ("cpu_count", "os") if key in data
    }

    bundle = {
        "model": model,
        "sklearn_version": sklearn.__version__,
        "machine": data_machine,
        "train_size": len(train),
        "test_size": len(test),
        "accuracy": accuracy_score(test["better"], predictions),
        "baseline_accuracy": float((test["better"] == majority).mean()),
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "confusion_matrix": confusion_matrix(
            test["better"], predictions, labels=CLASSES).tolist(),
        "ranges": {f: (int(data[f].min()), int(data[f].max())) for f in FEATURES},
        "importances": dict(zip(FEATURES, model.feature_importances_.tolist())),
    }
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle


def load_model(model_path=MODEL_PATH, dataset_path=DATASET_PATH):
    """Load the saved model; retrain if it is missing or from another version.

    Only load model files that you created yourself: pickle files can run code.
    """
    try:
        bundle = joblib.load(model_path)
        if bundle["sklearn_version"] == sklearn.__version__:
            return bundle
    except Exception:  # missing, damaged or incompatible file
        pass
    return train_model(dataset_path, model_path)


def machine_matches(bundle):
    current = machine_info()
    return all(current.get(k) == v for k, v in bundle["machine"].items())


def decision_path(model, row):
    """The rules the tree followed to reach its answer."""
    tree = model.tree_
    node_ids = model.decision_path(row).indices
    rules = []
    for node in node_ids:
        if tree.children_left[node] == -1:  # leaf
            continue
        feature = FEATURES[tree.feature[node]]
        value = row.iloc[0][feature]
        sign = "<=" if value <= tree.threshold[node] else ">"
        rules.append(f"{FEATURE_NAMES[feature]} = {value:,} {sign} "
                     f"{tree.threshold[node]:,.1f}")
    leaf = node_ids[-1]
    return rules, int(tree.n_node_samples[leaf])


def predict(bundle, operations, rounds, processes):
    """Recommend an execution mode and explain why."""
    model = bundle["model"]
    row = add_features(pd.DataFrame(
        [{"operations": operations, "rounds": rounds, "processes": processes}]
    ))[FEATURES]
    label = str(model.predict(row)[0])
    probabilities = dict(zip(model.classes_, model.predict_proba(row)[0]))
    rules, leaf_samples = decision_path(model, row)
    work = operations * rounds

    if label == "Parallel":
        explanation = (
            f"Parallel execution is likely to be faster for this workload "
            f"({work:,} SHA-256 computations on {processes} processes). The work "
            "is large enough that sharing it saves more time than it costs to "
            "start processes and move data between them. For much smaller "
            "workloads, serial execution is usually better.")
    else:
        explanation = (
            f"Serial execution is likely to be faster for this workload "
            f"({work:,} SHA-256 computations). Starting {processes} processes and "
            "moving data between them would probably cost more time than the "
            "parallel work saves. Larger workloads can favour parallel execution.")

    warnings = []
    outside = [
        FEATURE_NAMES[f] for f in FEATURES
        if not bundle["ranges"][f][0] <= row.iloc[0][f] <= bundle["ranges"][f][1]
    ]
    if outside:
        warnings.append(
            "Outside the benchmarked range for " + ", ".join(outside)
            + ". Treat this prediction with caution.")
    if not machine_matches(bundle):
        warnings.append(
            "The training data came from a different computer "
            f"({bundle['machine']}). Run the benchmark here and retrain.")

    return {
        "prediction": label,
        "confidence": float(probabilities[label]),
        "leaf_samples": leaf_samples,
        "rules": rules,
        "explanation": explanation,
        "warnings": warnings,
    }


def main():
    bundle = train_model()
    print(f"Training rows: {bundle['train_size']}   Test rows: {bundle['test_size']}")
    print(f"Test accuracy:     {bundle['accuracy']:.1%}")
    print(f"Baseline accuracy: {bundle['baseline_accuracy']:.1%}")
    print(f"Cross-validation:  {bundle['cv_mean']:.1%} +/- {bundle['cv_std']:.1%}")
    print(f"Confusion matrix (rows = actual, columns = predicted) {CLASSES}:")
    for name, values in zip(CLASSES, bundle["confusion_matrix"]):
        print(f"  {name:<9}{values}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
