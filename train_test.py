from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from load_data import load_raw_train
from encode_data import preprocess_and_encode
from model_saver import save_artifact


def train_logistic_regression():
    """
    Training pipeline for the Logistic Regression baseline model.

    Pipeline:
        1. Load NSL-KDD training data.
        2. Stratified 80/20 train-test split.
        3. Fit StandardScaler on training set only (prevents data leakage).
        4. Train Logistic Regression on scaled training data.
        5. Evaluate on held-out test set.
        6. Save model and scaler to models/.

    Why StandardScaler?
        Logistic Regression uses gradient-based optimization. Features on
        very different scales (e.g. src_bytes: 0–1e9 vs serror_rate: 0–1)
        cause slow convergence and biased coefficients. Scaling fixes this.
    """
    print("=" * 50)
    print("  Logistic Regression Training Pipeline")
    print("=" * 50)

    # ── 1. Load data ──────────────────────────────────────
    print("\n[1/4] Loading dataset...")
    X, y = preprocess_and_encode(load_raw_train())
    print(f"      Samples: {X.shape[0]}  |  Features: {X.shape[1]}")

    # ── 2. Split ──────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

    # ── 3. Scale ──────────────────────────────────────────
    print("\n[2/4] Fitting StandardScaler on training data...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)   # transform only — no fit

    # ── 4. Train ──────────────────────────────────────────
    print("\n[3/4] Training Logistic Regression...")
    model = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        class_weight="balanced"  # handles class imbalance
    )
    model.fit(X_train_scaled, y_train)

    # ── 5. Evaluate ───────────────────────────────────────
    print("\n[4/4] Evaluation on test set:")
    y_pred = model.predict(X_test_scaled)
    print(f"\n      Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
    print(classification_report(y_test, y_pred,
                                target_names=["Normal", "Attack"]))

    # ── 6. Save ───────────────────────────────────────────
    save_artifact(model,  "logistic_model.pkl")
    save_artifact(scaler, "scaler.pkl")

    print("\n" + "=" * 50)
    print("  Training complete.")
    print("=" * 50)

    return model, scaler


if __name__ == "__main__":
    train_logistic_regression()
