import joblib
import numpy as np
import warnings
import os

warnings.filterwarnings("ignore", category=UserWarning)

# The 38 numeric features in the exact order used during training.
# Must stay in sync with encode_data.py → NUMERIC_FEATURES.
FEATURE_NAMES = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate"
]


class IDSPredictor:
    """
    Inference engine for the Network Intrusion Detection System.

    Both models share the same 38-feature input vector built from
    the feature list defined in encode_data.py.

    Logistic Regression receives the StandardScaler-normalized version.
    XGBoost receives raw feature values directly (no scaling needed).

    Fix over v1:
        v1 mapped only 7 features to hardcoded indices, leaving 31
        features as zero. This caused the scaler to receive a vector
        far outside its fitted distribution, making Logistic Regression
        predict NORMAL for every input regardless of the scenario.

        v2 builds the full ordered 38-feature vector, so both models
        receive input consistent with their training distribution.
        Missing features default to 0.0 (idle/baseline network state).
    """

    def __init__(self, model_path: str = "models/"):
        print("Initializing Inference Engine...")
        self.xgb_model = joblib.load(os.path.join(model_path, "xgboost_model.pkl"))
        self.lr_model  = joblib.load(os.path.join(model_path, "logistic_model.pkl"))
        self.scaler    = joblib.load(os.path.join(model_path, "scaler.pkl"))
        print("Models and scaler loaded.\n")

    def _build_vector(self, data_dict: dict) -> np.ndarray:
        """
        Converts a feature dictionary into a full 38-feature vector.

        Any feature not provided defaults to 0.0, which represents
        the baseline/idle state for most NSL-KDD numeric features.

        Returns:
            np.ndarray of shape (1, 38)
        """
        vector = {f: 0.0 for f in FEATURE_NAMES}
        for key, val in data_dict.items():
            if key in vector:
                vector[key] = float(val)
        return np.array([list(vector.values())])

    def predict(self, data_dict: dict) -> dict:
        """
        Classifies a network traffic sample using both models.

        Args:
            data_dict: dict of feature_name → value pairs.
                       Only features relevant to the scenario are needed;
                       the rest default to 0.0 automatically.

        Returns:
            dict with model names as keys, each containing:
                'label'      : 'ATTACK' or 'NORMAL'
                'confidence' : float between 0 and 1
        """
        raw    = self._build_vector(data_dict)
        scaled = self.scaler.transform(raw)

        lr_prob  = self.lr_model.predict_proba(scaled)[0][1]
        xgb_prob = self.xgb_model.predict_proba(raw)[0][1]

        return {
            "Logistic Regression": {
                "label"     : "ATTACK" if lr_prob  > 0.5 else "NORMAL",
                "confidence": lr_prob
            },
            "XGBoost": {
                "label"     : "ATTACK" if xgb_prob > 0.5 else "NORMAL",
                "confidence": xgb_prob
            }
        }


def display(scenario: str, results: dict):
    print(f"\n{'─'*56}")
    print(f"  Scenario : {scenario}")
    print(f"{'─'*56}")
    print(f"  {'Model':<24}  {'Detection':<8}  Confidence")
    print(f"  {'-'*48}")
    for model, res in results.items():
        bar = "█" * int(res["confidence"] * 20)
        print(f"  {model:<24}  {res['label']:<8}  "
              f"{res['confidence']*100:5.1f}%  {bar}")


if __name__ == "__main__":
    ids = IDSPredictor()

    # ── Attack scenarios ──────────────────────────────────────────────────────
    # Feature values are derived from real NSL-KDD sample distributions.
    # Reference: Tavallaee et al. (2009), "A Detailed Analysis of the KDD CUP
    # 99 Data Set", Proceedings of the IEEE Symposium on Computational
    # Intelligence for Security and Defense Applications.

    scenarios = {

        # neptune: SYN flood — max count, 100% SYN error rate, no bytes returned
        "DoS — Neptune SYN Flood": {
            "duration": 0, "src_bytes": 0, "dst_bytes": 0,
            "count": 511, "srv_count": 511,
            "serror_rate": 1.0, "srv_serror_rate": 1.0,
            "rerror_rate": 0.0, "same_srv_rate": 1.0,
            "dst_host_count": 255, "dst_host_srv_count": 255,
            "dst_host_same_srv_rate": 1.0,
            "dst_host_serror_rate": 1.0, "dst_host_srv_serror_rate": 1.0,
            "logged_in": 0
        },

        # portsweep: probes many hosts on a single port
        "Probe — Port Sweep": {
            "duration": 0, "src_bytes": 0, "dst_bytes": 0,
            "count": 1, "srv_count": 1,
            "serror_rate": 0.0, "rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0,
            "srv_diff_host_rate": 1.0,
            "dst_host_count": 255, "dst_host_srv_count": 1,
            "dst_host_same_srv_rate": 0.0,
            "dst_host_diff_srv_rate": 0.01,
            "dst_host_same_src_port_rate": 0.0,
            "logged_in": 0
        },

        # guess_passwd: repeated failed login attempts
        "R2L — Brute Force / Guess Password": {
            "duration": 2, "src_bytes": 240, "dst_bytes": 420,
            "num_failed_logins": 5,
            "count": 6, "srv_count": 6,
            "serror_rate": 0.0, "rerror_rate": 0.17,
            "same_srv_rate": 1.0,
            "dst_host_count": 18, "dst_host_srv_count": 18,
            "dst_host_same_srv_rate": 1.0,
            "dst_host_rerror_rate": 0.17,
            "logged_in": 0
        },

        # rootkit: privilege escalation — root shell obtained
        "U2R — Rootkit / Privilege Escalation": {
            "duration": 1, "src_bytes": 491, "dst_bytes": 2420,
            "hot": 2, "num_compromised": 1, "root_shell": 1,
            "num_root": 1, "num_file_creations": 1,
            "count": 1, "srv_count": 1,
            "serror_rate": 0.0, "rerror_rate": 0.0,
            "same_srv_rate": 1.0,
            "dst_host_count": 1, "dst_host_srv_count": 1,
            "dst_host_same_srv_rate": 1.0,
            "logged_in": 1
        },

        # ftp_write: unauthorized file creation over FTP
        "R2L — FTP Data Exfiltration": {
            "duration": 1, "src_bytes": 105, "dst_bytes": 146,
            "hot": 1, "logged_in": 1,
            "num_file_creations": 1,
            "count": 1, "srv_count": 1,
            "serror_rate": 0.0, "rerror_rate": 0.0,
            "same_srv_rate": 1.0,
            "dst_host_count": 1, "dst_host_srv_count": 1,
            "dst_host_same_srv_rate": 1.0,
        },

        # normal http: typical web browsing session
        "Normal — HTTP Session": {
            "duration": 0, "src_bytes": 232, "dst_bytes": 8153,
            "logged_in": 1, "count": 5, "srv_count": 5,
            "serror_rate": 0.0, "rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0,
            "dst_host_count": 69, "dst_host_srv_count": 69,
            "dst_host_same_srv_rate": 1.0,
            "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.04,
            "dst_host_serror_rate": 0.0
        },
    }

    for name, features in scenarios.items():
        display(name, ids.predict(features))
