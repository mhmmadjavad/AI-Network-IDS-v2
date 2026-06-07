import joblib
import os


def save_artifact(obj, filename: str, directory: str = "models") -> str:
    """
    Persists a model or scaler to disk using joblib.

    Args:
        obj       : the object to save (model, scaler, etc.)
        filename  : target filename, e.g. 'xgboost_model.pkl'
        directory : folder to save into (default: 'models/')

    Returns:
        Full path where the artifact was saved.
    """
    os.makedirs(directory, exist_ok=True)
    target_path = os.path.join(directory, filename)
    joblib.dump(obj, target_path)
    print(f"Saved: {target_path}")
    return target_path


def load_artifact(filename: str, directory: str = "models"):
    """
    Loads a previously saved artifact from disk.

    Args:
        filename  : filename to load, e.g. 'xgboost_model.pkl'
        directory : folder to load from (default: 'models/')

    Returns:
        The deserialized object.
    """
    path = os.path.join(directory, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Artifact not found: {path}")
    return joblib.load(path)
