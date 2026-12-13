
import hashlib
import platform
from pathlib import Path

import joblib
import sklearn

MODEL_DIR = Path("results/models")

print("CHECKPOINT ENVIRONMENT")
print(f"Python: {platform.python_version()}")
print(f"Scikit-learn: {sklearn.__version__}")

print("\nCHECKPOINT INSPECTION")

for path in sorted(MODEL_DIR.glob("*.joblib")):
    print(f"\n{'=' * 60}")
    print(f"File: {path.name}")
    print(f"Size: {path.stat().st_size:,} bytes")

    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"SHA-256: {sha256}")

    try:
        model = joblib.load(path)

        print("Load status: PASS")
        print(f"Model type: {type(model).__name__}")

        if hasattr(model, "n_features_in_"):
            print(f"Input features: {model.n_features_in_}")

        if hasattr(model, "classes_"):
            print(f"Classes: {model.classes_}")

        if hasattr(model, "get_params"):
            print("Parameters:")
            for key, value in model.get_params(deep=False).items():
                print(f"  {key}: {value}")

    except Exception as exc:
        print("Load status: FAIL")
        print(f"Error: {type(exc).__name__}: {exc}")

print("\nINSPECTION COMPLETE")
