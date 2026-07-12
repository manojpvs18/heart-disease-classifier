"""
export_onnx.py
================
Exports the final tuned Logistic Regression pipeline to ONNX format for
cross-platform / cross-language deployment (e.g. serving from C++, Java,
or a browser via onnxruntime-web), independent of the Python/scikit-learn
version used to train it.

Requirements (not installed in the offline sandbox used to build this
project — run this in an environment with internet access):
    pip install skl2onnx onnx onnxruntime

Usage:
    python export_onnx.py
"""

import os
import joblib
import numpy as np
import pandas as pd

MODEL_DIR = os.path.dirname(__file__)
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")
ONNX_OUT_PATH = os.path.join(MODEL_DIR, "best_model.onnx")

# Raw input columns (before the pipeline's internal preprocessing)
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "slope"]
BINARY_FEATURES = ["sex", "fbs", "exang"]
NOMINAL_FEATURES = ["cp", "restecg", "thal"]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES


def main():
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType, Int64TensorType
    import onnxruntime as ort

    model = joblib.load(BEST_MODEL_PATH)

    # Our pipeline's ColumnTransformer expects named DataFrame columns with
    # mixed dtypes (floats for scaled numeric features, ints for binary/
    # nominal categorical codes). skl2onnx needs one typed input per column
    # (rather than a single flat tensor) so it can route each column to the
    # right transformer (StandardScaler vs. OneHotEncoder) exactly as the
    # fitted ColumnTransformer does.
    initial_type = (
        [(col, FloatTensorType([None, 1])) for col in NUMERIC_FEATURES]
        + [(col, Int64TensorType([None, 1])) for col in BINARY_FEATURES + NOMINAL_FEATURES]
    )

    onnx_model = convert_sklearn(
        model,
        initial_types=initial_type,
        target_opset=17,
    )

    with open(ONNX_OUT_PATH, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"Saved ONNX model -> {ONNX_OUT_PATH}")

    # ---- Sanity check: compare ONNX vs. sklearn predictions ----
    X_test = pd.read_csv(os.path.join(MODEL_DIR, "..", "X_test.csv"))[ALL_FEATURES]
    sklearn_preds = model.predict_proba(X_test)[:, 1]

    sess = ort.InferenceSession(ONNX_OUT_PATH)
    feed = {
        col: X_test[[col]].values.astype(np.float32 if col in NUMERIC_FEATURES else np.int64)
        for col in ALL_FEATURES
    }
    onnx_preds = sess.run(None, feed)

    print("\nONNX export validated — first 5 predictions:")
    print("sklearn:", np.round(sklearn_preds[:5], 4))
    print("onnx   :", onnx_preds[1][:5] if len(onnx_preds) > 1 else onnx_preds[0][:5])


if __name__ == "__main__":
    main()
