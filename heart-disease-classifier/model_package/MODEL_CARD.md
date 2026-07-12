# Model Card — Heart Disease Risk Classifier

## Summary
- **Model type**: Logistic Regression (scikit-learn), wrapped in a full
  preprocessing + classification `Pipeline`
- **Task**: Binary classification — predict presence (1) vs. absence (0)
  of heart disease from 13 clinical features
- **Training data**: UCI Heart Disease dataset, Cleveland Clinic subset (303 patients)
- **Test performance**: Accuracy 0.902, Precision 0.867, Recall 0.929, F1 0.897, ROC-AUC 0.957
- **Selected over**: Random Forest (ROC-AUC 0.936), Gradient Boosting (ROC-AUC 0.923) — see `Model_Development_Report.md` from Task 2 for full comparison and rationale

## Files in This Package

```
model_package/
├── model/
│   ├── best_model.joblib       <- PRIMARY ARTIFACT: full pipeline (preprocessing + classifier)
│   ├── preprocessor.joblib     <- standalone fitted preprocessor (reference/inspection only)
│   ├── predict.py              <- reusable inference script (CLI + importable functions)
│   ├── test_reproducibility.py <- verifies deterministic, reproducible predictions
│   ├── export_onnx.py          <- optional ONNX conversion (requires skl2onnx, run separately)
│   └── mlflow_model/           <- model packaged in standard MLflow "sklearn flavor" format
│       ├── MLmodel
│       ├── model.pkl
│       ├── conda.yaml
│       ├── python_env.yaml
│       └── requirements.txt
├── requirements.txt             <- pip environment spec
├── environment.yml              <- conda environment spec (alternative)
├── X_test.csv, y_test.csv       <- held-out test data (for the reproducibility check)
└── MODEL_CARD.md                <- this file
```

## Why a Single Bundled Pipeline?

`best_model.joblib` is a **scikit-learn `Pipeline`** with two steps:

```python
Pipeline([
    ("prep", ColumnTransformer([...])),  # StandardScaler + OneHotEncoder, fitted on training data
    ("clf",  LogisticRegression(C=1)),   # tuned classifier
])
```

Bundling preprocessing and the classifier into one object is the single
most important reproducibility decision in this package: **there is no
separate manual preprocessing step that a consumer of the model could get
wrong, skip, or apply inconsistently.** Calling `.predict()` or
`.predict_proba()` on raw feature columns automatically applies the exact
same scaling and encoding used at training time.

## Input Schema

The model expects a DataFrame (or dict) with these 13 columns, in any order:

| Column | Type | Description | Valid values |
|---|---|---|---|
| `age` | float | Age in years | 29–77 (observed range) |
| `sex` | int | Sex | 0 = female, 1 = male |
| `cp` | int | Chest pain type | 1=typical angina, 2=atypical angina, 3=non-anginal, 4=asymptomatic |
| `trestbps` | float | Resting blood pressure (mm Hg) | ~94–200 |
| `chol` | float | Serum cholesterol (mg/dl) | ~126–564 |
| `fbs` | int | Fasting blood sugar > 120 mg/dl | 0 = false, 1 = true |
| `restecg` | int | Resting ECG results | 0, 1, 2 |
| `thalach` | float | Max heart rate achieved | ~71–202 |
| `exang` | int | Exercise-induced angina | 0 = no, 1 = yes |
| `oldpeak` | float | ST depression induced by exercise | 0.0–6.2 |
| `slope` | int | Slope of peak exercise ST segment | 1, 2, 3 |
| `ca` | int | Number of major vessels colored by fluoroscopy | 0–3 |
| `thal` | int | Thalassemia | 3=normal, 6=fixed defect, 7=reversible defect |

## Output

- `predicted_class`: 0 (no disease) or 1 (disease present)
- `disease_probability`: model's predicted probability of class 1 (float, 0–1)

## Quick Start

```bash
pip install -r requirements.txt
cd model
python predict.py                              # runs built-in example patient
python predict.py --csv my_patients.csv --out predictions.csv
python test_reproducibility.py                 # verify the artifact reproduces reported metrics
```

```python
# Programmatic use
import joblib, pandas as pd
model = joblib.load("model/best_model.joblib")
patient = pd.DataFrame([{
    "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
    "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
    "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
}])
model.predict_proba(patient)[:, 1]   # -> probability of heart disease
```

## Alternative Packaging Formats

| Format | Location | Use case |
|---|---|---|
| **joblib (primary)** | `model/best_model.joblib` | Python/scikit-learn environments — fastest, simplest, fully supports the pipeline as-is |
| **MLflow model format** | `model/mlflow_model/` | MLOps platforms, `mlflow models serve`, model registries |
| **ONNX** | run `export_onnx.py` to generate `model/best_model.onnx` | Cross-language/cross-platform serving (C++, Java, browsers), version-independent of scikit-learn |

## Reproducibility Guarantees

1. **Deterministic**: `LogisticRegression` has no train-time randomness once
   fit; `random_state=42` was set throughout training/splitting for full
   determinism of the training process itself.
2. **Self-contained preprocessing**: fitted `StandardScaler`/`OneHotEncoder`
   parameters are serialized inside the pipeline — no external state needed.
3. **Verified**: `test_reproducibility.py` confirms two independent loads
   of the artifact produce bit-identical predictions, and that recomputed
   test metrics match the values reported in the Task 2 report exactly.
4. **Pinned environment**: `requirements.txt` / `environment.yml` pin the
   exact library versions used to train and serialize the model, avoiding
   version-skew issues (e.g. scikit-learn pickle format changes).
