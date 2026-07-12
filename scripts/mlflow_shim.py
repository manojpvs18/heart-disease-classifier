"""
mlflow_shim.py
================
Drop-in fallback used ONLY if the real `mlflow` package is unavailable
(e.g. no internet access in a sandboxed environment).

It mimics the small subset of the MLflow tracking API used by
06_mlflow_tracking.py: set_experiment, start_run (context manager),
log_param(s), log_metric(s), log_artifact, log_dict, and a minimal
`sklearn.log_model`. Runs are written to disk under `mlruns_local/`
using the same conceptual layout MLflow uses (experiment -> run ->
params / metrics / artifacts), so the results are inspectable even
without the MLflow UI.

IMPORTANT: In any environment with internet access, simply
`pip install mlflow` and this shim is never imported — the real
`mlflow` package will be used transparently by 06_mlflow_tracking.py.
"""

import os
import json
import shutil
import uuid
import datetime as dt

BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "mlruns_local")


class _ActiveRun:
    def __init__(self, run_dir, run_name):
        self.run_dir = run_dir
        self.run_name = run_name
        self.info = self

    @property
    def run_id(self):
        return os.path.basename(self.run_dir)


class _RunContext:
    def __init__(self, experiment_dir, run_name):
        self.experiment_dir = experiment_dir
        self.run_name = run_name

    def __enter__(self):
        run_id = uuid.uuid4().hex[:12]
        run_dir = os.path.join(self.experiment_dir, run_id)
        os.makedirs(os.path.join(run_dir, "params"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "metrics"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "artifacts"), exist_ok=True)

        meta = {
            "run_id": run_id,
            "run_name": self.run_name,
            "start_time": dt.datetime.now().isoformat(),
        }
        with open(os.path.join(run_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        global _current_run
        _current_run = _ActiveRun(run_dir, self.run_name)
        return _current_run

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _current_run
        _current_run = None


_current_run = None
_current_experiment = None


def set_experiment(name):
    global _current_experiment
    exp_dir = os.path.join(BASE_DIR, name)
    os.makedirs(exp_dir, exist_ok=True)
    _current_experiment = exp_dir
    return exp_dir


def start_run(run_name=None):
    if _current_experiment is None:
        set_experiment("Default")
    return _RunContext(_current_experiment, run_name or "run")


def log_param(key, value):
    path = os.path.join(_current_run.run_dir, "params", f"{key}.txt")
    with open(path, "w") as f:
        f.write(str(value))


def log_params(params: dict):
    for k, v in params.items():
        log_param(k, v)


def log_metric(key, value, step=None):
    path = os.path.join(_current_run.run_dir, "metrics", f"{key}.jsonl")
    with open(path, "a") as f:
        f.write(json.dumps({"step": step, "value": value,
                             "timestamp": dt.datetime.now().isoformat()}) + "\n")


def log_metrics(metrics: dict, step=None):
    for k, v in metrics.items():
        log_metric(k, v, step=step)


def log_artifact(local_path, artifact_path=None):
    dest_dir = os.path.join(_current_run.run_dir, "artifacts")
    if artifact_path:
        dest_dir = os.path.join(dest_dir, artifact_path)
    os.makedirs(dest_dir, exist_ok=True)
    shutil.copy(local_path, dest_dir)


def log_dict(dictionary, filename):
    path = os.path.join(_current_run.run_dir, "artifacts", filename)
    with open(path, "w") as f:
        json.dump(dictionary, f, indent=2, default=str)


class _SklearnModule:
    @staticmethod
    def log_model(model, name, **kwargs):
        import joblib
        dest_dir = os.path.join(_current_run.run_dir, "artifacts", name)
        os.makedirs(dest_dir, exist_ok=True)
        joblib.dump(model, os.path.join(dest_dir, "model.joblib"))


sklearn = _SklearnModule()


def end_run():
    global _current_run
    _current_run = None
