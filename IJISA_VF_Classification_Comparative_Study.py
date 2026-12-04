

import argparse
from collections import defaultdict
from collections.abc import Sequence
from contextlib import closing, contextmanager
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from itertools import groupby
import json
import math
import os
from pathlib import Path
import platform
import re
import sqlite3
from tempfile import mkstemp
from time import perf_counter_ns

import joblib
from lightgbm import LGBMClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import seaborn as sns
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import RFECV, SelectFromModel, VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted, validate_data
from skopt import BayesSearchCV
from skopt.space import Categorical, Integer, Real
from skrebate import ReliefF
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from xgboost import XGBClassifier


SEEDS = tuple(range(1, 11))
FIVE_SEED_RUNS = (1, 2, 3, 4, 5)
FIVE_SEED_SOURCE_SHA256 = "9f7a9dd0427e9144ac415d25263f668fdac5fec3aa1225b181905a41e99708d2"
CV_SPLITS = 5
BAYES_N_ITER = 40
BAYES_INITIAL_POINTS = 10
VARIANCE_THRESHOLD = 0.02
TIMING_WARMUPS = 3
TIMING_REPEATS = 15
PHASES = ("All Features", "RFECV", "ReliefF", "Lasso")
METRICS = ("accuracy", "precision", "recall", "f1", "auc")
CLASSICAL_MODELS = ("AdaBoost", "RandomForest", "GradientBoosting", "LightGBM", "XGBoost")
NEURAL_MODELS = ("MLP", "Tabular Transformer", "CNN")
MODELS = CLASSICAL_MODELS + NEURAL_MODELS
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "scikit-optimize", "skrebate", "lightgbm",
            "xgboost", "torch", "joblib", "threadpoolctl", "psutil", "openpyxl", "matplotlib", "seaborn")

# Existing project search spaces, sensor helpers, and neural implementations.
HEAD_MOVEMENT_SET: frozenset[str] = frozenset()

_RESPIRATION_PREFIXES = (
    "respiration_", "inhalation_", "exhalation_", "average_tidal",
    "minute_ventilation", "duty_cycle", "rms_respiration",
)
_RESPIRATION_COLUMNS = {
    "average_peak_interval", "peak_amplitude", "rmssd", "iqr_bbi", "skewness", "kurtosis",
    *(f"{feature}_{suffix}" for feature in (
        "total_power", "total_wavelet_energy", "signal_entropy",
        "spectral_entropy", "spectral_centroid", "peak_frequency",
    ) for suffix in ("x", "y")),
}
_EYE_PREFIXES = (
    "overall_gaze_entropy", "psd_max", "psd_freq", "eyes_closed_fraction",
    "pupil_diam", "fix_", "sac_",
)
_ACCEL_MODALITIES = frozenset({"Forearm Accel.", "Torso Accel."})
_WAVELET_LEVEL = re.compile(r"(?P<signal>.+_wavelet_(?:energy|entropy))_level_(?P<level>[1-9][0-9]*)(?P<suffix>_[xy])?")


def assign_modality(col: str) -> str:
    """Return a sensor label, or Other when the column's source is unspecified."""
    name = col.strip()
    c = name.lower()
    if c in HEAD_MOVEMENT_SET or c.startswith(("head_movement_", "head_pose_")):
        return "Head Movement"
    # The workbook preserves two differently cased RMSSD descriptors. Section
    # 3.5.2 describes the lowercase feature in the PPG block with heart_rate_mean.
    if name == "hrv_rmssd" or c == "heart_rate_mean" or c.startswith("ppg_"):
        return "PPG"
    if c.startswith("hrv_"):
        return "ECG/HRV"
    if c.startswith(("scr_", "scl_", "phasic_")):
        return "EDA"
    if c.startswith(("flexor_", "extensor_")):
        return "EMG"
    # The merged table suffixes the forearm vector magnitude with _x and the
    # torso vector magnitude with _y. The sensor-specific axis names are intact.
    if c.startswith(("accelerometry_forearm", "forearm_magnitude")) or (
        c.startswith("magnitude_") and c.endswith("_x")
    ):
        return "Forearm Accel."
    if c.startswith(("accelerometry_torso", "torso_magnitude")) or (
        c.startswith("magnitude_") and c.endswith("_y")
    ):
        return "Torso Accel."
    if c.startswith(_EYE_PREFIXES):
        return "Eye Movement"
    if c in _RESPIRATION_COLUMNS or c.startswith(_RESPIRATION_PREFIXES):
        return "Respiration"
    return "Other"


def ordered_families(columns: Sequence[str]) -> tuple[tuple[int, ...], ...]:
    """Return positions of contiguous accelerometry wavelet level runs of length ≥3.

    Sensor location, signal axis or magnitude, and descriptor type define a
    family. Consecutive retained levels define adjacent CNN positions. Features
    outside these runs can enter the model as tabular predictors.
    """
    levels_by_family: dict[tuple[str, str], dict[int, int]] = defaultdict(dict)
    for position, column in enumerate(columns):
        if assign_modality(column) not in _ACCEL_MODALITIES:
            continue
        match = _WAVELET_LEVEL.fullmatch(column.strip().lower())
        if match is None:
            continue
        family = (match["signal"], match["suffix"] or "")
        level = int(match["level"])
        if level in levels_by_family[family]:
            raise ValueError(f"Duplicate wavelet level {level} for {family[0]}{family[1]}")
        levels_by_family[family][level] = position

    ordered = []
    for family in sorted(levels_by_family):
        run: list[int] = []
        previous = 0
        for level, position in sorted(levels_by_family[family].items()):
            if level != previous + 1:
                if len(run) >= 3:
                    ordered.append(tuple(run))
                run = []
            run.append(position)
            previous = level
        if len(run) >= 3:
            ordered.append(tuple(run))
    return tuple(ordered)



SEARCH_SPACES = {
    "AdaBoost": {
        "n_estimators": Integer(100, 300), "learning_rate": Real(0.05, 0.3, prior="log-uniform"),
    },
    "RandomForest": {
        "n_estimators": Integer(50, 600), "max_depth": Integer(10, 35),
    },
    "GradientBoosting": {
        "learning_rate": Real(0.01, 0.2, prior="log-uniform"),
        "n_estimators": Integer(100, 1000), "max_depth": Integer(3, 8), "subsample": Real(0.7, 1.0),
    },
    "LightGBM": {
        "boosting_type": Categorical(["gbdt", "dart"]),
        "learning_rate": Real(0.01, 0.3, prior="log-uniform"),
        "n_estimators": Integer(100, 1200), "num_leaves": Integer(30, 150),
        "max_depth": Categorical([-1, 7, 10, 15]), "min_child_samples": Integer(20, 50),
        "min_child_weight": Real(1e-3, 1.0, prior="log-uniform"),
        "feature_fraction": Real(0.6, 1.0), "bagging_fraction": Real(0.6, 1.0),
        "reg_alpha": Real(0.0, 1.0), "reg_lambda": Real(0.0, 1.0),
    },
    "XGBoost": {
        "booster": Categorical(["gbtree", "dart"]),
        "learning_rate": Real(0.01, 0.3, prior="log-uniform"),
        "n_estimators": Integer(100, 800), "max_depth": Integer(3, 9),
        "min_child_weight": Integer(1, 5), "gamma": Real(0.0, 0.5),
        "subsample": Real(0.6, 1.0), "colsample_bytree": Real(0.6, 1.0),
        "reg_alpha": Real(0.0, 2.0), "reg_lambda": Real(0.0, 2.0),
    },
}
for _name, _widths in zip(NEURAL_MODELS, [(32, 64, 96), (16, 24, 32), (16, 24, 32)]):
    SEARCH_SPACES[_name] = {
        "width": Categorical(_widths),
        "dropout": Real(0.05, 0.4),
        "learning_rate": Real(3e-4, 3e-3, prior="log-uniform"),
        "weight_decay": Real(1e-5, 1e-2, prior="log-uniform"),
    }


class ArrayLGBMClassifier(LGBMClassifier):
    

    def predict_proba(self, X, *args, **kwargs):
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_names_in_, copy=False)
        return super().predict_proba(X, *args, **kwargs)


def mlp(n_features, width, dropout):
    return nn.Sequential(
        nn.Linear(n_features, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(width, width // 2), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(width // 2, 1), nn.Flatten(start_dim=0),
    )


class TabularTransformer(nn.Module):
    """Encode each scalar feature as a separate token."""

    def __init__(self, n_features, width, dropout):
        super().__init__()
        self.feature_weight = nn.Parameter(torch.empty(n_features, width))
        self.feature_bias = nn.Parameter(torch.zeros(n_features, width))
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.feature_weight, std=0.05)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=width * 2, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        # Retain dropout on the residual/MLP paths and use the efficient CPU attention kernel.
        self.encoder.self_attn.dropout = 0.0
        self.final_norm = nn.LayerNorm(width)
        self.final_attention = nn.MultiheadAttention(
            width, 4, dropout=0.0, batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(width, 1),
        )

    def forward(self, features):
        tokens = features.unsqueeze(-1) * self.feature_weight + self.feature_bias
        tokens = torch.cat((self.cls.expand(len(features), -1, -1), tokens), dim=1)
        encoded = self.encoder(tokens)
        normalized = self.final_norm(encoded)
        cls_update, _ = self.final_attention(
            normalized[:, :1], normalized, normalized, need_weights=False,
        )
        return self.head(encoded[:, 0] + cls_update[:, 0]).squeeze(-1)


class OrderedFeatureCNN(nn.Module):
    """Convolve only contiguous ordered feature families and project other inputs."""

    def __init__(self, n_features, families, width, dropout):
        super().__init__()
        processed = {index for family in families for index in family}
        dense = tuple(index for index in range(n_features) if index not in processed)
        self.register_buffer("dense_indices", torch.tensor(dense, dtype=torch.long))
        self.dense = nn.Sequential(nn.Linear(len(dense), width), nn.GELU()) if dense else None
        self.channels = max(4, width // 4)
        self.conv = (
            nn.Sequential(nn.Conv1d(1, self.channels, kernel_size=3), nn.GELU())
            if families else None
        )
        self.family_buffers = []
        for length, rows in groupby(sorted(families, key=len), key=len):
            name = f"family_indices_{length}"
            self.register_buffer(name, torch.tensor(list(rows), dtype=torch.long))
            self.family_buffers.append(name)
        combined = len(families) * self.channels + (width if dense else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(combined), nn.Dropout(dropout), nn.Linear(combined, width // 2),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(width // 2, 1),
        )

    def forward(self, features):
        pieces = []
        if self.dense is not None:
            pieces.append(self.dense(features.index_select(1, self.dense_indices)))
        for name in self.family_buffers:
            indices = getattr(self, name)
            family_values = features[:, indices].reshape(-1, 1, indices.shape[1])
            convolved = self.conv(family_values).mean(dim=-1)
            pieces.append(convolved.reshape(len(features), -1))
        return self.head(torch.cat(pieces, dim=1)).squeeze(-1)


class NeuralClassifier(ClassifierMixin, BaseEstimator):
    """CPU PyTorch binary classifier with probability and gradient APIs."""

    def __init__(
        self, architecture, columns, width=32, dropout=0.15, learning_rate=0.001,
        weight_decay=0.001, epochs=15, batch_size=32, random_state=1,
    ):
        self.architecture = architecture
        self.columns = columns
        self.width = width
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y):
        values, y = validate_data(self, X, y, dtype=np.float32, force_writeable=True)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("The neural learner requires both workload classes.")
        if len(self.columns) != values.shape[1]:
            raise ValueError("Neural learner feature names must align with input columns.")
        training = torch.from_numpy(values)
        labels = torch.as_tensor(encoded, dtype=torch.float32)
        self.ordered_families_ = (
            tuple(tuple(family) for family in ordered_families(self.columns))
            if self.architecture == "CNN" else ()
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.random_state)
            self.network_ = self._build_network()
            optimizer = torch.optim.AdamW(
                self.network_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay,
            )
            criterion = nn.BCEWithLogitsLoss()
            shuffle = torch.Generator().manual_seed(self.random_state)
            for _ in range(self.epochs):
                order = torch.randperm(len(training), generator=shuffle)
                for batch in order.split(self.batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(self.network_(training[batch]), labels[batch])
                    loss.backward()
                    optimizer.step()
        self.network_.eval()
        return self

    def _build_network(self):
        if self.architecture == "MLP":
            return mlp(self.n_features_in_, self.width, self.dropout)
        if self.architecture == "Tabular Transformer":
            return TabularTransformer(self.n_features_in_, self.width, self.dropout)
        if self.architecture == "CNN":
            return OrderedFeatureCNN(
                self.n_features_in_, self.ordered_families_, self.width, self.dropout,
            )
        raise ValueError(f"Unknown neural architecture: {self.architecture}")

    @torch.inference_mode()
    def predict_proba(self, X):
        check_is_fitted(self, "network_")
        values = validate_data(self, X, reset=False, dtype=np.float32, force_writeable=True)
        tensor = torch.from_numpy(values)
        positive = torch.cat([
            self.network_(batch).sigmoid() for batch in tensor.split(self.batch_size)
        ]).numpy()
        if not np.isfinite(positive).all():
            raise ValueError(f"{self.architecture} produced non-finite probabilities.")
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        indices = (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
        return self.classes_[indices]


def build_model(name, params, seed, threads, columns):
    if name in NEURAL_MODELS:
        return NeuralClassifier(name, tuple(columns), random_state=seed, **params)
    if name == "AdaBoost":
        model = AdaBoostClassifier(estimator=DecisionTreeClassifier(), random_state=seed)
        if "algorithm" in model.get_params(deep=False):
            model.set_params(algorithm="SAMME")
        return model.set_params(**params)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=seed, n_jobs=threads, **params)
    if name == "GradientBoosting":
        return GradientBoostingClassifier(random_state=seed, **params)
    if name == "LightGBM":
        return ArrayLGBMClassifier(random_state=seed, n_jobs=threads, verbosity=-1, **params)
    if name == "XGBoost":
        return XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=threads, **params)
    raise ValueError(f"Unknown model {name!r}.")


def atomic_write(path, write):
    fd, name = mkstemp(prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def lock_run(path):
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another process is using {path.parent}.") from error
        yield


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


class Checkpoints:
    def __init__(self, db, identity, legacy_identity=None):
        self.db = db
        db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE IF NOT EXISTS saved (kind TEXT, key TEXT, value TEXT, PRIMARY KEY(kind,key))")
        previous = self.get("run", [])
        if previous is None:
            self.put("run", [], identity)
        elif previous == legacy_identity:
            with self.db:
                self.db.execute("UPDATE saved SET value=? WHERE kind=? AND key=?",
                                (encode(identity), "run", encode([])))
        elif previous != identity:
            raise ValueError("This output folder belongs to different code, data, settings, or Python packages. "
                             "Use the original command and environment or choose a new --output folder.")

    def get(self, kind, key):
        row = self.db.execute("SELECT value FROM saved WHERE kind=? AND key=?", (kind, encode(key))).fetchone()
        return None if row is None else json.loads(row[0])

    def put(self, kind, key, value):
        with self.db:
            self.db.execute("INSERT INTO saved VALUES (?, ?, ?)", (kind, encode(key), encode(value)))
        return value


def grouped_splits(rows, y, groups, seed):
    splitter = GroupKFold(n_splits=CV_SPLITS, shuffle=True, random_state=seed)
    folds = [(rows[train], rows[test]) for train, test in splitter.split(rows, y[rows], groups[rows])]
    if not np.array_equal(np.sort(np.concatenate([test for _, test in folds])), rows):
        raise ValueError("The grouped validation splits do not cover their input rows exactly once.")
    for train, test in folds:
        if np.intersect1d(groups[train], groups[test]).size:
            raise ValueError("A pilot appears in both training and validation rows.")
        if np.unique(y[train]).size != 2 or np.unique(y[test]).size != 2:
            raise ValueError("A grouped split lacks one of the workload classes.")
    return folds


def outer_splits(y, groups):
    rows = np.arange(len(y))
    split_manifest = []
    signatures = set()
    for seed in SEEDS:
        folds = grouped_splits(rows, y, groups, seed)
        signature = frozenset(frozenset(groups[test]) for _, test in folds)
        if signature in signatures:
            raise ValueError(f"Seed {seed} repeated an earlier outer partition.")
        signatures.add(signature)
        for fold, (train, test) in enumerate(folds, 1):
            split_manifest.append({"seed": seed, "outer_fold": fold, "train_rows": train.tolist(),
                                   "test_rows": test.tolist(), "test_pilots": np.unique(groups[test]).tolist()})
    return split_manifest


def classification_metrics(y, prediction, probability):
    return {"accuracy": accuracy_score(y, prediction),
            "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction, zero_division=0),
            "f1": f1_score(y, prediction, zero_division=0), "auc": roc_auc_score(y, probability)}


def positive_probability(model, X):
    positive = np.flatnonzero(model.classes_ == 1)
    if len(positive) != 1:
        raise ValueError("A fitted model lacks the positive workload class.")
    probability = np.asarray(model.predict_proba(X)[:, positive[0]], dtype=float)
    if not np.isfinite(probability).all():
        raise ValueError("A model produced non-finite probabilities.")
    return probability


class Study:
    

    def __init__(self, X, y, columns, output, checkpoints, threads):
        self.y, self.columns = y, np.asarray(columns, dtype=object)
        self.output, self.db, self.threads = output, checkpoints, threads
        screen = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
        self.X = screen.fit_transform(X)
        self.screened = screen.get_support(indices=True)
        print(f"Features reduced from {X.shape[1]} to {self.X.shape[1]} by variance threshold.", flush=True)

    def pipeline(self, name, seed, selected, params=None):
        names = self.columns[self.screened[selected]]
        model = build_model(name, {}, seed, self.threads, names)
        pipeline = Pipeline([("scaler", RobustScaler()), ("estimator", model)])
        return pipeline.set_params(**params) if params else pipeline

    def rfecv_columns(self, seed, folds, model):
        # The project neural comparisons use the Gradient Boosting RFECV subset.
        ranker = "GradientBoosting" if model in NEURAL_MODELS else model
        key = (seed, "RFECV", ranker)
        saved = self.db.get("features", key)
        if saved is None:
            estimator = build_model(ranker, {}, seed, self.threads, ())
            selector = RFECV(estimator=estimator, step=1, cv=folds, scoring="accuracy", n_jobs=1)
            print(f"Selecting seed {seed} | RFECV | {ranker}", flush=True)
            selector.fit(self.X, self.y)
            saved = self.db.put("features", key, np.flatnonzero(selector.support_).tolist())
        return np.asarray(saved, dtype=int)

    def relieff_columns(self, seed, folds):
        key = (seed, "ReliefF")
        saved = self.db.get("features", key)
        if saved is not None:
            return np.asarray(saved, dtype=int)
        print(f"Selecting seed {seed} | ReliefF", flush=True)
        candidates = range(10, self.X.shape[1] + 1, 10) if self.X.shape[1] >= 10 else [self.X.shape[1]]
        best = None
        for count in candidates:
            candidate_key = (seed, count)
            result = self.db.get("relieff-candidate", candidate_key)
            if result is None:
                relief = ReliefF(n_neighbors=100, n_features_to_select=count, n_jobs=self.threads)
                relief.fit(self.X, self.y)
                selected = np.argsort(relief.feature_importances_)[-count:]
                X = self.X[:, selected]
                accuracy = []
                for name in CLASSICAL_MODELS:
                    for train, test in folds:
                        model = self.pipeline(name, seed, selected).fit(X[train], self.y[train])
                        accuracy.append(accuracy_score(self.y[test], model.predict(X[test])))
                result = self.db.put("relieff-candidate", candidate_key,
                                     {"accuracy": float(np.mean(accuracy)), "selected": selected.tolist()})
            if best is None or result["accuracy"] > best["accuracy"]:
                best = result
        return np.asarray(self.db.put("features", key, best["selected"]), dtype=int)

    def lasso_columns(self, seed):
        key = (seed, "Lasso")
        saved = self.db.get("features", key)
        if saved is None:
            lasso = LogisticRegression(solver="liblinear", random_state=seed, max_iter=1000)
            if lasso.get_params().get("penalty") == "deprecated":
                lasso.set_params(l1_ratio=1.0)
            else:
                lasso.set_params(penalty="l1")
            selector = SelectFromModel(lasso, threshold=1e-5).fit(self.X, self.y)
            saved = self.db.put("features", key, np.flatnonzero(selector.get_support()).tolist())
        return np.asarray(saved, dtype=int)

    def tune(self, seed, phase, model, selected):
        key = (seed, phase, model)
        params = self.db.get("tuning", key)
        if params is None:
            print(f"Tuning seed {seed} | {phase} | {model}", flush=True)
            grid = {f"estimator__{name}": dimension for name, dimension in SEARCH_SPACES[model].items()}
            search = BayesSearchCV(self.pipeline(model, seed, selected), grid, n_iter=BAYES_N_ITER,
                                   cv=StratifiedKFold(n_splits=CV_SPLITS), scoring="accuracy",
                                   n_jobs=1, random_state=seed,
                                   optimizer_kwargs={"n_initial_points": BAYES_INITIAL_POINTS})
            search.fit(self.X[:, selected], self.y)
            params = {name: np.asarray(value).item() for name, value in search.best_params_.items()}
            self.db.put("tuning", key, params)
        return params

    def artifact(self, key):
        filename = f"{sha256(encode(key).encode()).hexdigest()[:24]}.joblib"
        return self.output / "models" / filename

    def restore_outer(self, key):
        record = self.db.get("outer", key)
        if record is not None and not self.artifact(key).is_file():
            raise FileNotFoundError(f"Restore missing model artifact {self.artifact(key)} before resuming.")
        return record

    def restore_fold(self, seed, fold):
        by_phase = {}
        for phase in PHASES:
            models = {}
            for name in (*MODELS, "Stacking"):
                record = self.restore_outer((seed, fold, phase, name))
                if record is None:
                    raise ValueError(f"Seed {seed} is incomplete (outer fold {fold}, {phase}, {name}). "
                                     f"Run with --start-seed {seed} or earlier to finish it.")
                models[name] = record
            by_phase[phase] = models
        return by_phase

    def save_outer(self, key, test, prediction, probability, params, features, bundle):
        path = self.artifact(key)
        metrics = classification_metrics(self.y[test], prediction, probability)
        record = {"prediction": prediction.tolist(), "probability": probability.tolist(),
                  "params": params, "features": features, "metrics": metrics, "artifact": path.name}
        atomic_write(path, lambda temporary: joblib.dump(bundle, temporary, compress=3))
        self.db.put("outer", key, record)
        seed, fold, phase, model = key
        print(f"Saved seed {seed}, outer fold {fold} | {phase} | {model}", flush=True)
        return record

    def evaluate(self, seed, phase, name, selected, folds, records):
        params = self.tune(seed, phase, name, selected)
        X = self.X[:, selected]
        positions = self.screened[selected]
        features = self.columns[positions].tolist()
        for fold, ((train, test), result) in enumerate(zip(folds, records, strict=True), 1):
            key = (seed, fold, phase, name)
            record = self.restore_outer(key)
            if record is None:
                pipeline = self.pipeline(name, seed, selected, params).fit(X[train], self.y[train])
                record = self.save_outer(key, test, pipeline.predict(X[test]), positive_probability(pipeline, X[test]),
                                         params, features, {"model": pipeline, "positions": positions})
            result[name] = record

    def stack(self, seed, phase, folds, records):
        keys = [(seed, fold, phase, "Stacking") for fold in range(1, len(folds) + 1)]
        saved = [self.restore_outer(key) for key in keys]
        if any(record is None for record in saved):
            # Keep the submitted stack's per-repetition meta-fit and fold order.
            meta_inputs = [np.column_stack([row[name]["probability"] for name in CLASSICAL_MODELS])
                           for row in records]
            labels = np.concatenate([self.y[test] for _, test in folds])
            meta = LogisticRegression(max_iter=1000).fit(np.vstack(meta_inputs), labels)
            params = {"C": float(meta.C), "max_iter": meta.max_iter, "base_models": list(CLASSICAL_MODELS)}
            for index, (key, (_, test), inputs, row) in enumerate(zip(keys, folds, meta_inputs, records, strict=True)):
                if saved[index] is None:
                    probability = positive_probability(meta, inputs)
                    features = list(dict.fromkeys(feature for name in CLASSICAL_MODELS
                                                  for feature in row[name]["features"]))
                    saved[index] = self.save_outer(key, test, (probability >= 0.5).astype(int), probability,
                                                   params, features, {"model": meta})
        for row, record in zip(records, saved, strict=True):
            row["Stacking"] = record

    def run_phase(self, seed, phase, folds):
        records = [{} for _ in folds]
        if phase == "ReliefF":
            shared = self.relieff_columns(seed, folds)
        elif phase == "Lasso":
            shared = self.lasso_columns(seed)
        else:
            shared = np.arange(self.X.shape[1])
        for name in MODELS:
            selected = self.rfecv_columns(seed, folds, name) if phase == "RFECV" else shared
            if not len(selected):
                raise ValueError(f"{phase} retained no features for seed {seed} and {name}.")
            self.evaluate(seed, phase, name, selected, folds, records)
        self.stack(seed, phase, folds, records)
        return records


def cpu_name():
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def benchmark_environment(threads, packages):
    return {"CPU": cpu_name(), "Compute device": "CPU", "GPU used": "None",
            "RAM GiB": round(psutil.virtual_memory().total / 1024**3, 2),
            "OS": platform.platform(), "Python": platform.python_version(), "CPU threads": threads,
            "Warm-up calls per input size per model/fold": TIMING_WARMUPS,
            "Timed calls per input size per model/fold": TIMING_REPEATS,
            "Single-trial input": "First held-out trial in the fold",
            "Fold batch input": "All held-out trials in the fold",
            "Timed operation": "Feature indexing, fitted scaling and probability prediction from precomputed features. "
                               "Stacking includes the five base predictions and the meta-model.",
            "Outside timer": "Training, artifact loading, data acquisition, and sensor feature extraction",
            "Run latency aggregation": "Sum of five median fold-batch times and median of the five "
                                       "single-trial fold medians",
            **{f"Package {name}": release for name, release in packages.items()}}


def predict_bundle(bundle, X):
    return positive_probability(bundle["model"], X[:, bundle["positions"]])


def measure_prediction(predict, batch):
    for _ in range(TIMING_WARMUPS):
        predict(batch)
    times = []
    for _ in range(TIMING_REPEATS):
        start = perf_counter_ns()
        predict(batch)
        times.append((perf_counter_ns() - start) / 1e6)
    return float(np.median(times))


def benchmark_predictions(results, X, output):
    print("Benchmarking fitted models on held-out inputs", flush=True)
    rows = []
    for split, results_by_phase in results:
        batch = X[split["test_rows"]]
        for phase, models in results_by_phase.items():
            base_bundles = {}
            for model, record in models.items():
                bundle = joblib.load(output / "models" / record["artifact"])
                if model in CLASSICAL_MODELS:
                    base_bundles[model] = bundle
                if model == "Stacking":
                    def predict(values):
                        base_probabilities = np.column_stack([
                            predict_bundle(base_bundles[name], values) for name in CLASSICAL_MODELS
                        ])
                        return positive_probability(bundle["model"], base_probabilities)
                else:
                    def predict(values):
                        return predict_bundle(bundle, values)
                np.testing.assert_allclose(predict(batch), record["probability"], rtol=1e-6, atol=1e-8)
                rows.append({"Seed": split["seed"], "Outer_Fold": split["outer_fold"], "Phase": phase,
                             "Model": model, "Test_Trials": len(batch),
                             "Single_Trial_Median_ms": measure_prediction(predict, batch[:1]),
                             "Fold_Batch_Median_ms": measure_prediction(predict, batch)})
    return pd.DataFrame(rows)


def write_workbook(path, sheets):
    def write(temporary):
        with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
            for name, frame in sheets.items():
                frame.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 0))
                sheet = writer.sheets[name]
                sheet.auto_filter.ref = sheet.dimensions
                for cell in sheet[1]:
                    cell.font = Font(color="FFFFFF", bold=True)
                    cell.fill = PatternFill("solid", fgColor="244562")
                for index, column in enumerate(frame, 1):
                    maximum = max((len(str(value)) for value in frame[column].head(100)), default=0)
                    cap = 100 if column in {"Definition", "Value"} else 65
                    sheet.column_dimensions[get_column_letter(index)].width = max(12, len(column) + 3,
                                                                                  min(cap, maximum + 2))
                    if pd.api.types.is_float_dtype(frame[column]):
                        for (cell,) in sheet.iter_rows(min_row=2, min_col=index, max_col=index):
                            cell.number_format = "0.000" if column.endswith("_ms") else "0.0000"
    atomic_write(path, write)


def metric_summary(frame, count_column):
    grouped = frame.groupby(["Phase", "Model"], sort=False)
    statistics = grouped[list(METRICS)].agg(["mean", "std"])
    statistics.columns = [f"{metric}_{'sd' if statistic == 'std' else 'mean'}"
                          for metric, statistic in statistics.columns]
    return statistics.join(grouped.size().rename(count_column)).reset_index()


def save_reports(results, timing, environment, y, output):
    fold_rows, feature_rows, parameter_rows = [], [], []
    for split, results_by_phase in results:
        for phase, models in results_by_phase.items():
            for model, record in models.items():
                key = {"Phase": phase, "Model": model, "Seed": split["seed"], "Outer_Fold": split["outer_fold"]}
                fold_rows.append({**key, "Train_Trials": len(split["train_rows"]),
                                  "Test_Trials": len(split["test_rows"]), "Test_Pilots": len(split["test_pilots"]),
                                  **record["metrics"]})
                feature_rows.append({**key, "Num_Features_Retained": len(record["features"]),
                                     "Feature_Names": ", ".join(record["features"])})
                parameter_rows.extend({**key, "Parameter": name,
                                       "Value": encode(value) if isinstance(value, list) else value}
                                      for name, value in record["params"].items())
    folds = pd.DataFrame(fold_rows)
    run_mean = folds.groupby(["Phase", "Model", "Seed"], sort=False, as_index=False)[list(METRICS)].mean()
    legacy_run_mean = run_mean.copy()
    for seed in SEEDS:
        run_results = [(split, rows) for split, rows in results if split["seed"] == seed]
        if not run_results:
            continue
        run_y = np.concatenate([y[split["test_rows"]] for split, _ in run_results])
        for phase in PHASES:
            stack = [rows[phase]["Stacking"] for _, rows in run_results]
            metrics = classification_metrics(run_y, np.concatenate([row["prediction"] for row in stack]),
                                             np.concatenate([row["probability"] for row in stack]))
            selector = ((legacy_run_mean["Seed"] == seed) & (legacy_run_mean["Phase"] == phase)
                        & (legacy_run_mean["Model"] == "Stacking"))
            legacy_run_mean.loc[selector, list(METRICS)] = [metrics[name] for name in METRICS]
    legacy_mean = legacy_run_mean.groupby(["Phase", "Model"], sort=False, as_index=False)[list(METRICS)].mean()
    write_workbook(output / "Fold_Level_Metrics.xlsx", {"Outer Folds": folds})
    write_workbook(output / "Final_Metrics_Stacking.xlsx", {"Mean Metrics": legacy_mean, "Run Means": legacy_run_mean})
    write_workbook(output / "Features_and_Params_Overview.xlsx", {
        "Selected_Features": pd.DataFrame(feature_rows), "Model_Parameters": pd.DataFrame(parameter_rows),
    })
    aggregation = pd.DataFrame([
        ("Across Runs", f"Mean and sample SD (n−1) of the {run_mean['Seed'].nunique()} run-level means "
                        f"for each phase and model. Each run mean weights its {CV_SPLITS} outer folds equally."),
        ("Across Folds", f"Mean and sample SD (n−1) of all {len(results)} outer-fold metrics for each phase and model."),
        ("Run Means", f"{CV_SPLITS} outer-fold metrics averaged within each seed and model."),
        ("Labels", "Levels 1–2 map to low workload (0) and levels 3–4 map to high workload (1). "
                   "Precision, recall, F1 and AUC use high workload as the positive class."),
    ], columns=["Item", "Definition"])
    write_workbook(output / "Global_Performance_Mean_SD.xlsx", {
        "Across Runs": metric_summary(run_mean, "Runs"), "Across Folds": metric_summary(folds, "Outer_Folds"),
        "Run Means": run_mean, "Definitions": aggregation,
    })
    run_timing = timing.groupby(["Seed", "Phase", "Model"], sort=False, as_index=False).agg(
        Outer_Folds=("Outer_Fold", "size"), Test_Trials=("Test_Trials", "sum"),
        Single_Trial_Median_ms=("Single_Trial_Median_ms", "median"),
        Run_Batch_Total_ms=("Fold_Batch_Median_ms", "sum"),
    )
    write_workbook(output / "Prediction_Times.xlsx", {
        "By Run": run_timing, "By Outer Fold": timing,
        "Benchmark Setup": pd.DataFrame(environment.items(), columns=["Setting", "Value"]),
    })


def save_figures(results, y, output):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 12, "figure.dpi": 300, "savefig.dpi": 300})
    colors = sns.color_palette("colorblind", len(MODELS))
    observed = np.concatenate([y[split["test_rows"]] for split, _ in results])
    for phase in PHASES:
        names = (*MODELS, "Stacking")
        predictions = {name: np.concatenate([rows[phase][name]["prediction"] for _, rows in results])
                       for name in names}
        probabilities = {name: np.concatenate([rows[phase][name]["probability"] for _, rows in results])
                         for name in names}
        phase_slug = phase.replace(" ", "_")
        figure, axis = plt.subplots(figsize=(10, 8))
        ranked = sorted(MODELS, key=lambda name: roc_auc_score(observed, probabilities[name]), reverse=True)
        for name, color in zip([*ranked, "Stacking"], [*colors, "black"], strict=True):
            probability = probabilities[name]
            fpr, tpr, _ = roc_curve(observed, probability)
            axis.plot(fpr, tpr, color=color, linestyle="--" if name == "Stacking" else "-",
                      label=f"{name} (AUC = {roc_auc_score(observed, probability):.3f})")
        axis.plot([0, 1], [0, 1], ":", color="gray")
        axis.set(xlabel="False positive rate", ylabel="True positive rate",
                 title=f"ROC analysis across held-out predictions | {phase}")
        axis.grid(alpha=0.35)
        axis.legend(loc="lower right")
        atomic_write(output / f"ROC_Comparison_{phase_slug}.png", lambda path: figure.savefig(path, bbox_inches="tight"))
        plt.close(figure)

        n_rows = math.ceil(len(names) / 3)
        figure, axes = plt.subplots(n_rows, 3, figsize=(16, 4.2 * n_rows), layout="constrained")
        for axis, name in zip(axes.flat, names):
            matrix = confusion_matrix(observed, predictions[name], labels=[0, 1], normalize="true")
            sns.heatmap(matrix, annot=True, fmt=".1%", cmap="Blues", cbar=False, ax=axis,
                        xticklabels=["Low", "High"], yticklabels=["Low", "High"], vmin=0, vmax=1)
            axis.set(title=name, xlabel="Predicted workload", ylabel="True workload")
        for axis in axes.flat[len(names):]:
            axis.set_axis_off()
        figure.suptitle(f"Confusion matrices across held-out predictions | {phase}")
        atomic_write(output / f"CM_Grid_{phase_slug}.png", lambda path: figure.savefig(path, bbox_inches="tight"))
        plt.close(figure)


def read_workbook(payload):
    dataset = pd.read_excel(BytesIO(payload))
    y = dataset["level"].map({1: 0, 2: 0, 3: 1, 4: 1})
    if y.isna().any() or dataset["Subject"].isna().any():
        raise ValueError("Each trial needs a pilot ID and a workload level from 1 to 4.")
    features = dataset.drop(columns=["Subject", "level", "EXPERIENCE"], errors="ignore")
    X = features.to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("The imputed workbook must contain finite numeric predictors.")
    return X, y.to_numpy(dtype=int), dataset["Subject"].astype(str).to_numpy(), tuple(features.columns)


def run_study(args):
    start_seed = getattr(args, "start_seed", SEEDS[0])
    checkpoint_path = args.output / "Checkpoints.sqlite3"
    if start_seed > SEEDS[0] and not checkpoint_path.is_file():
        raise FileNotFoundError(f"--start-seed {start_seed} requires existing checkpoints at {checkpoint_path}.")
    payload = args.data.read_bytes()
    X, y, groups, columns = read_workbook(payload)
    manifest = outer_splits(y, groups)
    packages = {name: version(name) for name in PACKAGES}
    identity = {"source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "workbook_sha256": sha256(payload).hexdigest(), "seeds": list(SEEDS), "cv_splits": CV_SPLITS,
                "bayes_iterations": BAYES_N_ITER, "bayes_initial_points": BAYES_INITIAL_POINTS,
                "threads": args.threads, "python": platform.python_version(), "packages": packages,
                "split_sha256": sha256(encode(manifest).encode()).hexdigest()}
    # Match the exact five-seed script and its original partitions before upgrading the checkpoint.
    legacy_manifest = [split for split in manifest if split["seed"] in FIVE_SEED_RUNS]
    legacy_identity = {**identity, "source_sha256": FIVE_SEED_SOURCE_SHA256, "seeds": list(FIVE_SEED_RUNS),
                       "split_sha256": sha256(encode(legacy_manifest).encode()).hexdigest()}
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with lock_run(args.output / ".run.lock"), threadpool_limits(limits=args.threads):
        with closing(sqlite3.connect(checkpoint_path)) as db:
            checkpoints = Checkpoints(db, identity, legacy_identity)
            (args.output / "models").mkdir(exist_ok=True)
            study = Study(X, y, columns, args.output, checkpoints, args.threads)
            results = [(split, study.restore_fold(split["seed"], split["outer_fold"]))
                       for split in manifest if split["seed"] < start_seed]
            if results:
                print(f"Loaded {len(results)} outer folds for completed seeds before {start_seed}.", flush=True)
            for name, content in (("Run_Config.json", identity), ("Split_Manifest.json", manifest)):
                atomic_write(args.output / name, lambda path: path.write_text(
                    json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8"))
            for seed in SEEDS[SEEDS.index(start_seed):]:
                print(f"Repetition {seed}/{len(SEEDS)}", flush=True)
                splits = [split for split in manifest if split["seed"] == seed]
                folds = [(np.asarray(split["train_rows"]), np.asarray(split["test_rows"])) for split in splits]
                run = {phase: study.run_phase(seed, phase, folds) for phase in PHASES}
                results.extend((split, {phase: run[phase][i] for phase in PHASES}) for i, split in enumerate(splits))
            timing = benchmark_predictions(results, X, args.output)
            save_reports(results, timing, benchmark_environment(args.threads, packages), y, args.output)
        save_figures(results, y, args.output)
    print(f"Completed {len(manifest)} outer folds. Results saved in {args.output}", flush=True)


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=directory / "DATASET_imputed.xlsx")
    parser.add_argument("--output", type=Path, default=directory / "IJISA_Comparative_Results")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per estimator (default: 1)")
    parser.add_argument("--start-seed", type=int, choices=SEEDS, default=SEEDS[0],
                        help=f"first seed to train through seed {SEEDS[-1]} (default: %(default)s). "
                             "Earlier seeds require completed checkpoints.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    run_study(args)


if __name__ == "__main__":
    main()
