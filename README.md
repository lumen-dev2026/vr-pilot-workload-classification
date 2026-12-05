https://github.com/lumen-dev2026/vr-pilot-workload-classification/releases/tag/v1.0.0

# Fitted models for VR pilot workload classification

Download `IJISA_Fitted_Models.zip` from the GitHub Releases page and extract it. The archive contains 1,800 fitted artifacts from 10 repetitions of five pilot-grouped folds, covering four feature settings and nine classifiers.

## Find a model

Open `model_manifest.json` and locate the classifier, feature setting, repetition seed and fold. Each entry gives the artifact path, the selected predictor names in order and the saved hyperparameters. Stacking entries also list the five required base models in the order expected by the meta-learner. Each artifact represents a specific fold fit from the study.

## Load a fitted pipeline

Use Python and the dependency versions recorded in `Run_Config.json`. For artifacts serialized with classes under `__main__`, run the following as a Python script from the extracted directory. Import the custom classes before loading the file. Load joblib files only from sources you trust.

```python
import json
from pathlib import Path
import joblib
from IJISA_VF_Classification_Comparative_Study import (
    ArrayLGBMClassifier, NeuralClassifier, TabularTransformer, OrderedFeatureCNN,
)

manifest = json.loads(Path("model_manifest.json").read_text(encoding="utf-8"))
entry = next(r for r in manifest if
             (r["seed"], r["fold"], r["feature_setting"], r["model"])
             == (1, 1, "RFECV", "GradientBoosting"))
bundle = joblib.load(entry["file"])
# trial_features is a pandas DataFrame of precomputed, imputed trial descriptors.
# Run the following once trial_features has been prepared:
# probabilities = bundle["model"].predict_proba(
#     trial_features.loc[:, entry["predictors"]].to_numpy()
# )[:, 1]
```

For stacking, build one higher-demand probability column per base pipeline using that base model's ordered predictors. Pass the five columns to the saved stacker's classifier in the order listed in the stacking manifest entry. Higher demand is class 1.

## Data access

The models take engineered trial descriptors as inputs. Source recordings are available through controlled access on [PhysioNet](https://physionet.org/content/virtual-reality-piloting/1.0.0/).
