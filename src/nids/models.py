"""Model zoo. Every model is a full pipeline, so anything learned from data
(oversampling, scaling) is fitted on the training fold only."""
from collections import Counter

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier

SEED = 42


def random_forest():
    return RandomForestClassifier(n_estimators=150, min_samples_leaf=1, n_jobs=-1, random_state=SEED)


def xgboost():
    return XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.9,
                         colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=SEED)


def lightgbm():
    # A smaller learning rate and min_child_samples=5 keep multi-class training stable when
    # some classes have only ~10 samples (lr=0.1 with the defaults diverged: macro-F1 0.17).
    return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=5,
                          subsample=0.9, subsample_freq=1, colsample_bytree=0.8, n_jobs=-1,
                          random_state=SEED, verbose=-1)


def soft_voting():
    """Soft voting = average of the predicted class probabilities of RF and XGBoost.
    (LightGBM is left out: its multi-class training was unstable on this data, see README.)"""
    return VotingClassifier([("rf", random_forest()), ("xgb", xgboost())], voting="soft", n_jobs=1)


class RareClassSMOTE(SMOTE):
    """SMOTE that only boosts *rare* classes (below `min_count` samples) up to `min_count`,
    and adapts k_neighbors to the smallest class, so it also works with 10-sample classes."""

    def __init__(self, min_count=1000, random_state=SEED):
        super().__init__(random_state=random_state)
        self.min_count = min_count

    def fit_resample(self, X, y):
        counts = Counter(y)
        rare = {c: self.min_count for c, n in counts.items() if 1 < n < self.min_count}
        if not rare:
            return X, y
        self.sampling_strategy = rare
        self.k_neighbors = max(1, min(5, min(counts[c] for c in rare) - 1))
        return super().fit_resample(X, y)


def with_smote(model):
    return Pipeline([("smote", RareClassSMOTE()), ("model", model)])


MODELS = {
    "RF": random_forest,
    "XGBoost": xgboost,
    "Voting": soft_voting,
    "RF+SMOTE": lambda: with_smote(random_forest()),
}
