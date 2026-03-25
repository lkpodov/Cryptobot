from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, List
import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

from cryptobot.utils import filter_kwargs_by_signature


def _has_xgboost() -> bool:
    try:
        import xgboost  # noqa
        return True
    except Exception:
        return False


def _has_lightgbm() -> bool:
    try:
        import lightgbm  # noqa
        return True
    except Exception:
        return False


@dataclass
class FitResult:
    model: Any
    n_classes: int
    feature_names: List[str]


class ProbModel:
    """Thin wrapper around a probabilistic classifier."""

    name: str

    def fit(self, X, y, X_val=None, y_val=None) -> FitResult:
        raise NotImplementedError

    def predict_proba(self, X) -> np.ndarray:
        raise NotImplementedError

    def feature_importance(self) -> Optional[np.ndarray]:
        return None

    @staticmethod
    def _predict_proba_safely(model: Any, X) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X has feature names, but .* was fitted without feature names",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names, but .* was fitted with feature names",
                category=UserWarning,
            )
            return model.predict_proba(X)


class LogisticRegressionModel(ProbModel):
    def __init__(self, cfg: Dict[str, Any], n_classes: int, feature_names: List[str]):
        self.name = "logreg"
        self.cfg = cfg
        self.n_classes = n_classes
        self.feature_names = feature_names
        self.pipeline: Optional[Pipeline] = None

    def fit(self, X, y, X_val=None, y_val=None) -> FitResult:
        C = float(self.cfg.get("C", 1.0))
        max_iter = int(self.cfg.get("max_iter", 2000))
        solver = "lbfgs"

        # scikit-learn has been deprecating/removing some LogisticRegression kwargs over time.
        # Be defensive so the project keeps running across versions.
        kwargs: Dict[str, Any] = dict(C=C, max_iter=max_iter, solver=solver)
        kwargs = filter_kwargs_by_signature(LogisticRegression, kwargs)

        clf = LogisticRegression(**kwargs)

        self.pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
        self.pipeline.fit(X, y)
        return FitResult(model=self.pipeline, n_classes=self.n_classes, feature_names=self.feature_names)

    def predict_proba(self, X) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Model not fitted")
        return self._predict_proba_safely(self.pipeline, X)

    def feature_importance(self) -> Optional[np.ndarray]:
        if self.pipeline is None:
            return None
        clf = self.pipeline.named_steps.get("clf")
        if clf is None:
            return None
        if hasattr(clf, "coef_"):
            coefs = np.abs(clf.coef_)
            if coefs.ndim == 2:
                return coefs.mean(axis=0)
            return coefs
        return None


class XGBoostModel(ProbModel):
    def __init__(self, cfg: Dict[str, Any], n_classes: int, feature_names: List[str]):
        self.name = "xgboost" if _has_xgboost() else "hgb_xgb_fallback"
        self.cfg = cfg
        self.n_classes = n_classes
        self.feature_names = feature_names
        self.model = None
        self.use_xgb = _has_xgboost()

    def fit(self, X, y, X_val=None, y_val=None) -> FitResult:
        if self.use_xgb:
            from xgboost import XGBClassifier

            params = dict(
                n_estimators=int(self.cfg.get("n_estimators", 800)),
                learning_rate=float(self.cfg.get("learning_rate", 0.05)),
                max_depth=int(self.cfg.get("max_depth", 5)),
                subsample=float(self.cfg.get("subsample", 0.8)),
                colsample_bytree=float(self.cfg.get("colsample_bytree", 0.8)),
                reg_lambda=float(self.cfg.get("reg_lambda", 1.0)),
                min_child_weight=float(self.cfg.get("min_child_weight", 1.0)),
                random_state=int(self.cfg.get("random_state", 42)),
                tree_method=str(self.cfg.get("tree_method", "hist")),
                eval_metric="logloss" if self.n_classes == 2 else "mlogloss",
            )
            if self.n_classes > 2:
                params["objective"] = "multi:softprob"
                params["num_class"] = self.n_classes
            else:
                params["objective"] = "binary:logistic"

            model = XGBClassifier(**params)

            if X_val is not None and y_val is not None:
                es = int(self.cfg.get("early_stopping_rounds", 50))
                fit_kwargs = dict(eval_set=[(X_val, y_val)], verbose=False)
                try:
                    # xgboost<2.0 supported early_stopping_rounds in fit
                    model.fit(X, y, early_stopping_rounds=es, **fit_kwargs)
                except TypeError:
                    # xgboost>=2.0 removed early_stopping_rounds from fit; set it on the estimator instead
                    try:
                        model.set_params(early_stopping_rounds=es)
                    except Exception:
                        pass
                    model.fit(X, y, **fit_kwargs)
            else:
                model.fit(X, y)

            self.model = model
        else:
            # Fallback: HistGradientBoostingClassifier
            max_depth = int(self.cfg.get("max_depth", 6))
            lr = float(self.cfg.get("learning_rate", 0.05))
            max_iter = int(self.cfg.get("n_estimators", 500))
            model = HistGradientBoostingClassifier(
                learning_rate=lr,
                max_depth=max_depth,
                max_iter=max_iter,
                random_state=int(self.cfg.get("random_state", 42)),
            )
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", model),
            ])
            pipe.fit(X, y)
            self.model = pipe

        return FitResult(model=self.model, n_classes=self.n_classes, feature_names=self.feature_names)

    def predict_proba(self, X) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted")
        return self._predict_proba_safely(self.model, X)

    def feature_importance(self) -> Optional[np.ndarray]:
        if self.model is None:
            return None
        m = self.model
        if hasattr(m, "feature_importances_"):
            return np.asarray(m.feature_importances_)
        # Pipeline fallback
        if isinstance(m, Pipeline):
            clf = m.named_steps.get("clf")
            if clf is not None and hasattr(clf, "feature_importances_"):
                return np.asarray(clf.feature_importances_)
        return None


class LightGBMModel(ProbModel):
    def __init__(self, cfg: Dict[str, Any], n_classes: int, feature_names: List[str]):
        self.name = "lightgbm" if _has_lightgbm() else "hgb_lgbm_fallback"
        self.cfg = cfg
        self.n_classes = n_classes
        self.feature_names = feature_names
        self.model = None
        self.use_lgbm = _has_lightgbm()

    def fit(self, X, y, X_val=None, y_val=None) -> FitResult:
        if self.use_lgbm:
            import lightgbm as lgb

            params = dict(
                n_estimators=int(self.cfg.get("n_estimators", 2000)),
                learning_rate=float(self.cfg.get("learning_rate", 0.02)),
                num_leaves=int(self.cfg.get("num_leaves", 63)),
                max_depth=int(self.cfg.get("max_depth", -1)),
                subsample=float(self.cfg.get("subsample", 0.8)),
                colsample_bytree=float(self.cfg.get("colsample_bytree", 0.8)),
                reg_lambda=float(self.cfg.get("reg_lambda", 0.0)),
                min_child_samples=int(self.cfg.get("min_child_samples", 50)),
                random_state=int(self.cfg.get("random_state", 42)),
                # Less console noise + slightly more stable runtime on many machines
                verbosity=-1,
                verbose=-1,
                force_col_wise=True,
            )

            if self.n_classes > 2:
                params["objective"] = "multiclass"
                params["num_class"] = self.n_classes
            else:
                params["objective"] = "binary"

            model = lgb.LGBMClassifier(**params)

            if X_val is not None and y_val is not None:
                es = int(self.cfg.get("early_stopping_rounds", 100))
                model.fit(
                    X, y,
                    eval_set=[(X_val, y_val)],
                    eval_metric="logloss",
                    callbacks=[lgb.early_stopping(es, verbose=False)]
                )
            else:
                model.fit(X, y)

            self.model = model
        else:
            # Fallback: HistGradientBoostingClassifier with different defaults
            max_depth = int(self.cfg.get("max_depth", 8))
            lr = float(self.cfg.get("learning_rate", 0.03))
            max_iter = int(self.cfg.get("n_estimators", 800))
            model = HistGradientBoostingClassifier(
                learning_rate=lr,
                max_depth=max_depth,
                max_iter=max_iter,
                random_state=int(self.cfg.get("random_state", 42)),
            )
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", model),
            ])
            pipe.fit(X, y)
            self.model = pipe

        return FitResult(model=self.model, n_classes=self.n_classes, feature_names=self.feature_names)

    def predict_proba(self, X) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted")
        return self._predict_proba_safely(self.model, X)

    def feature_importance(self) -> Optional[np.ndarray]:
        if self.model is None:
            return None
        m = self.model
        if hasattr(m, "feature_importances_"):
            return np.asarray(m.feature_importances_)
        if isinstance(m, Pipeline):
            clf = m.named_steps.get("clf")
            if clf is not None and hasattr(clf, "feature_importances_"):
                return np.asarray(clf.feature_importances_)
        return None


def make_models(cfg: Dict[str, Any], n_classes: int, feature_names: List[str]) -> List[ProbModel]:
    models_cfg = cfg["modeling"]["models"]
    out: List[ProbModel] = []
    if models_cfg.get("logistic_regression", {}).get("enabled", True):
        out.append(LogisticRegressionModel(models_cfg["logistic_regression"], n_classes, feature_names))
    if models_cfg.get("xgboost", {}).get("enabled", True):
        out.append(XGBoostModel(models_cfg["xgboost"], n_classes, feature_names))
    if models_cfg.get("lightgbm", {}).get("enabled", True):
        out.append(LightGBMModel(models_cfg["lightgbm"], n_classes, feature_names))
    return out
