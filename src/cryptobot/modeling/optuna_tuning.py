from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import log_loss

try:
    import optuna
except Exception:  # pragma: no cover
    optuna = None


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


def tune_xgboost_binary(
    X_train,
    y_train,
    X_val,
    y_val,
    base_cfg: Dict[str, Any],
    n_trials: int,
    timeout_sec: int,
    logger=None,
) -> Dict[str, Any]:
    if optuna is None:
        if logger:
            logger.warning("Optuna not installed; skipping tuning.")
        return base_cfg

    use_xgb = _has_xgboost()
    if not use_xgb:
        if logger:
            logger.warning("xgboost not installed; skipping XGBoost tuning (will use fallback).")

    def objective(trial):
        cfg = dict(base_cfg)
        cfg["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
        cfg["max_depth"] = trial.suggest_int("max_depth", 3, 8)
        cfg["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
        cfg["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.6, 1.0)
        cfg["reg_lambda"] = trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)
        cfg["min_child_weight"] = trial.suggest_float("min_child_weight", 0.5, 10.0, log=True)
        cfg["n_estimators"] = int(trial.suggest_int("n_estimators", 300, 2000))
        # Fit quickly and compute logloss on val
        if use_xgb:
            from xgboost import XGBClassifier
            model = XGBClassifier(
                n_estimators=int(cfg["n_estimators"]),
                learning_rate=float(cfg["learning_rate"]),
                max_depth=int(cfg["max_depth"]),
                subsample=float(cfg["subsample"]),
                colsample_bytree=float(cfg["colsample_bytree"]),
                reg_lambda=float(cfg["reg_lambda"]),
                min_child_weight=float(cfg["min_child_weight"]),
                random_state=int(cfg.get("random_state", 42)),
                tree_method=str(cfg.get("tree_method", "hist")),
                eval_metric="logloss",
                objective="binary:logistic",
            )
            es = int(cfg.get("early_stopping_rounds", 50))
            fit_kwargs = dict(eval_set=[(X_val, y_val)], verbose=False)
            try:
                # xgboost<2.0 supported early_stopping_rounds in fit
                model.fit(X_train, y_train, early_stopping_rounds=es, **fit_kwargs)
            except TypeError:
                # xgboost>=2.0 removed early_stopping_rounds from fit; set it on the estimator instead
                try:
                    model.set_params(early_stopping_rounds=es)
                except Exception:
                    pass
                model.fit(X_train, y_train, **fit_kwargs)
            p = model.predict_proba(X_val)[:, 1]
        else:
            # No tuning for fallback
            return float("inf")
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return log_loss(y_val, np.column_stack([1 - p, p]))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=int(n_trials), timeout=int(timeout_sec))
    best = dict(base_cfg)
    best.update(study.best_params)
    best["n_estimators"] = int(best["n_estimators"])
    if logger:
        logger.info(f"XGBoost tuning best: {study.best_value:.5f} params={study.best_params}")
    return best


def tune_lightgbm_binary(
    X_train,
    y_train,
    X_val,
    y_val,
    base_cfg: Dict[str, Any],
    n_trials: int,
    timeout_sec: int,
    logger=None,
) -> Dict[str, Any]:
    if optuna is None:
        if logger:
            logger.warning("Optuna not installed; skipping tuning.")
        return base_cfg

    use_lgbm = _has_lightgbm()
    if not use_lgbm:
        if logger:
            logger.warning("lightgbm not installed; skipping LightGBM tuning (will use fallback).")

    def objective(trial):
        cfg = dict(base_cfg)
        cfg["learning_rate"] = trial.suggest_float("learning_rate", 0.005, 0.2, log=True)
        cfg["num_leaves"] = trial.suggest_int("num_leaves", 15, 255)
        cfg["min_child_samples"] = trial.suggest_int("min_child_samples", 10, 200)
        cfg["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
        cfg["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.6, 1.0)
        cfg["reg_lambda"] = trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)
        cfg["max_depth"] = trial.suggest_int("max_depth", -1, 12)
        cfg["n_estimators"] = int(trial.suggest_int("n_estimators", 500, 4000))

        if use_lgbm:
            import lightgbm as lgb
            model = lgb.LGBMClassifier(
                n_estimators=int(cfg["n_estimators"]),
                learning_rate=float(cfg["learning_rate"]),
                num_leaves=int(cfg["num_leaves"]),
                max_depth=int(cfg["max_depth"]),
                subsample=float(cfg["subsample"]),
                colsample_bytree=float(cfg["colsample_bytree"]),
                reg_lambda=float(cfg["reg_lambda"]),
                min_child_samples=int(cfg["min_child_samples"]),
                random_state=int(cfg.get("random_state", 42)),
                objective="binary",
            )
            es = int(cfg.get("early_stopping_rounds", 100))
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="logloss",
                callbacks=[lgb.early_stopping(es, verbose=False)]
            )
            p = model.predict_proba(X_val)[:, 1]
        else:
            return float("inf")

        p = np.clip(p, 1e-6, 1 - 1e-6)
        return log_loss(y_val, np.column_stack([1 - p, p]))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=int(n_trials), timeout=int(timeout_sec))
    best = dict(base_cfg)
    best.update(study.best_params)
    best["n_estimators"] = int(best["n_estimators"])
    if logger:
        logger.info(f"LightGBM tuning best: {study.best_value:.5f} params={study.best_params}")
    return best