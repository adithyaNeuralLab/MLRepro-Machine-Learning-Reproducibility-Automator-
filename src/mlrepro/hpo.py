"""Hyperparameter optimization integrations (Optuna, Scikit-learn SearchCV, Ray Tune, Hyperopt)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .models import to_json_safe


class MLReproOptunaCallback:
    """Optuna callback that logs every trial's parameters, state, and value into an ExperimentTracker."""

    def __init__(self, tracker: Any, metric_name: str = "objective") -> None:
        self.tracker = tracker
        self.metric_name = metric_name

    def __call__(self, study: Any, trial: Any) -> None:
        state_name = getattr(trial.state, "name", str(trial.state))
        if trial.value is not None:
            self.tracker.log_metric(
                self.metric_name,
                trial.value,
                step=trial.number,
                split="hpo",
            )
        trials_log = self.tracker.record.hyperparameters.setdefault("_hpo_trials", [])
        trials_log.append(
            to_json_safe(
                {
                    "trial_number": trial.number,
                    "state": state_name,
                    "value": trial.value,
                    "params": trial.params,
                }
            )
        )


def log_optuna_study(
    study: Any,
    tracker: Any,
    search_space: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Record complete Optuna study trials, pruning decisions, search space, and best parameters."""
    trials = []
    pruned_count = 0
    for t in study.trials:
        state_name = getattr(t.state, "name", str(t.state))
        if state_name == "PRUNED":
            pruned_count += 1
        trials.append(
            to_json_safe(
                {
                    "number": t.number,
                    "state": state_name,
                    "value": t.value,
                    "params": t.params,
                    "distributions": {k: repr(v) for k, v in (t.distributions or {}).items()},
                }
            )
        )

    best_params = None
    best_value = None
    try:
        best_params = to_json_safe(study.best_params)
        best_value = float(study.best_value)
    except Exception:
        pass

    summary = {
        "framework": "optuna",
        "study_name": getattr(study, "study_name", None),
        "direction": str(getattr(study, "direction", "")),
        "num_trials": len(trials),
        "pruned_trials": pruned_count,
        "best_value": best_value,
        "best_params": best_params,
        "search_space": to_json_safe(search_space or {}),
        "trials": trials,
    }
    tracker.log_param("_hpo", summary)
    if best_params:
        tracker.log_hyperparameters(best_params, prefix="best")
    if best_value is not None:
        tracker.log_metric("hpo_best_value", best_value, split="eval")
    return summary


def log_sklearn_search(search_cv: Any, tracker: Any) -> Dict[str, Any]:
    """Record Scikit-learn GridSearchCV / RandomizedSearchCV search space, cv results, and best config."""
    param_space = getattr(search_cv, "param_grid", None) or getattr(
        search_cv, "param_distributions", None
    )
    best_params = to_json_safe(getattr(search_cv, "best_params_", None))
    best_score = getattr(search_cv, "best_score_", None)

    cv_summary: List[Dict[str, Any]] = []
    cv_results = getattr(search_cv, "cv_results_", None)
    if isinstance(cv_results, dict) and "params" in cv_results:
        for idx, p in enumerate(cv_results["params"]):
            cv_summary.append(
                to_json_safe(
                    {
                        "params": p,
                        "mean_test_score": cv_results["mean_test_score"][idx]
                        if "mean_test_score" in cv_results
                        else None,
                        "std_test_score": cv_results["std_test_score"][idx]
                        if "std_test_score" in cv_results
                        else None,
                        "rank_test_score": int(cv_results["rank_test_score"][idx])
                        if "rank_test_score" in cv_results
                        else None,
                    }
                )
            )

    summary = {
        "framework": "sklearn",
        "search_type": type(search_cv).__name__,
        "search_space": to_json_safe(param_space),
        "best_score": float(best_score) if best_score is not None else None,
        "best_params": best_params,
        "num_candidates": len(cv_summary),
        "cv_results": cv_summary,
    }
    tracker.log_param("_hpo", summary)
    if isinstance(best_params, dict):
        tracker.log_hyperparameters(best_params, prefix="best")
    if best_score is not None:
        tracker.log_metric("cv_best_score", float(best_score), split="eval")
    return summary


def log_ray_tune_results(result_grid: Any, tracker: Any) -> Dict[str, Any]:
    """Record Ray Tune ResultGrid / ExperimentAnalysis metadata."""
    best = result_grid.get_best_result() if hasattr(result_grid, "get_best_result") else None
    summary = {
        "framework": "ray_tune",
        "best_config": to_json_safe(getattr(best, "config", None)),
        "best_metrics": to_json_safe(getattr(best, "metrics", None)),
        "num_results": len(result_grid) if hasattr(result_grid, "__len__") else None,
    }
    tracker.log_param("_hpo", summary)
    return summary


def log_hyperopt_trials(trials: Any, best: Dict[str, Any], tracker: Any) -> Dict[str, Any]:
    """Record Hyperopt Trials object and best parameter configuration."""
    raw_trials = getattr(trials, "trials", [])
    summary = {
        "framework": "hyperopt",
        "num_trials": len(raw_trials),
        "best_params": to_json_safe(best),
        "losses": [to_json_safe(t.get("result", {}).get("loss")) for t in raw_trials],
    }
    tracker.log_param("_hpo", summary)
    return summary
