"""Local JSON-backed model registry with versioning and safe promotion."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib

from src import (
    ARTIFACTS_MODELS_DIR,
    PREPROCESSOR_PATH,
    PROJECT_ROOT,
    REGISTRY_PATH,
    ensure_directories,
)


def _default_registry() -> Dict[str, Any]:
    return {"active_version": None, "versions": []}


def load_registry(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load model registry JSON or initialize empty registry."""
    ensure_directories()
    registry_path = registry_path or REGISTRY_PATH
    if not registry_path.exists():
        return _default_registry()
    with open(registry_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "versions" not in data:
        data["versions"] = []
    if "active_version" not in data:
        data["active_version"] = None
    return data


def save_registry(registry: Dict[str, Any], registry_path: Optional[Path] = None) -> None:
    """Persist model registry JSON."""
    ensure_directories()
    registry_path = registry_path or REGISTRY_PATH
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)


def _score_tuple(metrics: Dict[str, Any]) -> Tuple[float, float]:
    """Primary ranking key: F1-score, tie-breaker: ROC-AUC."""
    f1 = float(metrics.get("f1_score") or 0.0)
    auc = float(metrics.get("roc_auc") or 0.0)
    return (f1, auc)


def resolve_artifact_path(path: str | Path) -> Path:
    """Resolve registry artifacts across machines when stored paths are stale."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate

    artifact_name = Path(str(path).replace("\\", "/")).name
    portable_candidate = ARTIFACTS_MODELS_DIR / artifact_name
    if portable_candidate.is_file():
        return portable_candidate
    return candidate


def _portable_artifact_path(path: str | Path) -> str:
    """Store project artifacts relative to the project root when possible."""
    artifact_path = Path(path)
    try:
        return artifact_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def get_active_model_entry(registry_path: Path = REGISTRY_PATH) -> Optional[Dict[str, Any]]:
    """Return metadata entry for the currently active model version."""
    reg = load_registry(registry_path)
    active_ver = reg.get("active_version")
    if not active_ver:
        return None
    for entry in reg["versions"]:
        if entry["version"] == active_ver:
            return entry
    return None


def list_model_versions(registry_path: Path = REGISTRY_PATH) -> List[Dict[str, Any]]:
    """Return all registered model versions ordered newest-first."""
    reg = load_registry(registry_path)
    return list(reversed(reg["versions"]))


def register_model_version(
    model_name: str,
    model_key: str,
    metrics: Dict[str, Any],
    params: Dict[str, Any],
    artifact_path: str | Path,
    preprocessor_path: str | Path = PREPROCESSOR_PATH,
    mlflow_run_id: Optional[str] = None,
    auto_promote: bool = True,
    min_f1_improvement: float = 0.0,
    registry_path: Path = REGISTRY_PATH,
) -> Tuple[Dict[str, Any], bool]:
    """Register a trained model version and safely promote only if it does not degrade F1."""
    reg = load_registry(registry_path)
    next_num = len(reg["versions"]) + 1
    version_tag = f"v{next_num}"

    active_entry = get_active_model_entry(registry_path)
    promoted = False
    reason = "Registered as archived candidate."

    if auto_promote:
        if active_entry is None:
            promoted = True
            reason = "Promoted as initial active production model."
        else:
            new_f1 = float(metrics.get("f1_score") or 0.0)
            old_f1 = float(active_entry["metrics"].get("f1_score") or 0.0)
            new_auc = float(metrics.get("roc_auc") or 0.0)
            old_auc = float(active_entry["metrics"].get("roc_auc") or 0.0)

            if new_f1 > old_f1 + min_f1_improvement or (
                abs(new_f1 - old_f1) <= 1e-6 and new_auc > old_auc
            ):
                promoted = True
                reason = (
                    f"Promoted: F1 {new_f1:.4f} (AUC {new_auc:.4f}) outperformed "
                    f"active {active_entry['version']} F1 {old_f1:.4f} (AUC {old_auc:.4f})."
                )
            else:
                promoted = False
                reason = (
                    f"Kept archived: F1 {new_f1:.4f} did not beat active "
                    f"{active_entry['version']} F1 {old_f1:.4f}."
                )

    if promoted:
        for entry in reg["versions"]:
            if entry["status"] == "active":
                entry["status"] = "archived"
        reg["active_version"] = version_tag

    new_entry = {
        "version": version_tag,
        "version_num": next_num,
        "model_name": model_name,
        "model_key": model_key,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "params": params,
        "artifact_path": _portable_artifact_path(artifact_path),
        "preprocessor_path": _portable_artifact_path(preprocessor_path),
        "mlflow_run_id": mlflow_run_id,
        "status": "active" if promoted else "archived",
        "promotion_reason": reason,
    }
    reg["versions"].append(new_entry)
    save_registry(reg, registry_path)
    return new_entry, promoted


def promote_model_version(
    version: str,
    allow_downgrade: bool = False,
    registry_path: Path = REGISTRY_PATH,
) -> Tuple[bool, str]:
    """Promote a specific registered version to active with safety guard against worse models."""
    reg = load_registry(registry_path)
    target_entry = next((v for v in reg["versions"] if v["version"] == version), None)
    if target_entry is None:
        return False, f"Model version '{version}' not found in registry."

    artifact_path = resolve_artifact_path(target_entry["artifact_path"])
    if not artifact_path.exists():
        return False, f"Artifact missing for '{version}': {artifact_path}"

    current_active = get_active_model_entry(registry_path)
    if current_active and current_active["version"] == version:
        return True, f"Model '{version}' is already active."

    if current_active and not allow_downgrade:
        if _score_tuple(target_entry["metrics"]) < _score_tuple(current_active["metrics"]):
            return (
                False,
                f"Safe promotion blocked: {version} (F1={target_entry['metrics'].get('f1_score')}) "
                f"is worse than active {current_active['version']} "
                f"(F1={current_active['metrics'].get('f1_score')}).",
            )

    for entry in reg["versions"]:
        if entry["status"] == "active":
            entry["status"] = "archived"
    target_entry["status"] = "active"
    target_entry["promotion_reason"] = f"Promoted to active at {datetime.now(timezone.utc).isoformat()}."
    reg["active_version"] = version
    save_registry(reg, registry_path)
    return True, f"Successfully promoted {version} ({target_entry['model_name']}) to active."


def get_best_registered_version(registry_path: Path = REGISTRY_PATH) -> Optional[Dict[str, Any]]:
    """Return the highest-F1 registered version."""
    reg = load_registry(registry_path)
    if not reg["versions"]:
        return None
    return max(reg["versions"], key=lambda v: _score_tuple(v["metrics"]))


def load_active_model(registry_path: Path = REGISTRY_PATH) -> Tuple[Any, Dict[str, Any]]:
    """Load the active model binary and its registry metadata."""
    entry = get_active_model_entry(registry_path)
    if entry is None:
        raise FileNotFoundError("No active model found in model registry. Train models first.")
    model_path = resolve_artifact_path(entry["artifact_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Active model artifact not found at {model_path}")
    return joblib.load(model_path), entry
