"""Advanced dataset fingerprinting, drift monitoring, data quality, and leakage detection."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import to_json_safe


def _to_tabular(
    data: Any, columns: Optional[Sequence[str]] = None
) -> Tuple[List[str], List[List[Any]]]:
    """Normalize DataFrame, 2D NumPy array, or sequence of sequences/dicts into columns + rows."""
    mod = type(data).__module__
    if mod.startswith("pandas") and hasattr(data, "columns") and hasattr(data, "itertuples"):
        cols = [str(c) for c in data.columns]
        rows = [list(row) for row in data.to_numpy().tolist()]
        return cols, rows

    if mod.startswith("numpy") and hasattr(data, "tolist"):
        raw = data.tolist()
        if not raw:
            return list(columns or []), []
        if not isinstance(raw[0], list):
            raw = [[v] for v in raw]
        n_cols = len(raw[0])
        cols = [str(c) for c in columns] if columns else [f"f{i}" for i in range(n_cols)]
        return cols, raw

    if mod.startswith("torch") and hasattr(data, "detach"):
        raw = data.detach().cpu().tolist()
        if not raw:
            return list(columns or []), []
        if not isinstance(raw[0], list):
            raw = [[v] for v in raw]
        n_cols = len(raw[0])
        cols = [str(c) for c in columns] if columns else [f"f{i}" for i in range(n_cols)]
        return cols, raw

    if isinstance(data, (list, tuple)):
        if not data:
            return list(columns or []), []
        if isinstance(data[0], dict):
            cols = [str(c) for c in (columns or list(data[0].keys()))]
            rows = [[row.get(c) for c in cols] for row in data]
            return cols, rows
        if isinstance(data[0], (list, tuple)):
            n_cols = len(data[0])
            cols = [str(c) for c in columns] if columns else [f"f{i}" for i in range(n_cols)]
            return cols, [list(r) for r in data]
        cols = [str(columns[0])] if columns else ["f0"]
        return cols, [[v] for v in data]

    raise TypeError(f"Unsupported tabular dataset type: {type(data).__name__}")


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


def _as_float(val: Any) -> Optional[float]:
    if _is_missing(val) or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def _histogram(vals: List[float], bins: int = 10, bounds: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    if not vals:
        return {"edges": [], "counts": [], "probs": []}
    vmin, vmax = bounds if bounds is not None else (min(vals), max(vals))
    if vmax <= vmin:
        return {"edges": [vmin, vmax], "counts": [len(vals)], "probs": [1.0]}
    width = (vmax - vmin) / bins
    edges = [round(vmin + i * width, 8) for i in range(bins + 1)]
    counts = [0] * bins
    for v in vals:
        idx = int((v - vmin) / width)
        if idx >= bins:
            idx = bins - 1
        elif idx < 0:
            idx = 0
        counts[idx] += 1
    total = len(vals)
    probs = [round(c / total, 6) for c in counts]
    return {"edges": edges, "counts": counts, "probs": probs}


def _row_hash(row: Sequence[Any]) -> str:
    canonical = "|".join("NULL" if _is_missing(v) else repr(v) for v in row)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def advanced_fingerprint_dataset(
    data: Any,
    name: str = "dataset",
    columns: Optional[Sequence[str]] = None,
    sample_size: int = 256,
    bins: int = 10,
) -> Dict[str, Any]:
    """Compute column hashes, row sample hashes, feature statistics, and distribution signatures."""
    cols, rows = _to_tabular(data, columns=columns)
    n_rows = len(rows)
    n_cols = len(cols)

    row_hashes = [_row_hash(r) for r in rows]
    step = max(1, n_rows // max(1, sample_size)) if n_rows > sample_size else 1
    sampled_row_hashes = row_hashes[::step][:sample_size]

    column_hashes: Dict[str, str] = {}
    feature_stats: Dict[str, Dict[str, Any]] = {}
    distributions: Dict[str, Dict[str, Any]] = {}

    for col_idx, col_name in enumerate(cols):
        col_vals = [r[col_idx] if col_idx < len(r) else None for r in rows]
        col_hasher = hashlib.sha256()
        col_hasher.update(f"{col_name}|".encode("utf-8"))
        for v in col_vals:
            col_hasher.update(("NULL\n" if _is_missing(v) else f"{repr(v)}\n").encode("utf-8"))
        column_hashes[col_name] = col_hasher.hexdigest()

        missing_count = sum(1 for v in col_vals if _is_missing(v))
        non_missing = [v for v in col_vals if not _is_missing(v)]
        nums = [f for f in (_as_float(v) for v in non_missing) if f is not None]

        if len(nums) == len(non_missing) and nums:
            s_nums = sorted(nums)
            mean = sum(nums) / len(nums)
            var = sum((x - mean) ** 2 for x in nums) / max(1, len(nums))
            std = math.sqrt(var)
            q25 = _percentile(s_nums, 0.25)
            med = _percentile(s_nums, 0.50)
            q75 = _percentile(s_nums, 0.75)
            feature_stats[col_name] = {
                "type": "numeric",
                "count": len(nums),
                "missing": missing_count,
                "unique": len(set(nums)),
                "mean": round(mean, 6),
                "std": round(std, 6),
                "min": round(s_nums[0], 6),
                "q25": round(q25, 6),
                "median": round(med, 6),
                "q75": round(q75, 6),
                "max": round(s_nums[-1], 6),
            }
            distributions[col_name] = {
                "type": "histogram",
                **_histogram(nums, bins=bins),
            }
        else:
            counts = Counter(str(v) for v in non_missing)
            total_nm = max(1, len(non_missing))
            top = counts.most_common(10)
            feature_stats[col_name] = {
                "type": "categorical",
                "count": len(non_missing),
                "missing": missing_count,
                "unique": len(counts),
                "top_value": top[0][0] if top else None,
            }
            distributions[col_name] = {
                "type": "categorical",
                "top_frequencies": {k: round(v / total_nm, 6) for k, v in top},
            }

    overall_hash = hashlib.sha256(
        "\n".join(f"{c}:{column_hashes[c]}" for c in cols).encode("utf-8")
    ).hexdigest()

    return to_json_safe(
        {
            "name": name,
            "num_rows": n_rows,
            "num_columns": n_cols,
            "columns": cols,
            "overall_digest": overall_hash,
            "column_hashes": column_hashes,
            "sampled_row_hashes": sampled_row_hashes,
            "feature_stats": feature_stats,
            "distributions": distributions,
        }
    )


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = sum(a[i] * b[i] for i in range(n))
    na = math.sqrt(sum(a[i] * a[i] for i in range(n)))
    nb = math.sqrt(sum(b[i] * b[i] for i in range(n)))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def compare_dataset_versions(fp_a: Dict[str, Any], fp_b: Dict[str, Any]) -> Dict[str, Any]:
    """Compare two advanced dataset fingerprints using schema, hashes, row overlap, and distributions."""
    cols_a = set(fp_a.get("columns") or [])
    cols_b = set(fp_b.get("columns") or [])
    shared_cols = sorted(cols_a & cols_b)
    added_cols = sorted(cols_b - cols_a)
    removed_cols = sorted(cols_a - cols_b)

    hashes_a = fp_a.get("column_hashes") or {}
    hashes_b = fp_b.get("column_hashes") or {}
    matching_cols = [c for c in shared_cols if hashes_a.get(c) == hashes_b.get(c)]
    changed_cols = [c for c in shared_cols if hashes_a.get(c) != hashes_b.get(c)]

    rows_a = set(fp_a.get("sampled_row_hashes") or [])
    rows_b = set(fp_b.get("sampled_row_hashes") or [])
    union_rows = rows_a | rows_b
    row_jaccard = (len(rows_a & rows_b) / len(union_rows)) if union_rows else 1.0

    stats_a = fp_a.get("feature_stats") or {}
    stats_b = fp_b.get("feature_stats") or {}
    dist_a = fp_a.get("distributions") or {}
    dist_b = fp_b.get("distributions") or {}
    dist_sims: List[float] = []
    for c in shared_cols:
        sa = stats_a.get(c) or {}
        sb = stats_b.get(c) or {}
        if sa.get("type") == "numeric" and sb.get("type") == "numeric":
            scale = max(1e-9, abs(sa.get("std", 0.0)) + abs(sb.get("std", 0.0)) + abs(sa.get("mean", 0.0)) + abs(sb.get("mean", 0.0)))
            mean_sim = 1.0 / (1.0 + abs(sa.get("mean", 0.0) - sb.get("mean", 0.0)) / scale)
            std_sim = 1.0 / (1.0 + abs(sa.get("std", 0.0) - sb.get("std", 0.0)) / scale)
            dist_sims.append(0.5 * (mean_sim + std_sim))
        else:
            da = dist_a.get(c) or {}
            db = dist_b.get(c) or {}
            if da.get("type") == "histogram" and db.get("type") == "histogram":
                dist_sims.append(_cosine_similarity(da.get("probs", []), db.get("probs", [])))

    schema_sim = len(shared_cols) / max(1, len(cols_a | cols_b))
    col_jaccard = len(matching_cols) / max(1, len(cols_a | cols_b))
    dist_similarity = sum(dist_sims) / len(dist_sims) if dist_sims else col_jaccard
    overall_similarity = round(
        0.25 * schema_sim + 0.20 * col_jaccard + 0.30 * row_jaccard + 0.25 * dist_similarity,
        4,
    )

    return {
        "identical": fp_a.get("overall_digest") == fp_b.get("overall_digest"),
        "overall_similarity": overall_similarity,
        "schema_similarity": round(schema_sim, 4),
        "column_hash_match_ratio": round(col_jaccard, 4),
        "sampled_row_jaccard": round(row_jaccard, 4),
        "distribution_similarity": round(dist_similarity, 4),
        "added_columns": added_cols,
        "removed_columns": removed_cols,
        "changed_columns": changed_cols,
    }


def analyze_data_quality(
    X: Any,
    y: Any = None,
    columns: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Inspect missing values, IQR/Z-score outliers, duplicate rows, schema, and class imbalance."""
    cols, rows = _to_tabular(X, columns=columns)
    n_rows = len(rows)
    row_hashes = [_row_hash(r) for r in rows]
    unique_rows = len(set(row_hashes))
    duplicate_rows = n_rows - unique_rows

    missing_by_col: Dict[str, int] = {}
    missing_rate_by_col: Dict[str, float] = {}
    outliers_iqr: Dict[str, int] = {}
    outliers_zscore: Dict[str, int] = {}
    schema: Dict[str, str] = {}

    for col_idx, col_name in enumerate(cols):
        col_vals = [r[col_idx] if col_idx < len(r) else None for r in rows]
        miss = sum(1 for v in col_vals if _is_missing(v))
        missing_by_col[col_name] = miss
        missing_rate_by_col[col_name] = round(miss / max(1, n_rows), 6)

        non_missing = [v for v in col_vals if not _is_missing(v)]
        nums = [f for f in (_as_float(v) for v in non_missing) if f is not None]
        if nums and len(nums) == len(non_missing):
            schema[col_name] = "numeric"
            s_nums = sorted(nums)
            q25 = _percentile(s_nums, 0.25)
            q75 = _percentile(s_nums, 0.75)
            iqr = q75 - q25
            lo, hi = q25 - 1.5 * iqr, q75 + 1.5 * iqr
            outliers_iqr[col_name] = sum(1 for v in nums if v < lo or v > hi)

            mean = sum(nums) / len(nums)
            std = math.sqrt(sum((v - mean) ** 2 for v in nums) / max(1, len(nums)))
            outliers_zscore[col_name] = (
                sum(1 for v in nums if abs((v - mean) / std) > 3.0) if std > 0 else 0
            )
        else:
            schema[col_name] = "categorical"

    class_balance: Optional[Dict[str, Any]] = None
    if y is not None:
        _, y_rows = _to_tabular(y, columns=["target"])
        labels = [str(r[0]) for r in y_rows]
        counts = Counter(labels)
        total = max(1, len(labels))
        probs = [c / total for c in counts.values()]
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        max_c = max(counts.values()) if counts else 0
        min_c = min(counts.values()) if counts else 0
        class_balance = {
            "num_classes": len(counts),
            "counts": dict(counts),
            "imbalance_ratio": round(max_c / max(1, min_c), 4) if counts else None,
            "entropy_bits": round(entropy, 4),
        }

    return {
        "num_rows": n_rows,
        "num_columns": len(cols),
        "schema": schema,
        "duplicate_rows": duplicate_rows,
        "duplicate_rate": round(duplicate_rows / max(1, n_rows), 6),
        "total_missing_values": sum(missing_by_col.values()),
        "missing_by_column": missing_by_col,
        "missing_rate_by_column": missing_rate_by_col,
        "outliers_iqr": outliers_iqr,
        "outliers_zscore": outliers_zscore,
        "class_balance": class_balance,
    }


def _ks_2samp(a: List[float], b: List[float]) -> Tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov D statistic and asymptotic p-value."""
    if not a or not b:
        return 0.0, 1.0
    sa = sorted(a)
    sb = sorted(b)
    na, nb = len(sa), len(sb)
    ia = ib = 0
    d_max = 0.0
    while ia < na and ib < nb:
        va, vb = sa[ia], sb[ib]
        if va <= vb:
            while ia < na and sa[ia] == va:
                ia += 1
        if vb <= va:
            while ib < nb and sb[ib] == vb:
                ib += 1
        d = abs(ia / na - ib / nb)
        if d > d_max:
            d_max = d

    en = math.sqrt((na * nb) / (na + nb))
    lam = (en + 0.12 + 0.11 / max(1.0, en)) * d_max
    if lam <= 0.0:
        return 0.0, 1.0
    # Kolmogorov survival series
    p_val = 0.0
    for j in range(1, 50):
        term = 2.0 * ((-1) ** (j - 1)) * math.exp(-2.0 * (j * j) * (lam * lam))
        p_val += term
        if abs(term) < 1e-10:
            break
    p_val = max(0.0, min(1.0, p_val))
    return round(d_max, 6), round(p_val, 6)


def _psi(ref_vals: List[float], cur_vals: List[float], bins: int = 10) -> float:
    """Compute quantile-binned Population Stability Index (PSI) with smooth pseudocounts."""
    if not ref_vals or not cur_vals:
        return 0.0
    s_ref = sorted(ref_vals)
    if s_ref[-1] <= s_ref[0]:
        return 0.0

    # Quantile bin edges from reference distribution (deduplicated)
    n_bins = min(bins, max(2, len(set(s_ref))))
    raw_edges = [_percentile(s_ref, i / n_bins) for i in range(n_bins + 1)]
    edges: List[float] = [raw_edges[0]]
    for e in raw_edges[1:]:
        if e > edges[-1]:
            edges.append(e)
    if len(edges) < 2:
        return 0.0

    def _bin_counts(vals: List[float]) -> List[int]:
        counts = [0] * (len(edges) - 1)
        for v in vals:
            placed = False
            for idx in range(len(edges) - 1):
                lo, hi = edges[idx], edges[idx + 1]
                if idx == 0 and v <= hi:
                    counts[0] += 1
                    placed = True
                    break
                if lo < v <= hi:
                    counts[idx] += 1
                    placed = True
                    break
            if not placed:
                counts[-1] += 1
        return counts

    ref_counts = _bin_counts(ref_vals)
    cur_counts = _bin_counts(cur_vals)
    n_ref = len(ref_vals)
    n_cur = len(cur_vals)
    eps = 0.005

    psi_val = 0.0
    for rc, cc in zip(ref_counts, cur_counts):
        rp = max(rc / n_ref, eps)
        cp = max(cc / n_cur, eps)
        psi_val += (cp - rp) * math.log(cp / rp)
    return round(psi_val, 6)


def detect_dataset_drift(
    reference_X: Any,
    current_X: Any,
    columns: Optional[Sequence[str]] = None,
    psi_threshold: float = 0.2,
    ks_alpha: float = 0.05,
) -> Dict[str, Any]:
    """Detect schema, missingness, PSI, and KS-test distribution drift between two datasets."""
    ref_cols, ref_rows = _to_tabular(reference_X, columns=columns)
    cur_cols, cur_rows = _to_tabular(current_X, columns=columns)

    ref_set, cur_set = set(ref_cols), set(cur_cols)
    added_cols = sorted(cur_set - ref_set)
    removed_cols = sorted(ref_set - cur_set)
    shared = [c for c in ref_cols if c in cur_set]

    ref_idx = {c: i for i, c in enumerate(ref_cols)}
    cur_idx = {c: i for i, c in enumerate(cur_cols)}

    feature_reports: Dict[str, Dict[str, Any]] = {}
    drifted_features: List[str] = []

    for col in shared:
        ri, ci = ref_idx[col], cur_idx[col]
        r_vals = [r[ri] for r in ref_rows if ri < len(r)]
        c_vals = [r[ci] for r in cur_rows if ci < len(r)]

        r_miss = sum(1 for v in r_vals if _is_missing(v)) / max(1, len(r_vals))
        c_miss = sum(1 for v in c_vals if _is_missing(v)) / max(1, len(c_vals))

        r_nums = [f for f in (_as_float(v) for v in r_vals) if f is not None]
        c_nums = [f for f in (_as_float(v) for v in c_vals) if f is not None]

        if r_nums and c_nums:
            psi_val = _psi(r_nums, c_nums)
            ks_stat, ks_p = _ks_2samp(r_nums, c_nums)
            r_mean = sum(r_nums) / len(r_nums)
            c_mean = sum(c_nums) / len(c_nums)
            drifted = psi_val >= psi_threshold or ks_p < ks_alpha
            if drifted:
                drifted_features.append(col)
            feature_reports[col] = {
                "type": "numeric",
                "psi": psi_val,
                "ks_statistic": ks_stat,
                "ks_p_value": ks_p,
                "ref_mean": round(r_mean, 6),
                "cur_mean": round(c_mean, 6),
                "mean_shift": round(c_mean - r_mean, 6),
                "missing_rate_shift": round(c_miss - r_miss, 6),
                "drifted": drifted,
            }
        else:
            r_cnt = Counter(str(v) for v in r_vals if not _is_missing(v))
            c_cnt = Counter(str(v) for v in c_vals if not _is_missing(v))
            cats = sorted(set(r_cnt.keys()) | set(c_cnt.keys()))
            r_tot = max(1, sum(r_cnt.values()))
            c_tot = max(1, sum(c_cnt.values()))
            tvd = 0.5 * sum(abs(r_cnt[k] / r_tot - c_cnt[k] / c_tot) for k in cats)
            drifted = tvd >= psi_threshold
            if drifted:
                drifted_features.append(col)
            feature_reports[col] = {
                "type": "categorical",
                "total_variation_distance": round(tvd, 6),
                "missing_rate_shift": round(c_miss - r_miss, 6),
                "drifted": drifted,
            }

    return {
        "overall_drift_detected": bool(drifted_features or added_cols or removed_cols),
        "drifted_features": drifted_features,
        "schema_drift": {
            "added_columns": added_cols,
            "removed_columns": removed_cols,
        },
        "feature_reports": feature_reports,
    }


def _pearson_corr(xs: List[float], ys: List[float]) -> Optional[float]:
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = math.sqrt(sum((xs[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ys[i] - my) ** 2 for i in range(n)))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def detect_data_leakage(
    X_train: Any,
    X_test: Any,
    y_train: Any = None,
    y_test: Any = None,
    time_train: Optional[Sequence[Any]] = None,
    time_test: Optional[Sequence[Any]] = None,
    columns: Optional[Sequence[str]] = None,
    target_corr_threshold: float = 0.95,
) -> Dict[str, Any]:
    """Detect train/test overlap, cross-split duplicates, target leakage, temporal leakage, and global pre-split scaling."""
    tr_cols, tr_rows = _to_tabular(X_train, columns=columns)
    te_cols, te_rows = _to_tabular(X_test, columns=columns or tr_cols)

    tr_hashes = [_row_hash(r) for r in tr_rows]
    te_hashes = [_row_hash(r) for r in te_rows]
    tr_set = set(tr_hashes)
    te_set = set(te_hashes)

    overlap_hashes = tr_set & te_set
    overlap_test_count = sum(1 for h in te_hashes if h in tr_set)
    train_duplicates = len(tr_hashes) - len(tr_set)
    test_duplicates = len(te_hashes) - len(te_set)

    # Target leakage detection via correlation with y_train
    target_leakage_features: List[Dict[str, Any]] = []
    if y_train is not None:
        _, y_rows = _to_tabular(y_train, columns=["target"])
        y_nums = [_as_float(r[0]) for r in y_rows]
        if all(v is not None for v in y_nums):
            y_float = [float(v) for v in y_nums if v is not None]
            for col_idx, col_name in enumerate(tr_cols):
                col_nums = [_as_float(r[col_idx]) for r in tr_rows]
                if all(v is not None for v in col_nums):
                    corr = _pearson_corr([float(v) for v in col_nums if v is not None], y_float)
                    if corr is not None and abs(corr) >= target_corr_threshold:
                        target_leakage_features.append(
                            {
                                "feature": col_name,
                                "correlation": round(corr, 6),
                            }
                        )

    # Temporal leakage detection
    temporal_leakage = False
    temporal_details: Dict[str, Any] = {}
    if time_train is not None and time_test is not None and len(time_train) > 0 and len(time_test) > 0:
        max_train_t = max(time_train)
        min_test_t = min(time_test)
        temporal_leakage = max_train_t > min_test_t
        temporal_details = {
            "max_train_time": to_json_safe(max_train_t),
            "min_test_time": to_json_safe(min_test_t),
        }

    # Heuristic check for preprocessing (e.g. StandardScaler) applied BEFORE splitting:
    # Combined train+test has ~0 mean and ~1 std while train alone deviates more.
    presplit_scaling_suspected: List[str] = []
    if len(tr_rows) >= 20 and len(te_rows) >= 10 and tr_cols == te_cols:
        for col_idx, col_name in enumerate(tr_cols):
            tr_vals = [_as_float(r[col_idx]) for r in tr_rows]
            te_vals = [_as_float(r[col_idx]) for r in te_rows]
            if all(v is not None for v in tr_vals) and all(v is not None for v in te_vals):
                tr_f = [float(v) for v in tr_vals if v is not None]
                te_f = [float(v) for v in te_vals if v is not None]
                comb = tr_f + te_f
                comb_mean = sum(comb) / len(comb)
                comb_std = math.sqrt(sum((x - comb_mean) ** 2 for x in comb) / len(comb))
                tr_mean = sum(tr_f) / len(tr_f)
                tr_std = math.sqrt(sum((x - tr_mean) ** 2 for x in tr_f) / len(tr_f))
                if (
                    abs(comb_mean) < 1e-6
                    and abs(comb_std - 1.0) < 1e-4
                    and (abs(tr_mean) > 1e-3 or abs(tr_std - 1.0) > 1e-3)
                ):
                    presplit_scaling_suspected.append(col_name)

    leakage_detected = bool(
        overlap_test_count > 0
        or target_leakage_features
        or temporal_leakage
        or presplit_scaling_suspected
    )

    warnings: List[str] = []
    if overlap_test_count > 0:
        warnings.append(
            f"{overlap_test_count} test sample(s) exactly match training sample(s) ({len(overlap_hashes)} unique)."
        )
    if target_leakage_features:
        warnings.append(
            f"Potential target leakage in feature(s): {[f['feature'] for f in target_leakage_features]}."
        )
    if temporal_leakage:
        warnings.append(
            f"Temporal leakage: max train timestamp ({temporal_details['max_train_time']}) > min test timestamp ({temporal_details['min_test_time']})."
        )
    if presplit_scaling_suspected:
        warnings.append(
            f"Global pre-split standardization detected on feature(s): {presplit_scaling_suspected}."
        )

    return {
        "leakage_detected": leakage_detected,
        "overlapping_test_samples": overlap_test_count,
        "unique_overlapping_rows": len(overlap_hashes),
        "train_internal_duplicates": train_duplicates,
        "test_internal_duplicates": test_duplicates,
        "target_leakage_features": target_leakage_features,
        "temporal_leakage": temporal_leakage,
        "temporal_details": temporal_details,
        "presplit_scaling_suspected": presplit_scaling_suspected,
        "warnings": warnings,
    }
