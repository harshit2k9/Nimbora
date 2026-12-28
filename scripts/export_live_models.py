"""Export compact binary XGBoost models for live inference inside the AtmoSyn Worker.

The saved Python models stay the source of truth. This script turns the temporal
AQI and PM2.5 models (one per horizon) into small binary tree files that the
Worker evaluates at request time on live Open-Meteo inputs.

Binary layout (little endian):
    magic "ASM1"
    uint32 metaLen
    UTF-8 JSON metadata (pad to 4-byte boundary with zeros)
    then the metadata's typed-array offsets/lengths:
      treeRoot    int32  [nTrees]         root ref per tree (>=0 internal, <0 leaf = -ref-1)
      treeStart   uint32 [nTrees + 1]     first internal node of each tree (for horizon sums)
      treeLeafStart uint32 [nTrees]       not stored; global leaf refs are absolute
      left        int32  [nInternal]      left ref (internal >=0, leaf <0)
      right       int32  [nInternal]
      feat        uint8  [nInternal]      feature index (low 7 bits) + default_left (bit 7)
      thr         float32[nInternal]      split threshold
      leaf        float32[nLeaves]        leaf value

Prediction = base_score + sum(tree leaves). Matches XGBoost booster.predict for
reg:squarederror with best_iteration truncation.
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nimbora.models.predict import NimboraForecaster  # noqa: E402

OUT_DIR = ROOT / "public" / "data" / "live_models"
FIXTURES = ROOT / "tests" / "node" / "fixtures"
HORIZONS = [1, 3, 6, 12, 24]


def load_meta(target: str) -> dict:
    path = ROOT / "models" / "forecasting" / target / "exp_temporal" / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8"))


def parse_base_score(raw: str) -> float:
    return float(str(raw).strip("[]"))


def export_target(target: str) -> dict:
    meta = load_meta(target)
    features = meta["features"]
    trees_all: list[dict] = []
    horizon_meta = []
    for h in HORIZONS:
        info = meta["horizons"][str(h)]
        best = info.get("best_iteration")
        model = json.loads((ROOT / "models" / "forecasting" / target / "exp_temporal" / f"xgb_h{h}.json").read_text())
        learner = model["learner"]
        base_score = parse_base_score(learner["learner_model_param"]["base_score"])
        trees = learner["gradient_booster"]["model"]["trees"]
        use = trees[: int(best) + 1] if best is not None else trees
        start = len(trees_all)
        trees_all.extend(use)
        horizon_meta.append({
            "h": h, "base_score": base_score, "error_q90": info.get("error_q90"),
            "tree_start": start, "tree_end": len(trees_all), "best_iteration": best,
        })

    tree_root = []
    left = []
    right = []
    feat = []
    thr = []
    leaf = []
    tree_internal_start = [0]
    for tree in trees_all:
        lc = tree["left_children"]
        rc = tree["right_children"]
        sc = tree["split_conditions"]
        si = tree["split_indices"]
        dl = tree.get("default_left", [0] * len(lc))
        internal_base = len(left)
        leaf_base = len(leaf)
        node_ref = {}
        leaf_next = 0
        # First assign leaves, then internal nodes (order in file is parent-before-child).
        for i in range(len(lc)):
            if lc[i] == -1:
                leaf.append(float(sc[i]))
                node_ref[i] = -(leaf_base + leaf_next) - 1
                leaf_next += 1
        local_idx = {}
        for i in range(len(lc)):
            if lc[i] != -1:
                local_idx[i] = internal_base + len(local_idx)
        for i in range(len(lc)):
            if lc[i] == -1:
                continue
            idx = local_idx[i]
            left.append(node_ref[lc[i]] if lc[i] in node_ref else local_idx[lc[i]])
            right.append(node_ref[rc[i]] if rc[i] in node_ref else local_idx[rc[i]])
            f_idx = int(si[i])
            if not (0 <= f_idx < len(features)):
                raise ValueError(f"Bad feature index {f_idx} in {target} tree")
            feat.append(f_idx | (128 if dl[i] else 0))
            thr.append(float(sc[i]))
        root_node = 0
        tree_root.append(node_ref[root_node] if root_node in node_ref else local_idx[root_node])
        tree_internal_start.append(len(left))

    n_trees, n_internal, n_leaves = len(trees_all), len(left), len(leaf)
    # Keep every array 4-byte aligned; the uint8 feature array goes last.
    arrays = {
        "treeRoot": np.asarray(tree_root, dtype="<i4").tobytes(),
        "treeInternalStart": np.asarray(tree_internal_start, dtype="<u4").tobytes(),
        "left": np.asarray(left, dtype="<i4").tobytes(),
        "right": np.asarray(right, dtype="<i4").tobytes(),
        "thr": np.asarray(thr, dtype="<f4").tobytes(),
        "leaf": np.asarray(leaf, dtype="<f4").tobytes(),
        "feat": np.asarray(feat, dtype=np.uint8).tobytes(),
    }
    header = {"target": target, "features": features, "horizons": horizon_meta,
              "nTrees": n_trees, "nInternal": n_internal, "nLeaves": n_leaves,
              "arraySizes": {k: len(v) for k, v in arrays.items()}}
    meta_bytes = json.dumps(header, separators=(",", ":")).encode()
    meta_bytes += b"\0" * ((-len(meta_bytes)) % 4)
    blob = b"ASM1" + struct.pack("<I", len(meta_bytes)) + meta_bytes + b"".join(arrays.values())
    out_path = OUT_DIR / f"{target}.bin"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    header["bytes"] = len(blob)
    print(f"  {out_path.relative_to(ROOT)}: {len(blob)/1024:.0f} KB, trees {n_trees}, internal {n_internal}, leaves {n_leaves}")

    # Validate traversal against the original XGBoost booster on a real feature row.
    fx = load_fixture_feature_row(target)
    expected = {}
    fore = NimboraForecaster(target=target)
    X = np.array([[fx[c] for c in features]], dtype=np.float32)
    frame = fore.predict_frame(X).row(0, named=True)
    for hm in horizon_meta:
        expected[str(hm["h"])] = float(frame[f"pred_h{hm['h']}"])
    validate_blob(blob, [float(np.float32(fx[c] if fx[c] is not None else np.nan)) for c in features], expected)
    return {"features": features, "feature_row": fx, "expected": expected,
            "error_q90": {str(hm["h"]): hm["error_q90"] for hm in horizon_meta},
            "base_score": {str(hm["h"]): hm["base_score"] for hm in horizon_meta}}


_FIXTURE_CACHE: dict | None = None


def load_fixture_feature_row(target: str) -> dict:
    """Read one real, fully-populated feature row from a single parquet row group (fast)."""
    global _FIXTURE_CACHE
    path = ROOT / "data" / "processed" / "features.parquet"
    if not path.exists():
        raise FileNotFoundError("data/processed/features.parquet is needed to validate live model export")
    meta = load_meta(target)
    feats = meta["features"]
    if _FIXTURE_CACHE is None:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        rg = pf.num_row_groups - 1
        table = pf.read_row_group(rg, columns=["station_id", "ts", *feats])
        df = pl.from_arrow(table)
        good = df.filter(pl.all_horizontal([pl.col(c).is_not_null() for c in feats]))
        if good.height == 0:
            raise ValueError("No fully-populated feature row in the last parquet row group")
        row = good.tail(1).row(0, named=True)
        fx = {}
        for c in feats:
            v = row[c]
            fx[c] = float(np.float32(v)) if v is not None else None
        fx["ts"] = str(row["ts"])
        fx["_station_id"] = row["station_id"]
        _FIXTURE_CACHE = fx
    return {c: _FIXTURE_CACHE.get(c) for c in [*feats, "ts", "_station_id"]}


def _walk(header, arrays, featvec, hm, start_node=None):
    node = int(arrays["treeRoot"][0]) if start_node is None else start_node
    while node >= 0:
        f = arrays["feat"][node]
        idx = int(f & 127)
        v = featvec[idx]
        if math.isnan(v):
            go_left = bool(f & 128)
        else:
            go_left = v < arrays["thr"][node]
        node = int(arrays["left"][node] if go_left else arrays["right"][node])
    return float(arrays["leaf"][-node - 1])


def predict_from_header(header, arrays, featvec, hm):
    total = float(hm["base_score"])
    for t in range(hm["tree_start"], hm["tree_end"]):
        node = int(arrays["treeRoot"][t])
        while node >= 0:
            f = arrays["feat"][node]
            v = featvec[int(f & 127)]
            go_left = bool(f & 128) if math.isnan(v) else (v < arrays["thr"][node])
            node = int(arrays["left"][node] if go_left else arrays["right"][node])
        total += float(arrays["leaf"][-node - 1])
    return total


def validate_blob(blob: bytes, featvec: list[float], expected: dict) -> None:
    assert blob[:4] == b"ASM1"
    meta_len = struct.unpack_from("<I", blob, 4)[0]
    header = json.loads(blob[8:8 + meta_len].decode().rstrip("\0"))
    arrays = {}
    off = 8 + meta_len
    for k, nbytes in header["arraySizes"].items():
        raw = blob[off:off + nbytes]
        off += nbytes
        if k in ("treeRoot", "left", "right"):
            arrays[k] = np.frombuffer(raw, dtype="<i4")
        elif k == "treeInternalStart":
            arrays[k] = np.frombuffer(raw, dtype="<u4")
        elif k == "feat":
            arrays[k] = np.frombuffer(raw, dtype=np.uint8)
        else:
            arrays[k] = np.frombuffer(raw, dtype="<f4")
    for hm in header["horizons"]:
        pred = predict_from_header(header, arrays, featvec, hm)
        exp = expected[str(hm["h"])]
        if not math.isclose(pred, exp, rel_tol=1e-5, abs_tol=1e-3):
            raise AssertionError(f"Blob validation failed h{hm['h']}: {pred} != {exp}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    envelope = {"generated_utc": "2026-12-28", "horizons": HORIZONS, "targets": {}}
    for target in ("aqi", "pm25"):
        envelope["targets"][target] = export_target(target)
    (FIXTURES / "live_model_fixtures.json").write_text(json.dumps(envelope, separators=(",", ":")))
    (OUT_DIR / "manifest.json").write_text(json.dumps({
        "format": "ASM1", "source": "saved Nimbora temporal XGBoost models, exp_temporal",
        "targets": ["aqi", "pm25"], "horizons": HORIZONS,
        "note": "Live inference models for the AtmoSyn Worker. Exact trees up to each model's best_iteration.",
    }, indent=2))
    print("Live model export OK")


if __name__ == "__main__":
    main()
