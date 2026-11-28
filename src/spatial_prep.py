"""Harmonise Nigeria Admin-1 boundaries with DHS state indicators and build spatial weights.

Steps
-----
1. Read the geoBoundaries ADM1 GeoJSON (37 units) and map every name through
   ``CANONICAL_STATE_NAMES`` to one canonical spelling. The run fails if any boundary or
   DHS state label is unmatched, or if the result is not exactly 36 states + FCT.
2. Extract DHS state estimates (the ``IsPreferred`` reference period per indicator):
   * ``malaria_rdt``: malaria prevalence by RDT, children 6-59 months, NDHS 2018 (% with 95% CI);
   * ``u5mr``: under-5 mortality, ten years preceding NDHS 2018 (per 1,000 live births, 95% CI);
   * ``facility_delivery_2025``: births delivered in a health facility, NDHS 2025, the
     latest survey (%, no CI published);
   * ``basic_vaccination``: children 12-23 months with all basic vaccinations, NDHS 2018
     (%, no CI published).
   Design-based standard errors on the logit scale are derived from the DHS confidence
   intervals: ``se = (logit(hi) - logit(lo)) / (2 * 1.96)``.
3. Build **Queen contiguity** (shared edge or vertex) from the polygons, check symmetry and
   connectivity, and store both the binary adjacency (for the ICAR prior) and the
   row-standardised weights (for Moran's I / LISA).

Outputs:
    data/processed/nigeria_adm1_panel.gpkg      geometry + indicators (layer "adm1")
    data/processed/nigeria_adm1_panel.parquet   GeoParquet with the same content
    data/processed/adjacency_binary.npy, adjacency_rowstd.npy, state_order.json
    reports/spatial_prep_summary.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import Queen
from scipy.sparse.csgraph import connected_components

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"

STATES = ["Abia", "Adamawa", "Akwa Ibom", "Anambra", "Bauchi", "Bayelsa", "Benue", "Borno", "Cross River",
          "Delta", "Ebonyi", "Edo", "Ekiti", "Enugu", "Federal Capital Territory", "Gombe", "Imo", "Jigawa",
          "Kaduna", "Kano", "Katsina", "Kebbi", "Kogi", "Kwara", "Lagos", "Nasarawa", "Niger", "Ogun", "Ondo",
          "Osun", "Oyo", "Plateau", "Rivers", "Sokoto", "Taraba", "Yobe", "Zamfara"]

# Every spelling seen in boundary files and survey reports -> canonical name.
CANONICAL_STATE_NAMES: dict[str, str] = {
    **{s.lower(): s for s in STATES},
    "fct abuja": "Federal Capital Territory",
    "fct - abuja": "Federal Capital Territory",
    "fct-abuja": "Federal Capital Territory",
    "fct": "Federal Capital Territory",
    "abuja": "Federal Capital Territory",
    "abuja federal capital territory": "Federal Capital Territory",
    "federal capital territory abuja": "Federal Capital Territory",
    "nassarawa": "Nasarawa",
    "akwa-ibom": "Akwa Ibom",
    "akwaibom": "Akwa Ibom",
    "cross-river": "Cross River",
    "crossriver": "Cross River",
}

GEOPOLITICAL_ZONE = {
    "North Central": ["Benue", "Federal Capital Territory", "Kogi", "Kwara", "Nasarawa", "Niger", "Plateau"],
    "North East": ["Adamawa", "Bauchi", "Borno", "Gombe", "Taraba", "Yobe"],
    "North West": ["Jigawa", "Kaduna", "Kano", "Katsina", "Kebbi", "Sokoto", "Zamfara"],
    "South East": ["Abia", "Anambra", "Ebonyi", "Enugu", "Imo"],
    "South South": ["Akwa Ibom", "Bayelsa", "Cross River", "Delta", "Edo", "Rivers"],
    "South West": ["Ekiti", "Lagos", "Ogun", "Ondo", "Osun", "Oyo"],
}

INDICATORS = {  # column prefix -> (file, DHS indicator id, survey id)
    "malaria_rdt": ("dhs_2018_subnational.json", "ML_PMAL_C_RDT", "NG2018DHS"),
    "u5mr": ("dhs_2018_subnational.json", "CM_ECMR_C_U5M", "NG2018DHS"),
    "facility_delivery_2025": ("dhs_latest_subnational.json", "RH_DELP_C_DHF", "NG2025DHS"),
    "basic_vaccination": ("dhs_2018_subnational.json", "CH_VACC_C_BAS", "NG2018DHS"),
}
NATIONAL = {"malaria_rdt": ("ML_PMAL_C_RDT", "NG2018DHS", None),
            "u5mr": ("CM_ECMR_C_U5M", "NG2018DHS", "Ten years preceding the survey"),
            "facility_delivery_2025": ("RH_DELP_C_DHF", "NG2025DHS", None),
            "basic_vaccination": ("CH_VACC_C_BAS", "NG2018DHS", None)}

log = logging.getLogger("spatial_prep")


class UnmatchedStateError(ValueError):
    pass


def canonical_state(name: str) -> str:
    """Map any known spelling to the canonical state name; raise if unknown."""
    key = " ".join(str(name).replace("..", "").replace("_", " ").split()).strip().lower()
    if key not in CANONICAL_STATE_NAMES:
        raise UnmatchedStateError(f"Unknown Nigerian state name: {name!r}")
    return CANONICAL_STATE_NAMES[key]


def _num(x):
    return float(x) if x not in ("", None) else np.nan


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_boundaries(raw: Path = RAW_DIR) -> gpd.GeoDataFrame:
    g = gpd.read_file(raw / "geoboundaries_NGA_ADM1.geojson")
    g["state"] = g["shapeName"].map(canonical_state)
    g = g.rename(columns={"shapeISO": "iso_code"})[["state", "iso_code", "shapeName", "geometry"]]
    g["zone"] = g["state"].map({s: z for z, ss in GEOPOLITICAL_ZONE.items() for s in ss})
    return g.sort_values("state").reset_index(drop=True)


def state_indicators(raw: Path = RAW_DIR) -> pd.DataFrame:
    out = pd.DataFrame({"state": STATES}).set_index("state")
    for col, (fname, ind, survey) in INDICATORS.items():
        recs = [r for r in json.loads((raw / fname).read_text())
                if r["IndicatorId"] == ind and r["SurveyId"] == survey and r["CharacteristicLabel"].startswith("..")]
        pref = [r for r in recs if r["IsPreferred"] == 1] or recs
        rows = {}
        for r in pref:
            s = canonical_state(r["CharacteristicLabel"])
            if s in rows:
                raise ValueError(f"duplicate {ind} record for {s}")
            rows[s] = r
        if set(rows) != set(STATES):
            raise UnmatchedStateError(f"{ind}: states missing {sorted(set(STATES) - set(rows))}")
        out[col] = [_num(rows[s]["Value"]) for s in out.index]
        out[f"{col}_ci_low"] = [_num(rows[s]["CILow"]) for s in out.index]
        out[f"{col}_ci_high"] = [_num(rows[s]["CIHigh"]) for s in out.index]
        out[f"{col}_n_unweighted"] = [_num(rows[s]["DenominatorUnweighted"]) for s in out.index]
        out[f"{col}_period"] = pref[0].get("ByVariableLabel") or ""
    # Proportions on the 0-1 scale and design-based logit-scale standard errors.
    for col, scale in (("malaria_rdt", 100.0), ("u5mr", 1000.0)):
        p = out[col] / scale
        lo, hi = out[f"{col}_ci_low"] / scale, out[f"{col}_ci_high"] / scale
        out[f"{col}_logit"] = logit(p)
        out[f"{col}_logit_se"] = (logit(hi) - logit(lo)) / (2 * 1.959964)
    return out.reset_index()


def national_values(raw: Path = RAW_DIR) -> dict:
    recs = json.loads((raw / "dhs_national.json").read_text())
    out = {}
    for col, (ind, survey, period) in NATIONAL.items():
        cand = [r for r in recs if r["IndicatorId"] == ind and r["SurveyId"] == survey]
        cand = [r for r in cand if r["ByVariableLabel"] == period] if period else \
            ([r for r in cand if r["IsPreferred"] == 1] or cand)
        out[col] = {"value": float(cand[0]["Value"]), "survey": survey, "period": cand[0]["ByVariableLabel"]}
    return out


def queen_weights(g: gpd.GeoDataFrame) -> tuple[np.ndarray, list[str]]:
    w = Queen.from_dataframe(g, use_index=False, ids=g["state"].tolist(), silence_warnings=True)
    order = g["state"].tolist()
    A = np.zeros((len(order), len(order)), dtype=int)
    pos = {s: i for i, s in enumerate(order)}
    for s, nbrs in w.neighbors.items():
        for t in nbrs:
            A[pos[s], pos[t]] = 1
    return A, order


def row_standardise(A: np.ndarray) -> np.ndarray:
    d = A.sum(axis=1, keepdims=True)
    return np.divide(A, d, out=np.zeros(A.shape, float), where=d > 0)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Harmonise boundaries + DHS indicators; build Queen weights")
    p.add_argument("--raw", type=Path, default=RAW_DIR)
    p.add_argument("--out", type=Path, default=PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    g = load_boundaries(args.raw)
    if sorted(g["state"]) != sorted(STATES) or g["state"].duplicated().any():
        raise UnmatchedStateError("boundaries do not resolve to exactly 36 states + FCT")
    if not g.geometry.is_valid.all() or g.geometry.is_empty.any():
        raise ValueError("invalid or empty geometries")

    panel = g.merge(state_indicators(args.raw), on="state", how="left", validate="one_to_one")
    if panel["malaria_rdt"].isna().any() or panel.geometry.isna().any():
        raise UnmatchedStateError("unmatched rows after join")

    A, order = queen_weights(panel)
    W = row_standardise(A)
    n_comp, _ = connected_components(A, directed=False)
    if not (A == A.T).all():
        raise ValueError("adjacency is not symmetric")

    args.out.mkdir(parents=True, exist_ok=True)
    panel.to_file(args.out / "nigeria_adm1_panel.gpkg", layer="adm1", driver="GPKG")
    panel.to_parquet(args.out / "nigeria_adm1_panel.parquet", index=False)
    np.save(args.out / "adjacency_binary.npy", A)
    np.save(args.out / "adjacency_rowstd.npy", W)
    (args.out / "state_order.json").write_text(json.dumps(order))

    nat = national_values(args.raw)
    summary = {
        "admin1_units": int(len(panel)), "states_plus_fct": sorted(panel["state"].tolist()) == sorted(STATES),
        "unmatched_names": 0, "valid_geometries": bool(panel.geometry.is_valid.all()),
        "boundary_name_variants_mapped": {n: canonical_state(n) for n in g["shapeName"] if n != canonical_state(n)},
        "adjacency": {"type": "Queen contiguity", "edges": int(A.sum() // 2), "symmetric": True,
                      "connected_components": int(n_comp), "islands": int((A.sum(1) == 0).sum()),
                      "neighbours_min": int(A.sum(1).min()), "neighbours_max": int(A.sum(1).max()),
                      "neighbours_mean": float(A.sum(1).mean())},
        "national_thresholds": nat,
        "indicators": {col: {"dhs_id": INDICATORS[col][1], "survey": INDICATORS[col][2],
                             "period": panel[f"{col}_period"].iloc[0],
                             "has_design_based_ci": bool(panel[f"{col}_ci_low"].notna().all()),
                             "min": float(panel[col].min()), "max": float(panel[col].max())}
                       for col in INDICATORS},
    }
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "spatial_prep_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("37/37 units matched; Queen adjacency %d edges, %d component(s), %d islands; neighbours %d-%d",
             summary["adjacency"]["edges"], n_comp, summary["adjacency"]["islands"],
             summary["adjacency"]["neighbours_min"], summary["adjacency"]["neighbours_max"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
