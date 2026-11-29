"""Spatial autocorrelation diagnostics and Bayesian BYM2 small-area smoothing for Nigeria.

1. Spatial dependence (before modelling)
   * **Global Moran's I** of the crude state estimates with row-standardised Queen weights;
     pseudo p-value from 9,999 random permutations.
   * **LISA** (local Moran's I, 9,999 conditional permutations): states with pseudo p < 0.05
     are classed High-High (hotspot), Low-Low (coldspot), High-Low or Low-High (spatial
     outliers); the rest are not significant. No multiple-testing correction is applied
     (37 tests), so LISA clusters are exploratory.

2. **BYM2 area-level model** (Riebler et al. 2016) for indicators with design-based CIs
   (malaria prevalence by RDT, under-5 mortality), in the spirit of Fay-Herriot small-area
   estimation:

       y_i = logit(direct estimate_i) ~ Normal(eta_i, se_i)          # se_i from the DHS 95% CI
       eta_i = beta0 + sigma * ( sqrt(rho / s) * phi_i + sqrt(1 - rho) * theta_i )
       phi ~ ICAR(Queen adjacency)       theta_i ~ Normal(0, 1)
       beta0 ~ Normal(0, 2)              sigma ~ HalfNormal(2)        rho ~ Beta(0.5, 0.5)

   ``s`` is the ICAR scaling factor (geometric mean of the diagonal of the generalised
   inverse of the graph Laplacian), so ``sigma`` is the marginal SD of the total random
   effect and ``rho`` is the share of it that is spatially structured. Sampling: NUTS on the
   PyMC NUTS with the model compiled by PyTensor's Numba backend (CPU), 4 chains x 2,000 draws
   after 2,000 tuning steps, target_accept 0.95.

3. Per-state outputs: posterior mean, 94% HDI, HDI width, exceedance probability
   P(risk > national DHS value), the Fay-Herriot-type **shrinkage factor**
   E[ se_i^2 / (se_i^2 + sigma^2) ] (the weight given to the spatial model instead of the
   state's own survey estimate), and the reduction in logit-scale standard error.

Outputs: reports/spatial_metrics.json, reports/posterior_state_estimates.csv,
reports/posterior_draws.npz (thinned draws for the dashboard), reports/raw_vs_smoothed_map.png,
reports/exceedance_probability_map.png, reports/lisa_hotspots_map.png,
reports/nigeria_adm1_boundaries.geojson (geometry copy for the dashboard)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import arviz as az
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402
from esda.moran import Moran, Moran_Local  # noqa: E402
from libpysal.weights import W as PysalW  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spatial_prep import PROCESSED_DIR, REPO_ROOT  # noqa: E402

REPORTS_DIR = REPO_ROOT / "reports"
SEED = 20240611
PERMUTATIONS = 9999
LISA_ALPHA = 0.05
HDI_PROB = 0.94
DRAWS, TUNE, CHAINS, TARGET_ACCEPT = 2000, 2000, 4, 0.95
DASHBOARD_DRAWS = 2000

MODELLED = {  # column -> (label, display scale, unit)
    "malaria_rdt": ("Malaria prevalence by RDT, children 6-59 months (NDHS 2018)", 100.0, "%"),
    "u5mr": ("Under-5 mortality, 10 years before NDHS 2018", 1000.0, "per 1,000"),
}
CONTEXT = {
    "facility_delivery_2025": ("Facility delivery (NDHS 2025, latest)", "%"),
    "basic_vaccination": ("All basic vaccinations, 12-23 months (NDHS 2018)", "%"),
}
LISA_LABELS = {1: "High-High (hotspot)", 2: "Low-High (outlier)", 3: "Low-Low (coldspot)",
               4: "High-Low (outlier)", 0: "Not significant"}
LISA_COLORS = {1: "#d7301f", 2: "#9ecae1", 3: "#2171b5", 4: "#fc9272", 0: "#e8e8e8"}
INK, INK_2 = "#191919", "#666666"
# Label positions (lon, lat) for states whose labels would collide in the crowded south-east;
# drawn with a thin leader line to the state.
LABEL_OFFSETS = {"Rivers": (6.30, 3.95), "Akwa Ibom": (8.75, 4.25), "Abia": (8.95, 5.30)}

warnings.filterwarnings("ignore")
log = logging.getLogger("spatial_bayesian")


# --------------------------------------------------------------------------- #
# Spatial autocorrelation
# --------------------------------------------------------------------------- #
def pysal_weights(A: np.ndarray, ids: list[str]) -> PysalW:
    neighbors = {ids[i]: [ids[j] for j in np.where(A[i])[0]] for i in range(len(ids))}
    w = PysalW(neighbors, id_order=ids, silence_warnings=True)
    w.transform = "r"
    return w


def morans_i(x: np.ndarray, w: PysalW, seed: int = SEED) -> dict:
    np.random.seed(seed)
    m = Moran(x, w, permutations=PERMUTATIONS)
    return {"I": float(m.I), "expected_I": float(m.EI), "z_sim": float(m.z_sim), "p_sim": float(m.p_sim),
            "permutations": PERMUTATIONS}


def lisa(x: np.ndarray, w: PysalW, seed: int = SEED) -> pd.DataFrame:
    lm = Moran_Local(x, w, permutations=PERMUTATIONS, seed=seed)
    cls = np.where(lm.p_sim < LISA_ALPHA, lm.q, 0)
    return pd.DataFrame({"local_I": lm.Is, "p_sim": lm.p_sim, "quadrant": lm.q, "cluster": cls,
                         "cluster_label": [LISA_LABELS[c] for c in cls]})


# --------------------------------------------------------------------------- #
# BYM2
# --------------------------------------------------------------------------- #
def icar_scaling_factor(A: np.ndarray) -> float:
    """Geometric mean of the marginal variances of an ICAR field on a connected graph."""
    Q = np.diag(A.sum(axis=1)) - A
    # Generalised inverse under the sum-to-zero constraint: invert only the non-null eigenvalues.
    # (np.linalg.pinv's default cut-off can treat the ~1e-14 null eigenvalue as non-zero and
    # inflate the result by ~1e12, which silently switches off the spatial component.)
    vals, vecs = np.linalg.eigh(Q)
    keep = vals > 1e-9 * vals.max()
    if keep.sum() != len(vals) - 1:
        raise ValueError("ICAR graph must be connected (exactly one null eigenvalue)")
    Q_inv = (vecs[:, keep] / vals[keep]) @ vecs[:, keep].T
    return float(np.exp(np.mean(np.log(np.diag(Q_inv)))))


def bym2_model(y: np.ndarray, se: np.ndarray, A: np.ndarray) -> pm.Model:
    n = len(y)
    s = icar_scaling_factor(A)
    with pm.Model(coords={"state": np.arange(n)}) as model:
        beta0 = pm.Normal("beta0", 0.0, 2.0)
        sigma = pm.HalfNormal("sigma", 2.0)
        rho = pm.Beta("rho", 0.5, 0.5)
        phi = pm.ICAR("phi", W=A.astype(float), dims="state")
        theta = pm.Normal("theta", 0.0, 1.0, dims="state")
        b = pm.Deterministic("b", sigma * (pm.math.sqrt(rho / s) * phi + pm.math.sqrt(1 - rho) * theta), dims="state")
        eta = pm.Deterministic("eta", beta0 + b, dims="state")
        pm.Deterministic("p", pm.math.invlogit(eta), dims="state")
        pm.Normal("y", mu=eta, sigma=se, observed=y, dims="state")
    return model


def fit_bym2(y, se, A, draws=DRAWS, tune=TUNE, chains=CHAINS, sampler="numba", seed=SEED, cores=None):
    """PyMC NUTS; sampler="numba" compiles the model with PyTensor's Numba backend (CPU)."""
    model = bym2_model(y, se, A)
    compile_kwargs = {"mode": "NUMBA"} if sampler == "numba" else None
    with model:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=TARGET_ACCEPT,
                          nuts_sampler="pymc", compile_kwargs=compile_kwargs, random_seed=seed,
                          cores=cores, progressbar=False)
    return model, idata


def diagnostics(idata) -> dict:
    summ = az.summary(idata, var_names=["beta0", "sigma", "rho", "eta"], kind="diagnostics", round_to="none")
    div = int(np.asarray(idata.sample_stats["diverging"]).sum())
    return {"max_rhat": float(summ["r_hat"].max()), "min_ess_bulk": float(summ["ess_bulk"].min()),
            "min_ess_tail": float(summ["ess_tail"].min()), "divergences": div}


def summarise_states(states, crude, ci_lo, ci_hi, se, idata, threshold, scale) -> tuple[pd.DataFrame, np.ndarray]:
    p = np.asarray(idata.posterior["p"]).reshape(-1, len(states)) * scale  # (draws, states)
    sig = np.asarray(idata.posterior["sigma"]).reshape(-1)
    eta = np.asarray(idata.posterior["eta"]).reshape(-1, len(states))
    hdi = np.array([az.hdi(p[:, i], prob=HDI_PROB) for i in range(len(states))]).reshape(len(states), 2)
    shrink = np.mean(se[None, :] ** 2 / (se[None, :] ** 2 + sig[:, None] ** 2), axis=0)
    df = pd.DataFrame({
        "state": states, "crude": crude, "crude_ci_low": ci_lo, "crude_ci_high": ci_hi,
        "crude_ci_width": ci_hi - ci_lo,
        "posterior_mean": p.mean(0), "posterior_median": np.median(p, 0), "posterior_sd": p.std(0),
        "hdi94_low": hdi[:, 0], "hdi94_high": hdi[:, 1], "hdi94_width": hdi[:, 1] - hdi[:, 0],
        "exceedance_prob": (p > threshold).mean(0),
        "shrinkage_factor": shrink,
        "se_reduction_logit": 1 - eta.std(0) / se,
    })
    df["shift"] = df["posterior_mean"] - df["crude"]
    return df, p


# --------------------------------------------------------------------------- #
# Maps
# --------------------------------------------------------------------------- #
def _map_axis(ax, title):
    ax.set_axis_off()
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)


def _label_states(ax, g, values, fmt, which):
    for _, r in g[g["state"].isin(which)].iterrows():
        pt = r.geometry.representative_point()
        value = fmt(values[r["state"]])
        name = r["state"].replace("Federal Capital Territory", "FCT")
        text = f"{name}\n{value}" if value else name
        style = dict(ha="center", va="center", fontsize=6.5, color=INK, annotation_clip=False,
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
        if r["state"] in LABEL_OFFSETS:
            ax.annotate(text, (pt.x, pt.y), xytext=LABEL_OFFSETS[r["state"]],
                        arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.6, shrinkA=0, shrinkB=0), **style)
        else:
            ax.annotate(text, (pt.x, pt.y), **style)


def plot_raw_vs_smoothed(g, est: dict, path: Path) -> None:
    fig, axes = plt.subplots(len(est), 2, figsize=(13, 5.3 * len(est)), dpi=200, layout="constrained")
    for row, (col, df) in enumerate(est.items()):
        label, scale, unit = MODELLED[col]
        m = g.merge(df, on="state")
        vmin, vmax = float(min(m.crude.min(), m.posterior_mean.min())), float(max(m.crude.max(), m.posterior_mean.max()))
        norm = Normalize(vmin, vmax)
        cmap = "Reds" if col == "u5mr" else "YlOrRd"
        for ax, field, ttl in ((axes[row, 0], "crude", "Crude DHS direct estimate"),
                               (axes[row, 1], "posterior_mean", "BYM2 posterior mean (spatially smoothed)")):
            m.plot(column=field, cmap=cmap, norm=norm, ax=ax, edgecolor="white", linewidth=0.6)
            ext = m.nlargest(3, field)["state"].tolist() + m.nsmallest(2, field)["state"].tolist()
            _label_states(ax, m, dict(zip(m.state, m[field])), lambda v: f"{v:.0f}", ext)
            _map_axis(ax, f"{label}\n{ttl}")
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=axes[row, :].tolist(), shrink=0.8, pad=0.01)
        cb.set_label(unit, color=INK_2)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_exceedance(g, est: dict, thresholds: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(est), figsize=(6.8 * len(est), 6.4), dpi=200)
    cmap = ListedColormap(["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
    norm = Normalize(0, 1)
    for ax, (col, df) in zip(np.atleast_1d(axes), est.items()):
        label, scale, unit = MODELLED[col]
        m = g.merge(df, on="state")
        m.plot(column="exceedance_prob", cmap=cmap, norm=norm, ax=ax, edgecolor="#999999", linewidth=0.5)
        hi = m[m.exceedance_prob >= 0.9]
        if len(hi):
            hi.boundary.plot(ax=ax, color="#d7301f", linewidth=1.6)
        _label_states(ax, m, dict(zip(m.state, m.exceedance_prob)), lambda v: f"{v:.2f}", hi.state.tolist())
        _map_axis(ax, f"{label}\nP(risk > national {thresholds[col]:g} {unit}); red outline = P >= 0.90")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=np.atleast_1d(axes).tolist(), shrink=0.7, pad=0.01)
    cb.set_label("Posterior exceedance probability", color=INK_2)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_lisa(g, lisa_by: dict, moran_by: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(lisa_by), figsize=(6.8 * len(lisa_by), 6.4), dpi=200)
    for ax, (col, ldf) in zip(np.atleast_1d(axes), lisa_by.items()):
        m = g.merge(ldf, on="state")
        m["color"] = m["cluster"].map(LISA_COLORS)
        m.plot(color=m["color"], ax=ax, edgecolor="white", linewidth=0.6)
        sig = m[m.cluster > 0]
        _label_states(ax, m, dict(zip(m.state, m.cluster_label)), lambda v: "", sig.state.tolist())
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        ax.set_xlim(x0, max(x1, 9.6))   # room for offset labels in the sea / east
        ax.set_ylim(min(y0, 3.7), y1)
        mi = moran_by[col]
        name = MODELLED.get(col, CONTEXT.get(col))[0]
        _map_axis(ax, f"{name}\nGlobal Moran's I = {mi['I']:.2f} (permutation p = {mi['p_sim']:.4f})")
    handles = [Patch(facecolor=LISA_COLORS[k], edgecolor="#999999", label=LISA_LABELS[k]) for k in (1, 3, 4, 2, 0)]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"LISA clusters (local Moran's I, {PERMUTATIONS:,} permutations, pseudo p < {LISA_ALPHA})",
                 color=INK_2, fontsize=9.5)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def export_dashboard_boundaries(g: gpd.GeoDataFrame, path: Path) -> None:
    """GeoJSON for the dashboard with clockwise exterior rings.

    Plotly's choropleth (d3-geo) treats a counter-clockwise exterior ring as "everything
    except this polygon", which paints the whole map; orient(sign=-1) makes exteriors clockwise.
    """
    out = g[["state", "iso_code", "zone", "geometry"]].copy()
    out["geometry"] = out.geometry.apply(lambda geom: _orient_cw(geom))
    out.to_file(path, driver="GeoJSON")


def _orient_cw(geom):
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.geometry.polygon import orient
    if isinstance(geom, Polygon):
        return orient(geom, sign=-1.0)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([orient(p, sign=-1.0) for p in geom.geoms])
    return geom


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _round(o, nd=4):
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v, nd) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), nd)
    if isinstance(o, np.integer):
        return int(o)
    return o


def run(processed: Path = PROCESSED_DIR, reports: Path = REPORTS_DIR, draws=DRAWS, tune=TUNE,
        sampler="numba") -> dict:
    g = gpd.read_parquet(processed / "nigeria_adm1_panel.parquet")
    order = json.loads((processed / "state_order.json").read_text())
    g = g.set_index("state").loc[order].reset_index()
    A = np.load(processed / "adjacency_binary.npy")
    w = pysal_weights(A, order)
    thresholds = {k: v["value"] for k, v in
                  json.loads((reports / "spatial_prep_summary.json").read_text())["national_thresholds"].items()}

    moran_by, lisa_by = {}, {}
    for col in list(MODELLED) + list(CONTEXT):
        x = g[col].to_numpy(float)
        moran_by[col] = morans_i(x, w)
        ldf = lisa(x, w)
        ldf.insert(0, "state", order)
        lisa_by[col] = ldf
        log.info("%-24s Moran's I %.3f (p=%.4f)", col, moran_by[col]["I"], moran_by[col]["p_sim"])

    est, draws_out, diag, hyper = {}, {}, {}, {}
    for col, (label, scale, unit) in MODELLED.items():
        y, se = g[f"{col}_logit"].to_numpy(float), g[f"{col}_logit_se"].to_numpy(float)
        _, idata = fit_bym2(y, se, A, draws=draws, tune=tune, sampler=sampler)
        diag[col] = diagnostics(idata)
        hs = az.summary(idata, var_names=["beta0", "sigma", "rho"], kind="stats", ci_prob=HDI_PROB,
                        ci_kind="hdi", round_to="none")
        hyper[col] = {k: {"mean": float(hs.loc[k, "mean"]), "sd": float(hs.loc[k, "sd"]),
                          "hdi94": [float(hs.loc[k, "hdi94_lb"]), float(hs.loc[k, "hdi94_ub"])]}
                      for k in ("beta0", "sigma", "rho")}
        df, p = summarise_states(order, g[col].to_numpy(float), g[f"{col}_ci_low"].to_numpy(float),
                                 g[f"{col}_ci_high"].to_numpy(float), se, idata, thresholds[col], scale)
        est[col] = df
        rng = np.random.default_rng(SEED)
        draws_out[col] = p[rng.choice(len(p), size=min(DASHBOARD_DRAWS, len(p)), replace=False)].astype(np.float32)
        log.info("%-12s BYM2 max R-hat %.3f, min ESS %.0f, divergences %d; rho %.2f, sigma %.2f",
                 col, diag[col]["max_rhat"], diag[col]["min_ess_bulk"], diag[col]["divergences"],
                 hyper[col]["rho"]["mean"], hyper[col]["sigma"]["mean"])

    reports.mkdir(parents=True, exist_ok=True)
    plot_raw_vs_smoothed(g, est, reports / "raw_vs_smoothed_map.png")
    plot_exceedance(g, est, thresholds, reports / "exceedance_probability_map.png")
    plot_lisa(g, {c: lisa_by[c] for c in MODELLED}, moran_by, reports / "lisa_hotspots_map.png")

    long = pd.concat([df.assign(indicator=col, unit=MODELLED[col][2], national_threshold=thresholds[col],
                                zone=g["zone"].to_numpy(),
                                lisa_cluster=lisa_by[col]["cluster_label"].to_numpy())
                      for col, df in est.items()], ignore_index=True)
    ctx = pd.concat([pd.DataFrame({"state": order, "indicator": col, "unit": unit, "crude": g[col].to_numpy(float),
                                   "national_threshold": thresholds[col], "zone": g["zone"].to_numpy(),
                                   "lisa_cluster": lisa_by[col]["cluster_label"].to_numpy()})
                     for col, (lbl, unit) in CONTEXT.items()], ignore_index=True)
    pd.concat([long, ctx], ignore_index=True).to_csv(reports / "posterior_state_estimates.csv", index=False)
    np.savez_compressed(reports / "posterior_draws.npz", states=np.array(order), **draws_out)
    export_dashboard_boundaries(g, reports / "nigeria_adm1_boundaries.geojson")

    summary = {}
    for col, df in est.items():
        summary[col] = {
            "label": MODELLED[col][0], "unit": MODELLED[col][2], "national_threshold": thresholds[col],
            "mcmc": {"sampler": "PyMC NUTS, PyTensor " + ("Numba" if sampler == "numba" else "C") + " backend", "chains": CHAINS, "draws": draws, "tune": tune,
                     "target_accept": TARGET_ACCEPT, **diag[col]},
            "hyperparameters": hyper[col],
            "comparison": {
                "mean_crude_ci_width": float(df.crude_ci_width.mean()),
                "mean_hdi94_width": float(df.hdi94_width.mean()),
                "median_se_reduction_logit": float(df.se_reduction_logit.median()),
                "mean_shrinkage_factor": float(df.shrinkage_factor.mean()),
                "max_abs_shift": float(df["shift"].abs().max()),
                "state_max_abs_shift": df.loc[df["shift"].abs().idxmax(), "state"],
                "corr_crude_vs_smoothed": float(np.corrcoef(df.crude, df.posterior_mean)[0, 1]),
            },
            "priority_states_exceedance_ge_0.90": df.loc[df.exceedance_prob >= 0.9]
                .sort_values("exceedance_prob", ascending=False)["state"].tolist(),
            "low_risk_states_exceedance_le_0.10": int((df.exceedance_prob <= 0.1).sum()),
            "uncertain_states_0.10_to_0.90": int(((df.exceedance_prob > 0.1) & (df.exceedance_prob < 0.9)).sum()),
            "states": df.round(4).to_dict(orient="records"),
        }
    metrics = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "units": len(order), "adjacency": "Queen contiguity (row-standardised for Moran/LISA; binary for ICAR)",
        "icar_scaling_factor": icar_scaling_factor(A),
        "spatial_autocorrelation": {col: {"label": MODELLED.get(col, CONTEXT.get(col))[0], **moran_by[col],
                                          "lisa_counts": lisa_by[col]["cluster_label"].value_counts().to_dict(),
                                          "lisa_hotspots": lisa_by[col].loc[lisa_by[col].cluster == 1, "state"].tolist(),
                                          "lisa_coldspots": lisa_by[col].loc[lisa_by[col].cluster == 3, "state"].tolist(),
                                          "lisa_outliers": lisa_by[col].loc[lisa_by[col].cluster.isin([2, 4]), "state"].tolist()}
                                    for col in moran_by},
        "bym2": summary,
        "settings": {"seed": SEED, "permutations": PERMUTATIONS, "lisa_alpha": LISA_ALPHA, "hdi_prob": HDI_PROB},
    }
    (reports / "spatial_metrics.json").write_text(json.dumps(_round(metrics), indent=2, default=str))
    return metrics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Moran's I / LISA and BYM2 small-area smoothing")
    p.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=REPORTS_DIR)
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--tune", type=int, default=TUNE)
    p.add_argument("--sampler", default="numba", choices=["numba", "pymc"])
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("pymc", "pytensor", "numba"):
        logging.getLogger(name).setLevel(logging.WARNING)
    run(args.processed, args.reports, args.draws, args.tune, args.sampler)
    log.info("Wrote reports/spatial_metrics.json, maps and dashboard inputs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
