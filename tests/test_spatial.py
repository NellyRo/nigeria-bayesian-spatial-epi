"""Tests: Admin-1 harmonisation, spatial weights, BYM2 convergence and the Streamlit dashboard.

Integration tests use the processed data and committed reports, and are skipped only if
the pipeline has not been run yet.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_prep import STATES, UnmatchedStateError, canonical_state, row_standardise  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
needs_processed = pytest.mark.skipif(not (PROCESSED / "nigeria_adm1_panel.parquet").exists(),
                                     reason="run src/spatial_prep.py first")
needs_reports = pytest.mark.skipif(not (REPORTS / "spatial_metrics.json").exists(),
                                   reason="run src/spatial_bayesian.py first")


# --------------------------------------------------------------------------- #
# 1. 37 Admin-1 units, clean names, valid geometries, symmetric adjacency
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("variant,canonical", [
    ("FCT - Abuja", "Federal Capital Territory"), ("Abuja", "Federal Capital Territory"),
    ("..FCT Abuja", "Federal Capital Territory"), ("Abuja Federal Capital Territory", "Federal Capital Territory"),
    ("Nassarawa", "Nasarawa"), ("Akwa-Ibom", "Akwa Ibom"), ("Cross-River", "Cross River"), ("  lagos ", "Lagos"),
])
def test_state_name_normalisation(variant, canonical):
    assert canonical_state(variant) == canonical


def test_unknown_state_name_raises():
    with pytest.raises(UnmatchedStateError):
        canonical_state("Atlantis")


def test_canonical_list_is_36_states_plus_fct():
    assert len(STATES) == 37 and len(set(STATES)) == 37 and "Federal Capital Territory" in STATES


@needs_processed
def test_panel_has_37_valid_units_and_no_unmatched_names():
    import geopandas as gpd
    g = gpd.read_parquet(PROCESSED / "nigeria_adm1_panel.parquet")
    assert sorted(g["state"]) == sorted(STATES)
    assert g.geometry.is_valid.all() and not g.geometry.is_empty.any() and g.geometry.notna().all()
    assert g["malaria_rdt"].notna().all() and g["u5mr"].notna().all()
    assert g["facility_delivery_2025"].notna().all() and g["basic_vaccination"].notna().all()
    assert g["zone"].notna().all()
    gk = gpd.read_file(PROCESSED / "nigeria_adm1_panel.gpkg", layer="adm1")
    assert len(gk) == 37


@needs_processed
def test_queen_adjacency_symmetric_connected_and_geographically_correct():
    from scipy.sparse.csgraph import connected_components
    A = np.load(PROCESSED / "adjacency_binary.npy")
    W = np.load(PROCESSED / "adjacency_rowstd.npy")
    order = json.loads((PROCESSED / "state_order.json").read_text())
    assert A.shape == (37, 37) and (A == A.T).all() and np.diag(A).sum() == 0
    assert (A.sum(1) > 0).all(), "no islands"
    assert connected_components(A, directed=False)[0] == 1
    np.testing.assert_allclose(W.sum(1), 1.0)
    np.testing.assert_allclose(W, row_standardise(A))
    pos = {s: i for i, s in enumerate(order)}
    for a, b in [("Lagos", "Ogun"), ("Kano", "Jigawa"), ("Federal Capital Territory", "Nasarawa"), ("Bayelsa", "Rivers")]:
        assert A[pos[a], pos[b]] == 1
    assert A[pos["Lagos"], pos["Kano"]] == 0
    assert set(np.array(order)[A[pos["Lagos"]] == 1]) == {"Ogun"}


# --------------------------------------------------------------------------- #
# 2. BYM2: scaling, convergence (R-hat < 1.05) and exceedance probabilities in [0, 1]
# --------------------------------------------------------------------------- #
def test_icar_scaling_factor_matches_analytic_values():
    from spatial_bayesian import icar_scaling_factor
    assert icar_scaling_factor(np.array([[0, 1], [1, 0]])) == pytest.approx(0.25)
    path3 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    Q = np.diag(path3.sum(1)) - path3
    vals, vecs = np.linalg.eigh(Q)
    Qp = (vecs[:, 1:] / vals[1:]) @ vecs[:, 1:].T
    assert icar_scaling_factor(path3) == pytest.approx(np.exp(np.mean(np.log(np.diag(Qp)))))
    with pytest.raises(ValueError):
        icar_scaling_factor(np.zeros((3, 3)))  # disconnected graph


def test_bym2_converges_on_small_synthetic_graph():
    from spatial_bayesian import diagnostics, fit_bym2
    rng = np.random.default_rng(0)
    n = 8  # ring graph
    A = np.zeros((n, n), int)
    for i in range(n):
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1
    truth = -0.5 + 0.6 * np.sin(np.arange(n) * 2 * np.pi / n)
    se = np.full(n, 0.2)
    y = truth + rng.normal(0, se)
    _, idata = fit_bym2(y, se, A, draws=500, tune=500, chains=4, sampler="pymc", seed=1, cores=1)
    d = diagnostics(idata)
    assert d["max_rhat"] < 1.05
    p = np.asarray(idata.posterior["p"])
    assert np.all((p > 0) & (p < 1))


@needs_reports
def test_real_posterior_converged_and_exceedance_valid():
    m = json.loads((REPORTS / "spatial_metrics.json").read_text())
    assert m["units"] == 37
    for ind, b in m["bym2"].items():
        assert b["mcmc"]["max_rhat"] < 1.05, ind
        assert b["mcmc"]["min_ess_bulk"] > 400, ind
        assert b["mcmc"]["divergences"] == 0, ind
        assert len(b["states"]) == 37
        for s in b["states"]:
            assert 0.0 <= s["exceedance_prob"] <= 1.0
            assert s["hdi94_low"] <= s["posterior_mean"] <= s["hdi94_high"]
            assert 0.0 <= s["shrinkage_factor"] <= 1.0
    for ind, sa in m["spatial_autocorrelation"].items():
        assert -1 <= sa["I"] <= 1 and 0 < sa["p_sim"] <= 1
        assert sum(sa["lisa_counts"].values()) == 37


@needs_reports
def test_posterior_draws_give_valid_exceedance_at_any_threshold():
    sys.path.insert(0, str(ROOT / "app"))
    with np.load(REPORTS / "posterior_draws.npz") as z:
        draws = {k: z[k] for k in z.files if k != "states"}
        assert len(z["states"]) == 37
    for d in draws.values():
        for thr in (0.0, np.median(d), d.max() + 1):
            e = (d > thr).mean(axis=0)
            assert e.shape == (37,) and np.all((e >= 0) & (e <= 1))


# --------------------------------------------------------------------------- #
# 3. Streamlit dashboard renders and reacts
# --------------------------------------------------------------------------- #
@needs_reports
def test_dashboard_boundaries_have_clockwise_exteriors():
    import geopandas as gpd
    g = gpd.read_file(REPORTS / "nigeria_adm1_boundaries.geojson")
    assert len(g) == 37 and sorted(g["state"]) == sorted(STATES)
    assert not g.geometry.exterior.is_ccw.any(), "plotly would fill the whole map"


@needs_reports
def test_streamlit_app_renders_and_updates():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
    assert "Nigeria subnational health risk" in at.title[0].value
    assert len(at.metric) == 4 and len(at.dataframe) == 1
    n_default = len(at.dataframe[0].value)
    assert 1 <= n_default <= 37
    at.sidebar.slider[0].set_value(at.sidebar.slider[0].min).run()   # lowest threshold -> more priority states
    assert not at.exception and len(at.dataframe[0].value) >= n_default
    at.sidebar.selectbox[0].select("u5mr").run()
    assert not at.exception and "per 1,000" in at.metric[0].value
    for layer in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(layer).run()
        assert not at.exception
