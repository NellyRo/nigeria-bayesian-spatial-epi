"""Nigeria subnational health risk dashboard (Streamlit).

Loads precomputed outputs (no MCMC at page load):
* reports/posterior_state_estimates.csv  crude and BYM2 posterior summaries per state
* reports/posterior_draws.npz            thinned posterior draws (exceedance at any threshold)
* reports/nigeria_adm1_boundaries.geojson
* reports/spatial_metrics.json           Moran's I and MCMC diagnostics

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

MODELLED = {
    "malaria_rdt": "Malaria prevalence by RDT, children 6-59 months (NDHS 2018)",
    "u5mr": "Under-5 mortality, 10 years before NDHS 2018 (per 1,000)",
}
LAYERS = {
    "Crude DHS estimate": "crude",
    "Bayesian smoothed estimate (BYM2 posterior mean)": "posterior_mean",
    "Posterior uncertainty (94% HDI width)": "hdi94_width",
    "Exceedance probability P(risk > threshold)": "exceedance_at_threshold",
}


@st.cache_data
def load_outputs():
    est = pd.read_csv(REPORTS / "posterior_state_estimates.csv")
    with np.load(REPORTS / "posterior_draws.npz") as z:
        draws = {k: z[k] for k in z.files if k != "states"}
        states = [str(s) for s in z["states"]]
    geo = json.loads((REPORTS / "nigeria_adm1_boundaries.geojson").read_text())
    metrics = json.loads((REPORTS / "spatial_metrics.json").read_text())
    return est, draws, states, geo, metrics


def exceedance(draws: np.ndarray, threshold: float) -> np.ndarray:
    """Posterior probability that each state's risk exceeds the threshold."""
    return (draws > threshold).mean(axis=0)


def priority_table(df: pd.DataFrame, prob_cutoff: float) -> pd.DataFrame:
    cols = ["state", "zone", "crude", "posterior_mean", "hdi94_low", "hdi94_high", "exceedance_at_threshold",
            "lisa_cluster"]
    out = df.loc[df["exceedance_at_threshold"] >= prob_cutoff, cols]
    out = out.sort_values(["exceedance_at_threshold", "posterior_mean"], ascending=False).reset_index(drop=True)
    out.insert(0, "priority_rank", np.arange(1, len(out) + 1))
    return out.round(3)


def main() -> None:
    st.set_page_config(page_title="Nigeria subnational health risk", layout="wide")
    est, draws, states, geo, metrics = load_outputs()

    st.title("Nigeria subnational health risk: Bayesian small-area estimates")
    st.caption("36 states + FCT. Crude DHS survey estimates vs BYM2 spatially smoothed posteriors. "
               "Boundaries: geoBoundaries (GRID3, CC BY 4.0). Data: DHS Program STATcompiler.")

    with st.sidebar:
        st.header("Settings")
        ind = st.selectbox("Indicator", list(MODELLED), format_func=MODELLED.get)
        df = est[est["indicator"] == ind].set_index("state").loc[states].reset_index()
        unit = df["unit"].iloc[0]
        national = float(df["national_threshold"].iloc[0])
        lo, hi = float(np.floor(df["hdi94_low"].min())), float(np.ceil(df["hdi94_high"].max()))
        threshold = st.slider(f"Risk threshold ({unit})", min_value=lo, max_value=hi, value=national,
                              step=0.5 if unit == "%" else 1.0,
                              help=f"National DHS value: {national:g} {unit}")
        prob_cutoff = st.slider("Minimum P(risk > threshold) for priority", 0.5, 0.99, 0.90, 0.01)
        layer_name = st.radio("Map layer", list(LAYERS))

    df["exceedance_at_threshold"] = exceedance(draws[ind], threshold)
    layer = LAYERS[layer_name]

    b = metrics["bym2"][ind]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("National DHS value", f"{national:g} {unit}")
    c2.metric("Global Moran's I", f"{metrics['spatial_autocorrelation'][ind]['I']:.2f}",
              help=f"Permutation p = {metrics['spatial_autocorrelation'][ind]['p_sim']}")
    c3.metric("Spatial share of variation (rho)", f"{b['hyperparameters']['rho']['mean']:.2f}")
    c4.metric("Max R-hat / divergences", f"{b['mcmc']['max_rhat']:.3f} / {b['mcmc']['divergences']}")

    is_prob = layer == "exceedance_at_threshold"
    fig = px.choropleth(df, geojson=geo, locations="state", featureidkey="properties.state", color=layer,
                        color_continuous_scale="Blues" if is_prob else "YlOrRd",
                        range_color=(0, 1) if is_prob else None,
                        hover_name="state",
                        hover_data={"state": False, "crude": ":.1f", "posterior_mean": ":.1f", "hdi94_low": ":.1f",
                                    "hdi94_high": ":.1f", "exceedance_at_threshold": ":.2f", "lisa_cluster": True},
                        labels={"crude": "Crude", "posterior_mean": "Smoothed", "hdi94_low": "94% HDI low",
                                "hdi94_high": "94% HDI high", "hdi94_width": "94% HDI width",
                                "exceedance_at_threshold": f"P(> {threshold:g})", "lisa_cluster": "LISA"})
    # Fill the panel: Mercator projection fitted to Nigeria, map domain spanning the whole figure,
    # and a slim colour bar placed inside the figure so it does not shrink the map.
    fig.update_geos(fitbounds="locations", visible=False, projection_type="mercator",
                    domain=dict(x=[0, 0.92], y=[0, 1]))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=500,
                      coloraxis_colorbar=dict(thickness=14, len=0.75, x=0.93, xanchor="left",
                                              title=dict(side="right")))

    left, right = st.columns([3, 2])
    with left:
        st.subheader(layer_name)
        st.plotly_chart(fig, width="stretch")
    with right:
        pri = priority_table(df, prob_cutoff)
        st.subheader(f"Priority states: P(risk > {threshold:g} {unit}) >= {prob_cutoff:.2f}")
        st.write(f"**{len(pri)}** of 37 states meet the criterion.")
        st.dataframe(pri, hide_index=True, width="stretch")
        st.download_button("Download action list (CSV)", pri.to_csv(index=False).encode(),
                           file_name=f"priority_states_{ind}_gt{threshold:g}.csv", mime="text/csv")

    with st.expander("How to read this"):
        st.markdown(
            "- **Crude estimate**: the DHS survey value for each state, noisy where few children were sampled.\n"
            "- **Smoothed estimate**: BYM2 posterior mean; borrows strength from neighbouring states in proportion "
            "to how imprecise each state's survey estimate is.\n"
            "- **Exceedance probability**: posterior probability that the state's true value is above the "
            "threshold; recomputed live from posterior draws as you move the slider.\n"
            "- Priority = high *certainty* of exceeding the threshold, not just a high point estimate.")


if __name__ == "__main__":  # true under `streamlit run` and streamlit.testing.v1.AppTest
    main()
