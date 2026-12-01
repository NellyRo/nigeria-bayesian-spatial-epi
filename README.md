# Nigeria Bayesian Spatial Epidemiology: Small-Area Health Risk Mapping

## At a glance

| | |
|---|---|
| **Question** | Which Nigerian states have high-certainty excess child malaria and mortality risk, once survey noise is accounted for? |
| **Data** | geoBoundaries Admin-1 boundaries (36 states + FCT) and DHS state indicators (Nigeria DHS 2018 and 2025). |
| **Methods** | Queen contiguity, Moran's I and LISA, BYM2 Bayesian small-area model in PyMC, exceedance probabilities, interactive Streamlit dashboard. |
| **Key result** | Strong spatial clustering (Moran's I **0.40–0.76**). **12** states (malaria) and **8** (under-5 mortality) exceed the national rate with at least 90% posterior probability; the model converged (R-hat ≤ 1.004, 0 divergences). |
| **Engineering** | Interactive dashboard, 18 tests (harmonisation, MCMC convergence, dashboard), Docker. |

![Exceedance probability map](reports/exceedance_probability_map.png)

A reproducible, CPU-only pipeline for **Bayesian small-area estimation (SAE)** of child-health risk across **Nigeria's 36 states + the Federal Capital Territory**. It comes with an **interactive Streamlit dashboard** for policy and NGO prioritisation. The pipeline:

1. downloads official **Admin-1 boundaries** (geoBoundaries / GRID3) and **state-level DHS survey indicators** (DHS Program API), all SHA-256 pinned;
2. harmonises state names, joins all **37 units with zero unmatched names**, and builds a **Queen contiguity** graph;
3. quantifies spatial dependence with **Global Moran's I** and **LISA** hotspot/coldspot clusters;
4. fits a **BYM2** hierarchical spatial model in **PyMC 6**, with NUTS on PyTensor's **Numba CPU backend**, giving smoothed state estimates, 94% HDIs, shrinkage factors and **exceedance probabilities**;
5. serves everything in a dashboard that loads instantly, with no MCMC at page load.

Every number and map below comes from a real end-to-end run on the downloaded data, reproduced in a clean Docker build.

> **Read this first: which survey.** The DHS API's `selectSurveys=latest` returns the **2025 Nigeria DHS**, which so far publishes only **facility delivery** at state level among the four requested indicators. The two modelled outcomes (**malaria prevalence by RDT** and **under-5 mortality**) therefore come from the **2018 NDHS**, the most recent survey publishing them by state *with design-based confidence intervals*. Facility delivery (2025) and basic vaccination (2018) are used as crude context layers, because DHS publishes no confidence intervals for them and modelling them would require inventing sampling variances.

---

## 1. Why Bayesian small-area estimation?

A national survey such as the DHS samples a few hundred children per state. **State-level estimates are therefore noisy**: their 95% confidence intervals for malaria prevalence average **18.5 percentage points** wide, and for under-5 mortality **46 per 1,000**. Ranking states on these raw numbers risks prioritising a state because of sampling noise rather than real risk.

Small-area models **borrow strength**: each state's estimate is pulled towards a value predicted from its neighbours and the national level, **in proportion to how imprecise its own survey estimate is**. Precisely measured states barely move; noisy states move more. The result is a full posterior distribution per state. That allows questions such as *"how sure are we that Kebbi's malaria prevalence exceeds the national 36.2%?"*, which a point estimate can't answer.

Smoothing is justified only if risk is **spatially structured**. Moran's I tests that first, and it is strongly significant here (section 4).

## 2. Data & spatial harmonisation

| Source | Content |
|---|---|
| geoBoundaries `gbOpen/NGA/ADM1` (GRID3 2022, CC BY 4.0), simplified GeoJSON | 37 polygons, all valid |
| DHS API, `selectSurveys=latest` (exact requested query) | NDHS 2025: facility delivery by state |
| DHS API, NDHS 2018 | Malaria by RDT (children 6–59 months) and under-5 mortality (10 years before the survey), both **with 95% CIs**; basic vaccination (`CH_VACC_C_BAS`, the state-level ID) |
| DHS API, national | Thresholds: **malaria 36.2%**, **under-5 mortality 129 per 1,000** (10-year period, matching the state estimates) |

* **Name normalisation:** `src/spatial_prep.py` maps every known variant to one canonical name. For example, `"FCT - Abuja"`, `"FCT Abuja"`, `"Abuja"` and `"Abuja Federal Capital Territory"` all become `"Federal Capital Territory"`; `"Nassarawa"` becomes `"Nasarawa"`; `"Akwa-Ibom"` becomes `"Akwa Ibom"`. The run fails if any boundary or survey label is unmatched. In this data, **37/37 boundaries and 37/37 DHS states match**; the only variants actually present were geoBoundaries' "Abuja Federal Capital Territory" and DHS's "FCT Abuja".
* **Queen contiguity:** 86 neighbour pairs, symmetric, **one connected component, no islands**. Each state has 1–10 neighbours (mean 4.6). Spot-checked against real geography: Lagos borders only Ogun; FCT borders Kaduna, Kogi, Nasarawa and Niger. The binary matrix feeds the ICAR prior; the row-standardised matrix feeds Moran's I and LISA.
* **Reproducibility:** `reports/data_manifest.json` (tracked) pins the URL and SHA-256 of every raw file. If an upstream file changes, `download_data.py` stops; `--accept-new-version` re-pins it.

## 3. Model specification

**Spatial autocorrelation.** Global Moran's I uses row-standardised Queen weights, with a pseudo p-value from **9,999 permutations**. **LISA** (local Moran's I, 9,999 conditional permutations) classifies states with pseudo p < 0.05 as High-High hotspots, Low-Low coldspots, or High-Low / Low-High spatial outliers. With 37 local tests and no multiple-testing correction, LISA clusters are exploratory.

**BYM2 area-level model** (Riebler et al. 2016), in the Fay–Herriot tradition, with the survey's own sampling error as known variance:

```
logit(direct estimate_i) ~ Normal(eta_i, se_i)                 se_i from the DHS 95% CI on the logit scale
eta_i = beta0 + sigma * ( sqrt(rho / s) * phi_i + sqrt(1 - rho) * theta_i )
phi   ~ ICAR(Queen adjacency)                                    spatially structured
theta_i ~ Normal(0, 1)                                           unstructured heterogeneity
beta0 ~ Normal(0, 2),  sigma ~ HalfNormal(2),  rho ~ Beta(0.5, 0.5)
```

* `s = 0.397` is the ICAR scaling factor: the geometric mean of the diagonal of the Laplacian's generalised inverse. It makes `sigma` the marginal SD of the total random effect and `rho` the share of it that is spatially structured.
* **Sampling:** PyMC 6.4 NUTS, with the model compiled by PyTensor's Numba backend, **4 chains × 2,000 draws** after 2,000 tuning steps, `target_accept = 0.95`.
* **Outputs per state:**
  * posterior mean and **94% HDI**;
  * **exceedance probability** `P(risk > national value)`;
  * **shrinkage factor** `E[se_i² / (se_i² + sigma²)]`: the weight given to the spatial model rather than the state's own survey;
  * the reduction in logit-scale standard error.

## 4. Results (real run; source: [`reports/spatial_metrics.json`](reports/spatial_metrics.json))

### Spatial dependence

| Indicator | Global Moran's I | Permutation p | LISA hotspots (High-High) | LISA coldspots (Low-Low) | Outliers |
|---|---:|---:|---|---|---|
| Malaria by RDT (2018) | **0.40** | 0.0001 | Kebbi, Niger, Sokoto, Zamfara | Abia, Akwa Ibom, Anambra, Delta, Imo, Rivers | none |
| Under-5 mortality (2018) | **0.56** | 0.0001 | Bauchi, Jigawa, Kano, Katsina, Sokoto, Yobe, Zamfara | Abia, Delta, Lagos, Ogun, Osun, Oyo, Rivers | Kogi (High-Low), Niger (Low-High) |
| Facility delivery (2025) | **0.76** | 0.0001 | 9 southern states + Kogi | 9 north-western and north-eastern states | none |
| Basic vaccination (2018) | **0.40** | 0.0004 | Abia, Anambra, Delta, Edo, Imo, Rivers | Katsina, Kebbi, Niger, Sokoto, Yobe, Zamfara | Kogi (Low-High) |

All four indicators are strongly spatially clustered, with a clear **north–south divide**: the north-west carries both the highest malaria and child mortality and the lowest facility-delivery and vaccination coverage.

![LISA clusters](reports/lisa_hotspots_map.png)

### BYM2 posterior

| | Malaria by RDT | Under-5 mortality |
|---|---:|---:|
| MCMC: max R-hat / min bulk ESS / divergences | **1.004 / 839 / 0** | **1.003 / 865 / 0** |
| ρ, spatial share of variation (94% HDI) | **0.90** (0.65–1.00) | **0.80** (0.49–1.00) |
| σ, total random-effect SD, logit scale (94% HDI) | 0.63 (0.48–0.81) | 0.43 (0.31–0.54) |
| Mean width: crude 95% CI → posterior 94% HDI | 18.5 → 16.5 points | 45.7 → 41.5 per 1,000 |
| Mean shrinkage factor | 0.13 | 0.11 |
| Largest shift (crude → smoothed) | Kogi: 46.0 → 41.7% | Anambra: 58 → 72 per 1,000 |
| Correlation, crude vs smoothed | 0.996 | 0.997 |
| States with P(> national) ≥ 0.90 | **12** | **8** |
| States with P(> national) ≤ 0.10 | 11 | 24 |
| Uncertain (0.10–0.90) | 14 | 5 |

**Priority states** (P ≥ 0.90 of exceeding the national value):
* **Malaria:** Osun, Kebbi, Katsina, Jigawa, Sokoto, Gombe, Ebonyi, Bauchi, Zamfara, Ekiti, Niger, Kano.
* **Under-5 mortality:** Gombe, Jigawa, Kebbi, Katsina, Sokoto, Kaduna, Kano, Bauchi.

**Where smoothing matters most** (highest shrinkage factor):

| Indicator | State | Crude (95% CI) | Smoothed (94% HDI) | Shrinkage |
|---|---|---|---|---:|
| Under-5 mortality | Anambra | 58 (23–93) | 72 (42–100) | 0.44 |
| Under-5 mortality | Ogun | 30 (17–43) | 40 (26–55) | 0.25 |
| Malaria | Lagos | 3.4% (1.2–5.6) | 5.3% (2.2–9.0) | 0.30 |
| Malaria | Edo | 19.1% (9.9–28.2) | 22.3% (14.1–31.7) | 0.22 |

![Crude vs smoothed](reports/raw_vs_smoothed_map.png)

![Exceedance probabilities](reports/exceedance_probability_map.png)

### Interpretation

* **Smoothing is modest overall, and that's correct.** DHS state samples are fairly large, so the model gives on average only 11–13% weight to neighbours. It moves the *imprecise* estimates, such as Anambra's under-5 mortality (CI 23–93) and Lagos's very low malaria, and leaves precise ones like Kebbi's 76.8% nearly unchanged (74.2%). The crude ranking is largely confirmed (correlation 0.996).
* **The policy value is the exceedance probability.** It separates high-certainty states (12 for malaria, 8 for under-5 mortality; Bauchi, Gombe, Jigawa, Kano, Katsina, Kebbi and Sokoto are on both lists) from states whose apparent excess may be noise. For example, Kwara's malaria point estimate of 44% looks high, but P(> 36.2%) is only 0.87.
* **Risk is strongly spatial** (ρ = 0.80–0.90): most between-state variation follows the regional gradient, not idiosyncratic state effects. That supports regional rather than purely state-by-state targeting in the north-west and north-east.
* **Several southern states, notably Osun, Ekiti and Ebonyi, exceed the national malaria rate with high certainty** despite the southern coldspot, so north-only targeting would miss them.

## 5. Interactive dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard loads precomputed outputs from `reports/`, so it starts instantly:
* a **Plotly choropleth** of the 37 states, switchable between *crude rate*, *BYM2 smoothed estimate*, *posterior uncertainty* (94% HDI width) and *exceedance probability*;
* an **indicator selector** (malaria / under-5 mortality) with headline metrics: national value, Moran's I, ρ, and R-hat with divergences;
* a **policy threshold slider**: exceedance probabilities are **recomputed live from 2,000 stored posterior draws** for any threshold, not only the national value;
* a **minimum-certainty slider** and a **ranked priority table**, with a **downloadable CSV action list**.

## 6. Repository layout

```
.
├── Dockerfile                    # pipeline + tests; can also serve the dashboard
├── requirements.txt              # pinned versions
├── README.md
├── src/
│   ├── download_data.py          # geoBoundaries + DHS API, SHA-256 manifest, --accept-new-version
│   ├── spatial_prep.py           # name normalisation, 37-unit join, Queen weights, GPKG/GeoParquet
│   └── spatial_bayesian.py       # Moran's I, LISA, BYM2 (PyMC), exceedance, maps, dashboard inputs
├── app/
│   └── streamlit_app.py          # interactive dashboard
├── tests/
│   └── test_spatial.py           # 18 tests: harmonisation & adjacency, MCMC, dashboard
├── reports/                      # tracked outputs of the real run (also the dashboard's inputs)
│   ├── spatial_metrics.json, spatial_prep_summary.json, data_manifest.json
│   ├── posterior_state_estimates.csv, posterior_draws.npz, nigeria_adm1_boundaries.geojson
│   └── raw_vs_smoothed_map.png, exceedance_probability_map.png, lisa_hotspots_map.png
└── data/                         # git-ignored; recreated by the scripts
    ├── raw/                      # boundaries GeoJSON + DHS API JSON
    └── processed/                # nigeria_adm1_panel.gpkg / .parquet, adjacency matrices
```

## 7. Running it

### Locally (Python 3.13, CPU)

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python src/download_data.py
```

```bash
python src/spatial_prep.py
```

```bash
python src/spatial_bayesian.py
```

```bash
python -m pytest -v
```

```bash
streamlit run app/streamlit_app.py
```

The modelling step takes about 2–4 minutes on 4 CPU cores, mostly compiling and sampling two BYM2 models.

**MCMC reproducibility:** sampling is seeded, so re-runs on the same machine give identical numbers. Across machines, tiny floating-point differences change the exact draws. Between a local run and the clean Docker run, posterior means differed by at most 0.14 percentage points (malaria) and 0.43 per 1,000 (under-5 mortality), and exceedance probabilities by at most 0.015, with identical priority lists. The committed results come from the Docker run. If DHS or geoBoundaries have republished a file since the manifest was pinned, `download_data.py` stops and names the changed files. To accept the new versions, run:

```bash
python src/download_data.py --accept-new-version
```

### Docker

```bash
docker build -t nigeria-bayesian-spatial-epi .
```

Run the full pipeline and tests:

```bash
docker run --rm -v "$PWD/reports:/app/reports" nigeria-bayesian-spatial-epi
```

Serve the dashboard at http://localhost:8501:

```bash
docker run --rm -p 8501:8501 nigeria-bayesian-spatial-epi streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.headless true
```

If Docker Hub rate-limits the base image, add `--build-arg BASE_IMAGE=mirror.gcr.io/library/python:3.13-slim`.

## 8. Tests

`pytest` runs 18 tests. All of them pass, both locally and in Docker.

1. **Harmonisation and adjacency:**
   * every listed name variant maps to its canonical state, and an unknown name raises an error;
   * the panel has exactly 36 states + FCT with valid, non-empty geometries and no missing indicators;
   * the adjacency is symmetric, connected and island-free, row-standardised weights sum to 1, and known borders are present (Lagos–Ogun, FCT–Nasarawa) while non-borders are absent.
2. **MCMC:**
   * the ICAR scaling factor matches analytic values, and a disconnected graph is rejected;
   * a BYM2 fit on a synthetic ring graph converges (R-hat < 1.05);
   * on the real posteriors: max R-hat < 1.05, bulk ESS > 400, zero divergences, exceedance probabilities in [0, 1], HDIs containing their means, shrinkage in [0, 1];
   * posterior draws give valid exceedance at any threshold.
3. **Dashboard:**
   * `streamlit.testing.v1.AppTest` renders the app without exceptions;
   * lowering the threshold enlarges the priority list, switching indicator updates the metrics, and every map layer renders;
   * the boundary file has clockwise outer rings, which Plotly needs to draw states rather than fill the whole map.

## 9. Limitations

* The modelled indicators come from the **2018** NDHS. They will be updated when the 2025 survey publishes state-level malaria and mortality estimates with CIs.
* The area-level model treats DHS sampling variances as known and uses no covariates. A model with covariates (for example rainfall or bed-net coverage), or a unit-level model on DHS microdata (which requires registration), could sharpen the estimates.
* State-level estimates hide large within-state variation (local government areas).
* Exceedance is measured against the national DHS *point* value. Priorities depend on that threshold, which is why the dashboard makes it adjustable.

## 10. Development notes

Three problems were caught and fixed during development, before the final run:

1. **ICAR scaling factor.** The first version computed it with `numpy.linalg.pinv`, whose default cut-off failed to treat the Laplacian's ~10⁻¹⁴ null eigenvalue as zero. The factor came out as about 10¹², which effectively **switched off the spatial component**: ρ just returned its prior. It now uses an explicit eigendecomposition (s = 0.397), and a test checks it against analytic values.
2. **Sampler option.** PyMC 6.4 has no `nuts_sampler="numba"`. The Numba CPU backend is used through PyTensor compilation (`compile_kwargs={"mode": "NUMBA"}`) with PyMC's own NUTS.
3. **Map rendering.** geoBoundaries polygons have counter-clockwise outer rings, which Plotly draws as "everything except the state", producing a solid-coloured map. The dashboard's boundary file is re-oriented to clockwise rings, and a test guards against regression.

## Data & licences

* **Boundaries:** geoBoundaries (Runfola et al. 2020), source GRID3, **CC BY 4.0**. A copy of the simplified geometry is included in `reports/` for the dashboard, with this attribution.
* **Health indicators:** The DHS Program STATcompiler API (ICF), Nigeria DHS 2018 and 2025.

> Riebler A, Sørbye SH, Simpson D, Rue H. An intuitive Bayesian spatial model for disease mapping that accounts for scaling. *Stat Methods Med Res* 2016;25:1145–1165.
>
> Besag J, York J, Mollié A. Bayesian image restoration, with two applications in spatial statistics. *Ann Inst Stat Math* 1991;43:1–20.
>
> Anselin L. Local indicators of spatial association — LISA. *Geogr Anal* 1995;27:93–115.
>
> Runfola D, et al. geoBoundaries: A global database of political administrative boundaries. *PLoS ONE* 2020;15:e0231866.

## License

The code in this repository is released under the [MIT License](LICENSE), Copyright (c) 2026 Nelly Eke Okoroafo. The MIT License covers the code only. The datasets and pretrained models it downloads remain under their own licences and terms of use, as listed above.
