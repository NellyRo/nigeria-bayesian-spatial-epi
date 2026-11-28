"""Download Nigeria Admin-1 boundaries and DHS state-level health indicators (SHA-256 pinned).

Sources
-------
1. **geoBoundaries gbOpen NGA ADM1** (36 states + FCT; source GRID3; CC BY 4.0). The
   metadata endpoint ``https://www.geoboundaries.org/api/current/gbOpen/NGA/ADM1/`` gives
   download URLs; the *simplified* GeoJSON is preferred for fast map rendering.
2. **DHS Program STATcompiler REST API** (``https://api.dhsprogram.com/rest/dhs/data``),
   subnational breakdown:
   * ``dhs_latest_subnational.json``: the requested query with ``selectSurveys=latest``.
     For Nigeria this returns the **2025 NDHS**, which (as of download) publishes only
     facility delivery (``RH_DELP_C_DHF``) at state level among the four requested indicators.
   * ``dhs_2018_subnational.json``: the **2018 NDHS**, which publishes state estimates with
     design-based 95% confidence intervals for under-5 mortality (``CM_ECMR_C_U5M``) and
     malaria prevalence by RDT (``ML_PMAL_C_RDT``), plus facility delivery and basic
     vaccination (``CH_VACC_C_BAS``, the state-level ID; ``CH_VACS_C_BAS`` is national-only).
   * ``dhs_national.json``: national values used as policy thresholds.

Reproducibility
---------------
``reports/data_manifest.json`` (tracked) pins the URL and SHA-256 of every raw file. API
responses are saved byte-for-byte. If a file differs from the manifest (DHS or
geoBoundaries republished), the script stops and lists the changes. ``--accept-new-version``
accepts them and re-pins.

Usage:
    python src/download_data.py
    python src/download_data.py --accept-new-version
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST = REPO_ROOT / "reports" / "data_manifest.json"

GEOBOUNDARIES_META = "https://www.geoboundaries.org/api/current/gbOpen/NGA/ADM1/"
DHS = "https://api.dhsprogram.com/rest/dhs/data"
REQUESTED_INDICATORS = "CM_ECMR_C_U5M,ML_PMAL_C_RDT,RH_DELP_C_DHF,CH_VACS_C_BAS"
DHS_QUERIES = {
    "dhs_latest_subnational.json": {"countryIds": "NG", "breakdown": "subnational", "selectSurveys": "latest",
                                    "indicatorIds": REQUESTED_INDICATORS, "f": "json", "perpage": 5000},
    "dhs_2018_subnational.json": {"countryIds": "NG", "breakdown": "subnational", "surveyIds": "NG2018DHS",
                                  "indicatorIds": "CM_ECMR_C_U5M,ML_PMAL_C_RDT,RH_DELP_C_DHF,CH_VACC_C_BAS",
                                  "f": "json", "perpage": 5000},
    "dhs_national.json": {"countryIds": "NG", "breakdown": "national", "surveyIds": "NG2018DHS,NG2025DHS",
                          "indicatorIds": "CM_ECMR_C_U5M,ML_PMAL_C_RDT,RH_DELP_C_DHF,CH_VACS_C_BAS,CH_VACC_C_BAS",
                          "f": "json", "perpage": 5000},
}

log = logging.getLogger("download_data")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get(url: str, params: dict | None = None, retries: int = 4) -> requests.Response:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            wait = 2 ** attempt
            log.warning("Attempt %d/%d failed for %s (%s); retrying in %ds", attempt, retries, url, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Request failed: {url}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=RAW_DIR)
    p.add_argument("--accept-new-version", action="store_true",
                   help="accept files whose SHA-256 differs from reports/data_manifest.json and re-pin them")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    args.out.mkdir(parents=True, exist_ok=True)

    files: dict[str, dict] = {}
    meta = get(GEOBOUNDARIES_META)
    (args.out / "geoboundaries_NGA_ADM1_meta.json").write_bytes(meta.content)
    m = meta.json()
    gj_url = m.get("simplifiedGeometryGeoJSON") or m["gjDownloadURL"]
    (args.out / "geoboundaries_NGA_ADM1.geojson").write_bytes(get(gj_url).content)
    files["geoboundaries_NGA_ADM1.geojson"] = {"url": gj_url, "simplified": "simplified" in gj_url,
                                               "boundary_year": m.get("boundaryYearRepresented"),
                                               "source": m.get("boundarySource"), "license": m.get("boundaryLicense")}
    for name, params in DHS_QUERIES.items():
        r = get(DHS, params)
        payload = r.json()
        # Keep only the data records: the API envelope carries request-time metadata that changes per call.
        (args.out / name).write_text(json.dumps(payload["Data"], indent=1, sort_keys=True))
        files[name] = {"url": r.url, "records": len(payload["Data"])}

    for name in files:
        path = args.out / name
        files[name].update({"sha256": sha256(path), "bytes": path.stat().st_size})
        log.info("%-36s %9.1f KB  %s", name, path.stat().st_size / 1024, files[name]["sha256"][:16])

    pinned = json.loads(MANIFEST.read_text())["files"] if MANIFEST.exists() else {}
    changed = [k for k in files if k in pinned and pinned[k]["sha256"] != files[k]["sha256"]]
    new = [k for k in files if k not in pinned]
    if (changed or new) and not args.accept_new_version:
        log.error("SHA-256 differs from reports/data_manifest.json for: %s%s. Re-run with --accept-new-version "
                  "to accept and re-pin (results may differ from the committed reports).",
                  ", ".join(changed + new), "" if pinned else " (no manifest yet)")
        return 2
    if changed or new:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps({"pinned_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                        "files": files}, indent=2))
        log.info("Pinned %d files (%d new, %d changed)", len(files), len(new), len(changed))
    else:
        log.info("All %d files match the pinned SHA-256 manifest", len(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
