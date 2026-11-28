# End-to-end run: download -> spatial prep -> Moran/LISA + BYM2 -> tests (CPU only).
# The image can also serve the dashboard (see README).
# Override with --build-arg BASE_IMAGE=... to use a registry mirror.
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

# g++: PyTensor compiles models to C (used by the test-suite sampler)
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY app/ app/
COPY tests/ tests/
COPY README.md .
COPY reports/ reports/

EXPOSE 8501

# Full pipeline + tests (about 5 minutes on 4 CPU cores):
#   docker run --rm -v "$PWD/reports:/app/reports" nigeria-bayesian-spatial-epi
# Dashboard only (uses the committed reports/):
#   docker run --rm -p 8501:8501 nigeria-bayesian-spatial-epi \
#       streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.headless true
CMD ["sh", "-c", "set -e; \
python src/download_data.py && \
python src/spatial_prep.py && \
python src/spatial_bayesian.py && \
python -m pytest -v"]
