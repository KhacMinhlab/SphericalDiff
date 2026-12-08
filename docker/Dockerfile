# syntax=docker/dockerfile:1.7
# =============================================================================
# SphericalDiff - main runtime image (training, sampling, metrics, docking)
# =============================================================================
# Shares its pinned pip layer with docker/spherical_diff.def
# (docker/requirements.txt), so the Docker and Apptainer images install
# identical package versions.
#
# `nvcc` is not installed: torch 2.3.1+cu121 and the prebuilt PyG wheels need
# only the CUDA runtime, shipped by the nvidia-*-cu12 pip wheels, plus the host
# driver, injected at run time via `--gpus all` (Docker) or `--nv` (Apptainer).
# qvina2.1 is bundled at /opt/bin so analysis/docking.py finds it on PATH.
#
# Build:
#   docker build -f docker/Dockerfile -t sphericaldiff:dev .
#
# The build context MUST be the repository root (the trailing "."), because the
# image copies the project source and docker/requirements.txt out of it.
# Convert to Apptainer (after pushing to a registry):
#   apptainer build spherical_diff.sif docker://ghcr.io/<owner>/sphericaldiff:<tag>
# =============================================================================

FROM ubuntu:24.04

LABEL org.opencontainers.image.title="SphericalDiff" \
      org.opencontainers.image.description="E(3)-equivariant many-body diffusion for structure-based drug design" \
      org.opencontainers.image.source="https://github.com/KhacMinhlab/SphericalDiff" \
      org.opencontainers.image.licenses="CC-BY-NC-SA-4.0"

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    CONDA_DIR=/opt/miniforge3 \
    CONDA_ENV=sphericaldiff_env

# --- 1. OS-level dependencies ------------------------------------------------
# libxrender1/libxext6/libsm6 are needed by RDKit drawing, libgomp1 by
# torch/OpenMP, libxml2 by openbabel.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        git \
        gcc \
        libgomp1 \
        libsm6 \
        libxext6 \
        libxml2 \
        libxrender1 \
        make \
        pciutils \
        wget \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# --- 2. Miniforge3 -----------------------------------------------------------
# Override MINIFORGE_URL with a versioned release URL for a fully byte-pinned
# build, e.g.
#   --build-arg MINIFORGE_URL=https://github.com/conda-forge/miniforge/releases/download/24.11.3-2/Miniforge3-Linux-x86_64.sh
ARG MINIFORGE_URL=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
RUN wget -q -O /tmp/miniforge.sh "${MINIFORGE_URL}" \
    && bash /tmp/miniforge.sh -b -p "${CONDA_DIR}" \
    && rm -f /tmp/miniforge.sh \
    && "${CONDA_DIR}/bin/conda" clean -afy

# --- 3. Conda environment (versions pinned from environment.yml) -------------
# These are the packages that must come from conda-forge rather than pip:
# openbabel and smina ship compiled binaries, scikit-learn/joblib keep the
# exact build used for the paper.
RUN "${CONDA_DIR}/bin/conda" create -y -n "${CONDA_ENV}" -c conda-forge \
        python=3.11.17 \
        pip=25.2 \
        joblib=1.5.3 \
        scikit-learn=1.7.2 \
        openbabel=3.1.1 \
        smina=2020.12.10 \
        ipykernel=7.0.1 \
        ipython=8.37.0 \
        jupyter_client=8.6.3 \
    && "${CONDA_DIR}/bin/conda" clean -afy

# Put the env on PATH instead of relying on `conda activate`: Apptainer's
# `exec` bypasses ENTRYPOINT, so PATH/ENV is the only portable mechanism.
ENV ENV_PREFIX=${CONDA_DIR}/envs/sphericaldiff_env
ENV PATH=${CONDA_DIR}/envs/sphericaldiff_env/bin:/opt/bin:${CONDA_DIR}/bin:${PATH}

# Conda's activation hooks normally export BABEL_DATADIR/BABEL_LIBDIR for
# openbabel; since we skip activation, point them at version-less symlinks so
# the paths stay valid whatever patch version conda resolved.
RUN ln -sfn "$(ls -d ${ENV_PREFIX}/share/openbabel/* | head -1)" "${ENV_PREFIX}/share/openbabel-data" \
    && ln -sfn "$(ls -d ${ENV_PREFIX}/lib/openbabel/* | head -1)" "${ENV_PREFIX}/lib/openbabel-libs"
ENV BABEL_DATADIR=${CONDA_DIR}/envs/sphericaldiff_env/share/openbabel-data \
    BABEL_LIBDIR=${CONDA_DIR}/envs/sphericaldiff_env/lib/openbabel-libs

# analysis/docking.py calls `smina.static`; conda-forge may only ship `smina`.
RUN if [ ! -x "${ENV_PREFIX}/bin/smina.static" ]; then \
        ln -s "${ENV_PREFIX}/bin/smina" "${ENV_PREFIX}/bin/smina.static"; \
    fi

# --- 4. Python packages (pinned, identical to spherical_diff.def) ------------
COPY docker/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

# --- 5. QuickVina 2 ----------------------------------------------------------
# analysis/docking.py resolves `qvina2.1` from PATH when conda_bin_dir is empty.
ARG QVINA_URL=https://github.com/QVina/qvina/raw/master/bin/qvina2.1
RUN mkdir -p /opt/bin \
    && wget -q -O /opt/bin/qvina2.1 "${QVINA_URL}" \
    && chmod +x /opt/bin/qvina2.1 \
    && head -c 4 /opt/bin/qvina2.1 | grep -q 'ELF'

# --- 6. Jupyter kernel (optional, for interactive exploration) ---------------
RUN python -m ipykernel install --prefix="${ENV_PREFIX}" \
        --name python_sphericaldiff --display-name "Python SphericalDiff"

# --- 7. Runtime environment --------------------------------------------------
ENV PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    OMP_NUM_THREADS=4 \
    WANDB_MODE=offline

# --- 8. Build-time verification (mirrors the %test section of the .def) ------
RUN python --version \
    && python -c "import numpy, pandas, scipy, sklearn, matplotlib, seaborn, yaml; print('scientific stack OK')" \
    && python -c "import torch; print('torch', torch.__version__, 'OK')" \
    && python -c "import torch_geometric, torch_scatter, torch_sparse, torch_cluster, torch_spline_conv; print('pyg + extensions OK')" \
    && python -c "import e3nn, mace; print('e3nn + mace-torch OK')" \
    && python -c "import rdkit; print('rdkit', rdkit.__version__, 'OK')" \
    && python -c "from openbabel import pybel; print('openbabel', pybel.ob.OBReleaseVersion(), 'OK')" \
    && python -c "import Bio, ase, pytorch_lightning, wandb; print('bio/ase/lightning/wandb OK')" \
    && command -v smina.static && command -v qvina2.1

# --- 9. Project code ---------------------------------------------------------
# Copied last so dependency layers stay cached across code changes.
# Mount your own working copy over it during development:
#   docker run --gpus all -v "$PWD:/opt/sphericaldiff" ...
COPY . /opt/sphericaldiff
ENV PYTHONPATH=/opt/sphericaldiff
WORKDIR /opt/sphericaldiff

RUN python -c "import constants, utils, geometry_utils; print('SphericalDiff modules importable')"

CMD ["bash"]
