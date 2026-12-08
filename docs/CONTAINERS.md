# Containerized usage

SphericalDiff ships two container recipes so that no dependency has to be
installed by hand. Both are built from the same pinned package set
(`docker/requirements.txt`), which every recipe below reads, so the images
cannot drift apart.

| Image | Purpose | Python | Key contents |
|---|---|---|---|
| `sphericaldiff` | training, sampling, metrics, QuickVina 2 docking | 3.11.17 | torch 2.3.1+cu121, PyG 2.7.0, e3nn, mace-torch, RDKit, OpenBabel, smina, qvina2.1 |
| `sphericaldiff-mgltools` | receptor PDB → PDBQT preparation | 2.7 | MGLTools 1.5.7 (`prepare_receptor4.py`) |

Three recipes are provided for the same environment:

* `docker/Dockerfile` / `docker/Dockerfile.mgltools` — Docker / Podman
* `docker/spherical_diff.def` — Apptainer / Singularity, built natively on HPC
* Pre-built images on GHCR — no build step at all (recommended)

---

## 1. Pull the pre-built image (recommended)

```bash
docker pull ghcr.io/khacminhlab/sphericaldiff:1.0.0
docker pull ghcr.io/khacminhlab/sphericaldiff-mgltools:1.0.0
```

On HPC, convert straight to a SIF — no root needed on the cluster:

```bash
apptainer build spherical_diff.sif \
    docker://ghcr.io/khacminhlab/sphericaldiff:1.0.0
apptainer build sphericaldiff_mgltools.sif \
    docker://ghcr.io/khacminhlab/sphericaldiff-mgltools:1.0.0
```

For a fully reproducible run, pin the digest rather than the tag:

```bash
docker pull ghcr.io/khacminhlab/sphericaldiff@sha256:<digest>
```

---

## 2. Build locally

```bash
# both images, tagged :dev
./docker/build.sh

# tagged and pushed to a registry
REGISTRY=ghcr.io/khacminhlab PUSH=1 ./docker/build.sh 1.0.0
```

Or directly:

```bash
docker build -f docker/Dockerfile          -t sphericaldiff:dev .
docker build -f docker/Dockerfile.mgltools -t sphericaldiff-mgltools:dev .
```

Always build from the repository root: the build context is the repo (the
trailing `.`), not the `docker/` directory.

Notes:

* The build needs network access to `conda-forge`, `download.pytorch.org`,
  `data.pyg.org` and `github.com`.
* Expect ~20–40 min and ~15 GB of free disk for the main image.
* For a byte-pinned build, pass an explicit Miniforge release:
  `--build-arg MINIFORGE_URL=https://github.com/conda-forge/miniforge/releases/download/<version>/Miniforge3-Linux-x86_64.sh`

Apptainer, built from the `.def` instead:

```bash
# from the repository root; needs --fakeroot (or root) on the build machine
apptainer build --fakeroot spherical_diff.sif docker/spherical_diff.def
```

Many clusters disable `--fakeroot`. There, do not build from the recipe —
convert the published image as in section 1, which needs no privileges.

---

## 3. Running

### Docker

The GPU comes from the host driver, so `--gpus all` is required for anything
that touches CUDA. `--user` keeps output files owned by you rather than root.

```bash
docker run --rm --gpus all \
    --user "$(id -u):$(id -g)" \
    -v "$PWD:/workspace" -w /workspace \
    ghcr.io/khacminhlab/sphericaldiff:1.0.0 \
    python -u generate_ligands.py \
        --checkpoint checkpoints/sphericaldiff.ckpt \
        --pdbfile examples/demo/protein.pdb \
        --ref_ligand examples/demo/ligand.sdf \
        --outfile results/generated.sdf \
        --sanitize --relax
```

Training:

```bash
docker run --rm --gpus all \
    -v "$PWD:/workspace" -w /workspace \
    ghcr.io/khacminhlab/sphericaldiff:1.0.0 \
    python -u train.py --config configs/ca_config_sphericaldiff.yml
```

> The project code is baked into the Docker image at `/opt/sphericaldiff` and
> is on `PYTHONPATH`, so that image works standalone. Mounting your working
> copy over `/workspace` (as above) is the normal development pattern.
> `docker/spherical_diff.def` copies the same code to the same place, so a
> `.sif` built from the recipe and one converted from the published image
> hold the same thing.

### Apptainer / Singularity on HPC

```bash
apptainer exec --nv --containall \
    --bind "${PROJECT_DIR}:/workspace" --pwd /workspace \
    spherical_diff.sif \
    python -u train.py --config configs/fullatom_config_sphericaldiff.yml
```

`--nv` injects the host NVIDIA driver; `--containall` isolates the container
from the host `$HOME` so a stray local `~/.local` install cannot shadow the
pinned packages. Prefer an immutable `.sif` over a writable sandbox directory.

### Docking (two containers, two steps)

Step 1 — receptor preparation, in the MGLTools image:

```bash
docker run --rm -v "$PWD:/workspace" -w /workspace \
    ghcr.io/khacminhlab/sphericaldiff-mgltools:1.0.0 \
    python2 analysis/docking_py27.py \
        data/processed_noH/test/ results/pdbqt/ bindingmoad
```

Step 2 — QuickVina 2 scoring, in the main image (`qvina2.1` is already on
`PATH`, no manual download needed):

```bash
docker run --rm -v "$PWD:/workspace" -w /workspace \
    ghcr.io/khacminhlab/sphericaldiff:1.0.0 \
    python analysis/docking.py \
        --pdbqt_dir results/pdbqt/ \
        --sdf_dir results/samples/ \
        --out_dir results/qvina/ \
        --write_csv --write_dict --dataset moad
```

### The whole pipeline, for Docker users

Snakemake drives the workflow's containers through Apptainer:
`--software-deployment-method` accepts `apptainer`, `conda` or `env-modules`,
and never `docker`. The `docker://` prefix in
[`config.yaml`](../config.yaml) is a URI scheme meaning "an OCI image in a
Docker registry", not a choice of runtime — Apptainer pulls that image and
converts it to a `.sif`.

That is Snakemake's constraint, not this project's. With Docker there are
three ways to get the same result.

**Install Apptainer alongside Docker.** The two coexist; Apptainer needs no
root and reuses the same published images. This is the only route that keeps
the one-command pipeline:

```bash
conda install -c conda-forge apptainer
snakemake --profile workflow/profiles/local \
    --config checkpoint=checkpoints/sphericaldiff.ckpt
```

**Run the stages by hand.** Same two images, same results, no automation. The
sequence below reproduces the bundled demo target; the paths are not
arbitrary, because `eval_ligands.py` scans a directory and `analysis/docking.py`
derives the receptor name from the part of the SDF stem before the first `_`.

```bash
IMG=ghcr.io/khacminhlab/sphericaldiff:1.0.0
MGL=ghcr.io/khacminhlab/sphericaldiff-mgltools:1.0.0
RUN="docker run --rm --user $(id -u):$(id -g) -v $PWD:/workspace -w /workspace"

# 1. generation (the only stage that needs a GPU)
mkdir -p results/demo/sdf
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
    -v "$PWD:/workspace" -w /workspace $IMG \
    python -u generate_ligands.py \
        --checkpoint checkpoints/sphericaldiff.ckpt \
        --pdbfile examples/demo/protein.pdb \
        --ref_ligand examples/demo/ligand.sdf \
        --outfile results/demo/sdf/demo_gen.sdf \
        --n_samples 10 --sanitize --relax

# 2. molecular metrics
$RUN $IMG python -u eval_ligands.py \
    results/demo/sdf results/demo --outfile metrics.csv

# 3. receptor preparation, in the Python 2.7 image
mkdir -p results/demo/receptor results/demo/pdbqt
cp examples/demo/protein.pdb results/demo/receptor/demo.pdb
$RUN $MGL python2 analysis/docking_py27.py \
    results/demo/receptor results/demo/pdbqt bindingmoad

# 4. QuickVina 2 scoring
mkdir -p results/demo/qvina
$RUN $IMG python -u analysis/docking.py \
    --pdbqt_dir results/demo/pdbqt \
    --sdf_dir   results/demo/sdf \
    --out_dir   results/demo/qvina \
    --dataset crossdocked --write_csv

# 5. report
$RUN $IMG python -u workflow/scripts/build_report.py \
    --target demo \
    --metrics results/demo/metrics.csv \
    --docking results/demo/qvina/qvina2_scores.csv \
    --out-html results/demo/report.html \
    --out-csv  results/demo/report.csv
```

**Use the `local-env` profile.** Keeps the one-command form but runs in the
active conda environment instead of containers, so every `container:`
directive is ignored:

```bash
conda activate SphericalDiff
snakemake --profile workflow/profiles/local-env \
    --config checkpoint=checkpoints/sphericaldiff.ckpt
```

Two things that mode does not provide: `qvina2.1` on `$PATH`, and Python 2.7 /
MGLTools for `prep_receptor`. Install both as the README describes, or run
with docking switched off:

```bash
snakemake --profile workflow/profiles/local-env \
    --config checkpoint=checkpoints/sphericaldiff.ckpt \
             docking='{"enabled": false}'
```

### Weights & Biases

Logging defaults to `WANDB_MODE=offline` inside the image. To log online:

```bash
docker run --rm --gpus all -e WANDB_MODE=online -e WANDB_API_KEY="$WANDB_API_KEY" ...
```

---

## 4. Verifying an image

```bash
docker run --rm --gpus all ghcr.io/khacminhlab/sphericaldiff:1.0.0 \
    python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Expected: `2.3.1+cu121 True`. If `False`, the host driver was not injected
(missing `--gpus all` / `--nv`, or the NVIDIA container toolkit is not
installed on the host).

`nvcc` is not in the image: the pinned torch build and the prebuilt PyG wheels
need only the CUDA runtime, which the `nvidia-*-cu12` wheels provide, plus the
host driver. If you want to compile a CUDA extension from source inside the
container, install `cuda-toolkit-12-1` on top of it.
