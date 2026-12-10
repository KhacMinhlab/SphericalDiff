# Automated workflow (Snakemake)

The whole inference pipeline — pocket-conditioned generation, molecular
metrics, QuickVina 2 docking, report — runs as a single command, in containers,
on one machine or on a cluster.

```bash
snakemake --profile workflow/profiles/local \
    --config pdb=examples/demo/protein.pdb \
             ref_ligand=examples/demo/ligand.sdf \
             target=demo \
             checkpoint=checkpoints/sphericaldiff.ckpt
```

A prepared demo target ships with the repository in
[`examples/demo/`](../examples/demo/README.md) (receptor + reference
ligand), so the command above runs as written once you have a
checkpoint.

Training is deliberately **not** part of the workflow: it is a multi-day job
with its own checkpointing and logging, and wrapping it adds risk without
adding convenience. Use `train.py` directly.

---

## 1. What it runs

```mermaid
flowchart TB
    PDB[/"protein.pdb"/]
    POCKET[/"ref_ligand.sdf<br/>or pocket_ids"/]
    CKPT[/"checkpoint"/]

    GEN["generate<br/>generate_ligands.py<br/>GPU"]
    MET["metrics<br/>eval_ligands.py"]
    STAGE["stage_receptor"]
    PREP["prep_receptor<br/>MGLTools, Python 2.7"]
    DOCK["dock<br/>analysis/docking.py"]
    REP["report<br/>build_report.py"]
    SUM["summary<br/>merge_summary.py"]

    SDF(["sdf/TARGET_gen.sdf"])
    CSV(["metrics.csv"])
    QV(["qvina2_scores.csv"])
    OUT(["report.html + report.csv"])
    ALL(["summary.csv"])

    PDB --> GEN
    POCKET --> GEN
    CKPT --> GEN
    PDB --> STAGE

    GEN --> SDF
    SDF --> MET --> CSV
    SDF --> DOCK
    STAGE --> PREP --> DOCK --> QV
    CSV --> REP
    QV --> REP
    REP --> OUT --> SUM --> ALL

    classDef gpu fill:#fde7c8,stroke:#d08a2e,color:#222
    classDef py2 fill:#e3e0f5,stroke:#6b5fb0,color:#222
    classDef file fill:#f5f5f5,stroke:#aaa,color:#444
    class GEN gpu
    class PREP py2
    class SDF,CSV,QV,OUT,ALL,PDB,POCKET,CKPT file
```

`generate` and `stage_receptor` have no dependency on each other, so Snakemake
starts both immediately; by the time the GPU rule finishes, the receptor is
already a PDBQT waiting for it. `metrics` and `dock` are likewise independent
and run in parallel.

`prep_receptor` (violet) runs in the Python 2.7 / MGLTools container, every
other rule in the main container. The workflow switches images for you, which
is what removes the `conda activate mgltools` dance from the manual procedure.

Output tree per target:

```
results/
├── demo/
│   ├── sdf/demo_gen.sdf          generated molecules
│   ├── metrics.csv               QED, SA, LogP, Lipinski, diversity
│   ├── receptor/demo.pdb         staged receptor
│   ├── pdbqt/demo.pdbqt          prepared receptor
│   ├── qvina/qvina2_scores.csv   docking scores (+ per-pose SDFs)
│   ├── report.html               summary table + top 10 by Vina
│   ├── report.csv                flat per-molecule table
│   └── logs/                     one log and benchmark per rule
└── summary.csv                   every target, one table
```

---

## 2. Install

The project environment is Python 3.11, which is also what Snakemake 8+
requires, so a single environment serves both:

```bash
conda env create -f environment.yml
conda activate SphericalDiff

# Confirm the environment is really the one in use before installing into it.
python -c "import sys; print(sys.executable, sys.version)"

python -m pip install "snakemake>=9"
python -m snakemake --version     # expect 9.x

# only for the SLURM profile
python -m pip install snakemake-executor-plugin-slurm
```

> **Why `python -m pip` and a version bound.** Plain `pip install snakemake`
> fails in two ways that are hard to read.
>
> `pip` is resolved through `$PATH`, so if `~/.local/bin` precedes the
> environment's `bin` it installs into the system Python rather than the
> environment — `Defaulting to user installation because normal site-packages
> is not writeable` in pip's output means exactly this has happened. Running
> `python -m pip` targets the interpreter that is running, whatever `$PATH`
> says. The same holds for `python -m snakemake` when `snakemake` on `$PATH`
> turns out to be an older installation.
>
> Without the bound, pip does not fail on Python 3.10: it quietly falls back
> to Snakemake **7.32.4**, the last release supporting 3.10. This workflow
> declares `min_version("8.0")` and the profiles use Snakemake 8+ keys
> (`executor`, `software-deployment-method`), so v7 fails later and obscurely
> — often inside `pulp`, which no longer provides the API v7 calls. With
> `"snakemake>=9"` pip reports no matching distribution instead, naming the
> real problem.

### Two ways to run, both supported

**A — in containers** (nothing to install besides Snakemake and Apptainer).
Each rule runs inside its declared image, so the Python 2.7 receptor-prep step
needs no separate environment:

```bash
snakemake --profile workflow/profiles/local --config checkpoint=...
```

Images are pulled on first use and cached in `.containers/`. This is the path
for Docker/Apptainer users and the one to document for new users.

**B — in the conda environment** (no Apptainer needed). Use the
`local-env` profile, which is the `local` profile without the container
setting:

```bash
conda activate SphericalDiff
snakemake --profile workflow/profiles/local-env --config checkpoint=...
```

Rules then call whatever `python` is first on `$PATH`, i.e. the activated
environment. Two caveats in this mode:

* `qvina2.1` must be on `$PATH` (the container has it; a bare conda env does
  not — see the QuickVina 2 step in the main README).
* the `prep_receptor` rule still needs Python 2.7 / MGLTools. Either create the
  `mgltools` conda environment as the README describes, or keep that one rule
  in its container, or run with `docking: {enabled: false}`.

If you prefer to keep Snakemake out of the model environment entirely — for
instance to upgrade it independently — install it with pipx; it then sits on
`$PATH` regardless of which environment is active:

```bash
pipx install snakemake
conda activate SphericalDiff
snakemake --profile workflow/profiles/local ...
```

---

## 3. Running

### One target, from the command line

```bash
snakemake --profile workflow/profiles/local \
    --config pdb=examples/demo/protein.pdb \
             ref_ligand=examples/demo/ligand.sdf \
             target=demo \
             checkpoint=checkpoints/sphericaldiff.ckpt
```

By reference ligand, or by explicit residues — exactly one of:

```bash
--config pdb=examples/demo/protein.pdb ref_ligand=examples/demo/ligand.sdf
--config pdb=examples/demo/protein.pdb 'pocket_ids=A:280 A:281 A:313'
```

The target name defaults to the PDB file stem; override with `target=NAME`.

### Several targets, from `targets.tsv`

```tsv
target	pdb	ref_ligand	pocket_ids	n_samples	resamplings
demo	examples/demo/protein.pdb	examples/demo/ligand.sdf		10	10
KRAS	targets/KRAS.pdb	targets/MRTX849.sdf		200	20
CDK2	targets/CDK2.pdb		A:10 A:31 A:33	100	20
```

```bash
snakemake --profile workflow/profiles/local      # runs every row
snakemake --profile workflow/profiles/local results/demo/report.html   # one row
```

Required columns: `target`, `pdb`, and exactly one of `ref_ligand` /
`pocket_ids`. Any other column named after a sampling, inpainting or Karras
option overrides `config.yaml` for that target only; an empty cell means
"use the default". `fix_atoms` is supported as a column too.

> **Target names must not contain `_`.** `analysis/docking.py` derives the
> receptor file name from the part of the SDF stem before the first
> underscore, so `my_target` would look for the wrong receptor. The workflow
> rejects such names up front rather than producing wrong scores. Use `-`.

### Before committing to a long run

```bash
snakemake -n          # dry run: the plan, and why each job would run
snakemake -n -p       # also print the exact shell commands
```

### Visualising the workflow

Four different pictures, none of which executes anything:

| Command | Shows |
| --- | --- |
| `snakemake --rulegraph` | the rules and how they depend on each other — one node per rule, the diagram in section 1 |
| `snakemake --dag` | one node per **job**: with five targets in `targets.tsv` you get five copies of each rule |
| `snakemake --filegraph` | the rules annotated with their input and output file patterns |
| `snakemake --report report.html` | an interactive HTML report of a run that has **already finished**: runtime per job, the exact shell command, the config used, and the software versions |

The first three print Graphviz DOT on stdout, so pipe them through `dot`:

```bash
snakemake --rulegraph | dot -Tpng > rulegraph.png
snakemake --dag       | dot -Tsvg > dag.svg
```

If Graphviz is not installed, ask for Mermaid instead and paste the result into
any Markdown file — GitHub renders it natively, no image file needed:

```bash
snakemake --rulegraph mermaid-js
snakemake --dag mermaid-js
```

`--report` is the only one that needs a completed run, because it reads the
timings and provenance Snakemake recorded in `.snakemake/`:

```bash
snakemake --report results/report.html
```

That report is a different thing from `results/<target>/report.html`, which the
`report` rule writes: the first is about **the run**, the second about **the
molecules**.

---

## 4. Parameters

Four levels, each overriding the previous one.

**1. `config.yaml`** — defaults for every run. Every key maps 1:1 onto a flag
of `generate_ligands.py`; the workflow never renames or invents one.

```yaml
sampling:
  n_samples:          100
  num_sampling_steps: 40
  resamplings:        10      # repaint r
  seed:               42
  sanitize:           true
  relax:              true
```

**2. Command line** — no file edited:

```bash
snakemake --config sampling.resamplings=20 sampling.num_sampling_steps=80
```

**3. Per target** — a column in `targets.tsv` (see above).

**4. Stage switches** — turn parts off:

```yaml
metrics: {enabled: true}
docking: {enabled: false}     # skip QuickVina entirely
```

`null` in the `karras:` section means "keep the value stored in the
checkpoint"; those flags are then not passed at all. Phase-2 options
(`min_heavy_atoms`, `inpaint_resamplings`, `p2_max_rounds`) are only passed
when `refine_fragments: true`, so a plain run's command line stays clean.

### Changing one parameter does not re-run everything

Snakemake reruns only what depends on what changed. Change `resamplings` and
`generate` reruns, taking `metrics`, `dock` and `report` with it;
`prep_receptor` depends only on the PDB and is kept. Check with `snakemake -n`
before running.

---

## 5. Cluster execution

### Local profile (`workflow/profiles/local`)

```yaml
cores: 8
resources: [gpu=1]            # serialises the GPU rules
software-deployment-method: apptainer
apptainer-args: "--nv --bind $PWD"
```

`gpu=1` means "this machine has one GPU", so Snakemake will not start two
generation jobs at once. Set it to the number of GPUs you have.

### Non-container profile (`workflow/profiles/local-env`)

The `local` profile without `software-deployment-method`, so rules run in the
active conda environment. See the caveats in section 2, mode B.

### SLURM profile (`workflow/profiles/slurm`)

SLURM sites differ, so this profile ships with placeholders rather than working
values. Everything site-specific sits in one block:

```yaml
default-resources:
  slurm_partition: "cpu"      # <- your CPU partition (sinfo)
  slurm_account: null         # <- your account (sacctmgr show account where user=$USER)
set-resources:
  generate:
    slurm_partition: "gpu"          # <- your GPU partition
    slurm_extra: "'--gres=gpu:1'"   # <- some sites use --gpus-per-node instead
```

Expect to edit those two or three lines. A wrong value fails instantly at
submission (`sbatch: error: invalid partition`) rather than hours into a job.
The rule definitions are shared with the local profile, so if a local run works,
only these site settings remain.

Only `generate` asks for the GPU partition. `dock`, `metrics` and
`prep_receptor` are CPU-only and stay on the default partition, so they do not
occupy a GPU node; some sites reject CPU-only jobs submitted to a GPU
partition outright.

`stage_receptor`, `report` and `summary` are declared `localrules` in the
`Snakefile` and run on the submitting host rather than as cluster jobs. They
declare no container, and a compute node usually has no bare `python` until a
module is loaded, so as jobs they would fail at the end of an otherwise
successful run.

> **Not exercised on a cluster.** We had no access to a SLURM system, so this
> profile has been validated by `--dry-run` and by checking the rule names
> against `snakemake --list`, not by submitting real jobs. Treat it as a
> configuration template: the mechanism is standard (Snakemake's `slurm`
> executor plugin), but expect to adjust it for your site. Reports of what
> needed changing are welcome.

Per-rule requests already declared in the rules:

| Rule | threads | mem | runtime | GPU |
|---|---|---|---|---|
| generate | 4 | 32 GB | 720 min | 1 |
| dock | 8 | 16 GB | 480 min | – |
| metrics | 2 | 8 GB | 60 min | – |
| prep_receptor | 1 | 4 GB | 30 min | – |
| stage_receptor | 1 | 1 GB | 10 min | – |
| report / summary | 1 | 2 GB | 15 min | – |

These are deliberately generous ceilings, not measured requirements: a job
that overruns its SLURM limit is killed, while one that asks for too much only
waits longer in the queue. To size them from your own runs, each of `generate`
and `dock` writes a `benchmark` file under `results/<target>/logs/`.

Override without editing the rules:

```bash
snakemake --set-resources generate:mem_mb=64000 generate:runtime=1440
```

---

## 6. Reproducibility

* `config.yaml` plus `targets.tsv` fully describe a run — archive them with the
  results.
* `--config` overrides are recorded in Snakemake's log under `.snakemake/log/`.
* `seed` is passed through to `generate_ligands.py`.
* Container images are pinned by tag (use a `@sha256:` digest for a paper).
* `snakemake --report report.zip` bundles runtimes, the DAG and provenance.

---

## 7. Troubleshooting

| Symptom | Cause |
|---|---|
`module 'pulp' has no attribute 'list_solvers'` | Snakemake 7 is running, not 8+; see the install note in section 2 and check `python -m snakemake --version` |
`No matching distribution found for snakemake>=9` | pip is running under Python 3.10, so it cannot see Snakemake 8+; `python -c "import sys; print(sys.executable)"` will not be the environment's interpreter |
`Defaulting to user installation because normal site-packages is not writeable` | `pip` resolved outside the environment; install with `$CONDA_PREFIX/bin/python -m pip` instead |
`apptainer ... has to be available` | Apptainer not installed; use `--profile workflow/profiles/local-env` to run in the active conda environment instead |
`MissingInputException` on the checkpoint | `checkpoint:` in `config.yaml` points nowhere |
`target name ... contains '_'` | rename the target, using `-` |
docking produces no scores | check `results/<t>/logs/dock.log`; `qvina2.1` and `obabel` must be on PATH (both are in the main image) |
`prep_receptor` fails | check the log; a PDB with unusual residues may need `receptor_prep: crossdocked` (no `-e`) |
report says "Not joined" | `eval_ligands.py` and `docking.py` saw different molecule counts (RDKit dropped some); the summary still reports both sources |
everything reruns unexpectedly | run `snakemake -n` to see which input Snakemake thinks changed |

---

## 8. Layout and tests

```
Snakefile                          entry point
config.yaml                        defaults
targets.tsv                        multi-target table
workflow/
├── rules/{common,generate,metrics,docking,report}.smk
├── scripts/
│   ├── params.py                  config -> CLI flags
│   ├── build_report.py            metrics + docking -> HTML/CSV
│   ├── merge_summary.py           per-target CSVs -> summary.csv
│   └── test_params.py             unit tests for the two above
└── profiles/{local,local-env,slurm}/config.yaml
```

The logic that is easy to get wrong — flag rendering, per-target overrides,
joining metrics with docking scores — lives in plain Python modules with no
Snakemake import, and is unit-tested:

```bash
python -m pytest workflow/scripts/test_params.py -q     # 26 tests
```
