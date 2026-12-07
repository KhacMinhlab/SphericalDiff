# Shared setup: locate the project, read the targets, expose helpers.

import csv
import os
import sys
from pathlib import Path

# params.py lives next to this file's parent; make it importable
sys.path.insert(0, str(Path(workflow.basedir) / "workflow" / "scripts"))
from params import (                                      # noqa: E402
    ConfigError,
    OVERRIDABLE_KEYS,
    as_bool,
    fix_atoms_args,
    generate_args,
    pocket_args,
    validate_target_name,
)

#: repository root - the scripts are called by absolute path so that the
#: workflow also works when Snakemake is invoked from somewhere else
SRC = str(Path(workflow.basedir))

OUTDIR = config.get("outdir", "results")
CHECKPOINT = config["checkpoint"]

REQUIRED_COLUMNS = ("target", "pdb")


def _row_from_cli():
    """A single target given with --config pdb=... ref_ligand=..."""
    pdb = config.get("pdb")
    if not pdb:
        return None
    name = config.get("target") or Path(str(pdb)).stem
    return {
        "target": str(name),
        "pdb": str(pdb),
        "ref_ligand": str(config.get("ref_ligand", "") or ""),
        "pocket_ids": config.get("pocket_ids", "") or "",
        "fix_atoms": config.get("fix_atoms", "") or "",
    }


def _rows_from_tsv(path):
    if not os.path.exists(path):
        raise ConfigError(
            "targets table %r not found. Either create it, point "
            "`targets_tsv` elsewhere, or run a single target with "
            "--config pdb=<file.pdb> ref_ligand=<file.sdf>" % path)
    with open(path, encoding="utf-8") as handle:
        lines = [ln for ln in handle if not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines, delimiter="\t")
    missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise ConfigError("%s is missing required column(s): %s"
                          % (path, ", ".join(missing)))
    rows = [{k: (v or "").strip() for k, v in row.items() if k} for row in reader]
    if not rows:
        raise ConfigError("%s contains no target rows" % path)
    return rows


def _load_targets():
    single = _row_from_cli()
    rows = [single] if single else _rows_from_tsv(config.get("targets_tsv",
                                                             "targets.tsv"))
    targets = {}
    for row in rows:
        name = validate_target_name(row["target"])
        if name in targets:
            raise ConfigError("duplicate target name %r" % name)
        if not row.get("pdb"):
            raise ConfigError("target %r has no pdb file" % name)
        row["target"] = name
        pocket_args(row)          # fail fast on a bad pocket definition
        targets[name] = row
    return targets


TARGETS = _load_targets()


def target_row(wildcards):
    return TARGETS[wildcards.target]


def optional_input(key):
    """An input file that may be absent (e.g. ref_ligand when pocket_ids is
    used). Returning [] keeps it out of the DAG instead of failing."""
    def _inner(wildcards):
        value = str(TARGETS[wildcards.target].get(key) or "").strip()
        # a "<chain>:<resi>" reference ligand is not a path
        if not value or ":" in value or not os.path.exists(value):
            return []
        return [value]
    return _inner


def overrides(wildcards):
    row = TARGETS[wildcards.target]
    return {k: v for k, v in row.items() if k in OVERRIDABLE_KEYS and v != ""}


def final_outputs():
    """What `rule all` asks for, given which stages are enabled."""
    wanted = []
    for name in TARGETS:
        wanted.append(f"{OUTDIR}/{name}/report.html")
    wanted.append(f"{OUTDIR}/summary.csv")
    return wanted


onstart:
    print("SphericalDiff workflow")
    print("  project    : %s" % SRC)
    print("  checkpoint : %s" % CHECKPOINT)
    print("  outdir     : %s" % OUTDIR)
    print("  targets    : %s" % ", ".join(TARGETS))
    print("  metrics    : %s | docking: %s"
          % (as_bool(config.get("metrics", {}).get("enabled", True)),
             as_bool(config.get("docking", {}).get("enabled", True))))
