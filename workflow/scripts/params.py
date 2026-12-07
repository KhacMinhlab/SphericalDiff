"""Build SphericalDiff command-line arguments from the workflow config.

Deliberately dependency-free pure Python (no Snakemake import, no pandas), so
that it can be unit-tested on its own:

    python -m pytest workflow/scripts/test_params.py

Every option here maps 1:1 onto an argparse flag of generate_ligands.py; the
workflow never invents or renames a flag.
"""

from __future__ import annotations

import os
import shlex

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

# --- flags of generate_ligands.py, grouped by how they are rendered ---------

# "--flag value", skipped when the config value is None
SAMPLING_VALUE_FLAGS: Sequence[str] = (
    "n_samples",
    "batch_size",
    "num_sampling_steps",
    "resamplings",
    "jump_length",
    "n_nodes_min",
    "n_nodes_bias",
    "repulsion_scale",
    "repulsion_cutoff",
    "seed",
)

# "--flag", emitted only when the config value is truthy
SAMPLING_BOOL_FLAGS: Sequence[str] = (
    "sanitize",
    "relax",
    "largest_frag",
)

# Phase-1 inpainting: meaningful on its own (with fix_atoms)
INPAINTING_VALUE_FLAGS: Sequence[str] = (
    "add_n_nodes",
)

INPAINTING_BOOL_FLAGS: Sequence[str] = ("refine_fragments",)

# Phase-2 fragment growing: only passed when refine_fragments is on, so that a
# plain run's command line stays free of options that would have no effect.
PHASE2_VALUE_FLAGS: Sequence[str] = (
    "min_heavy_atoms",
    "inpaint_resamplings",
    "p2_max_rounds",
)

# Karras noise-schedule overrides; None means "keep the checkpoint's value"
KARRAS_VALUE_FLAGS: Sequence[str] = (
    "sigma_min_pos",
    "sigma_max_pos",
    "sigma_min_feat",
    "sigma_max_feat",
    "rho",
    "tau_start",
    "tau_end",
)

#: every key a targets.tsv column may override, per target
OVERRIDABLE_KEYS = frozenset(
    SAMPLING_VALUE_FLAGS
    + SAMPLING_BOOL_FLAGS
    + INPAINTING_VALUE_FLAGS
    + INPAINTING_BOOL_FLAGS
    + PHASE2_VALUE_FLAGS
    + KARRAS_VALUE_FLAGS
)

TRUE_WORDS = {"1", "true", "yes", "y", "on"}
FALSE_WORDS = {"0", "false", "no", "n", "off", ""}


class ConfigError(ValueError):
    """Raised for a configuration problem the user has to fix."""


def shquote(value: Any) -> str:
    """Quote a value for the shell, so a path containing spaces survives.

    Snakemake's own `{x:q}` cannot be used here: these strings are assembled
    into one `params` value, and `:q` would quote the whole group as a single
    argument.
    """
    return shlex.quote(str(value))


def as_bool(value: Any) -> bool:
    """Interpret a YAML/TSV value as a boolean."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in TRUE_WORDS:
        return True
    if text in FALSE_WORDS:
        return False
    raise ConfigError("cannot read %r as a boolean" % (value,))


def value_flags(cfg: Mapping[str, Any], keys: Iterable[str]) -> List[str]:
    """Render "--key value" for every key present and not None."""
    out: List[str] = []
    for key in keys:
        if key not in cfg:
            continue
        value = cfg[key]
        if value is None or value == "":
            continue
        out.append("--%s %s" % (key, value))
    return out


def bool_flags(cfg: Mapping[str, Any], keys: Iterable[str]) -> List[str]:
    """Render "--key" for every key whose value is truthy."""
    return ["--%s" % key for key in keys if key in cfg and as_bool(cfg[key])]


def merge_overrides(section: Mapping[str, Any],
                    overrides: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Per-target values (a targets.tsv row) win over the config defaults."""
    merged = dict(section or {})
    if overrides:
        for key, value in overrides.items():
            if key in merged or key in OVERRIDABLE_KEYS:
                if value is None or value == "":
                    continue          # empty cell = keep the config default
                merged[key] = value
    return merged


def generate_args(config: Mapping[str, Any],
                  overrides: Optional[Mapping[str, Any]] = None) -> str:
    """The sampling/inpainting/Karras part of a generate_ligands.py call."""
    sampling = merge_overrides(config.get("sampling", {}), overrides)
    inpainting = merge_overrides(config.get("inpainting", {}), overrides)
    karras = merge_overrides(config.get("karras", {}), overrides)

    parts: List[str] = []
    parts += value_flags(sampling, SAMPLING_VALUE_FLAGS)
    parts += bool_flags(sampling, SAMPLING_BOOL_FLAGS)
    parts += value_flags(inpainting, INPAINTING_VALUE_FLAGS)
    parts += bool_flags(inpainting, INPAINTING_BOOL_FLAGS)
    if as_bool(inpainting.get("refine_fragments", False)):
        parts += value_flags(inpainting, PHASE2_VALUE_FLAGS)
    parts += value_flags(karras, KARRAS_VALUE_FLAGS)
    return " ".join(parts)


def pocket_args(target: Mapping[str, Any]) -> str:
    """--ref_ligand or --pocket_ids, exactly one of which must be given."""
    ref = str(target.get("ref_ligand") or "").strip()
    ids = target.get("pocket_ids") or ""
    if isinstance(ids, str):
        ids = ids.split()
    ids = [str(i).strip() for i in ids if str(i).strip()]

    name = target.get("target", "<unnamed>")
    if ref and ids:
        raise ConfigError(
            "target %r sets both ref_ligand and pocket_ids; pick one "
            "(generate_ligands.py accepts only one pocket definition)" % name)
    if not ref and not ids:
        raise ConfigError(
            "target %r sets neither ref_ligand nor pocket_ids" % name)
    if ref:
        return "--ref_ligand %s" % shquote(ref)
    return "--pocket_ids %s" % " ".join(shquote(i) for i in ids)


def fix_atoms_args(target: Mapping[str, Any]) -> str:
    """Optional Phase-1 inpainting anchor.

    generate_ligands.py accepts either a single SDF path (all of its atoms are
    fixed) or a list of atom names taken from the --ref_ligand residue. A path
    may contain spaces, so an existing file is passed through whole instead of
    being split on whitespace.
    """
    raw = target.get("fix_atoms") or ""
    if isinstance(raw, (list, tuple)):
        tokens = [str(f).strip() for f in raw if str(f).strip()]
        return "--fix_atoms %s" % " ".join(shquote(t) for t in tokens)             if tokens else ""

    raw = str(raw).strip()
    if not raw:
        return ""
    if os.path.exists(raw):
        return "--fix_atoms %s" % shquote(raw)
    tokens = [t for t in raw.split() if t]
    if not tokens:
        return ""
    return "--fix_atoms %s" % " ".join(shquote(t) for t in tokens)


def validate_target_name(name: str) -> str:
    """Target names feed analysis/docking.py's file-name convention.

    With --dataset crossdocked it derives the receptor from
    ``sdf_stem.split('_')[0]``, so an underscore in the target name silently
    points the docking step at the wrong receptor file.
    """
    name = str(name).strip()
    if not name:
        raise ConfigError("empty target name")
    if "_" in name:
        raise ConfigError(
            "target name %r contains '_', which breaks the receptor/ligand "
            "name matching in analysis/docking.py; use '-' instead" % name)
    bad = set(name) & set(chr(92) + chr(34) + "/ " + chr(9) + ":*?<>|")
    if bad:
        raise ConfigError(
            "target name %r contains characters unusable in a path: %s"
            % (name, "".join(sorted(bad))))
    return name
