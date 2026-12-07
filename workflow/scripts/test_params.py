"""Unit tests for params.py and build_report.py.

    python -m pytest workflow/scripts/test_params.py -q

They need no rdkit, no torch and no Snakemake, so they run anywhere.
"""

import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_report                                        # noqa: E402
import params                                              # noqa: E402


# --------------------------------------------------------------------------
# params.py
# --------------------------------------------------------------------------

BASE_CONFIG = {
    "sampling": {"n_samples": 100, "resamplings": 10, "num_sampling_steps": 40,
                 "sanitize": True, "relax": True, "largest_frag": False},
    "inpainting": {"refine_fragments": False, "min_heavy_atoms": 15,
                   "inpaint_resamplings": 5, "p2_max_rounds": 3,
                   "add_n_nodes": None},
    "karras": {"rho": None, "tau_start": None},
}


def test_value_and_bool_flags():
    args = params.generate_args(BASE_CONFIG)
    assert "--n_samples 100" in args
    assert "--resamplings 10" in args
    assert "--sanitize" in args and "--relax" in args
    assert "--largest_frag" not in args          # false -> omitted
    assert "--add_n_nodes" not in args           # None -> omitted
    assert "--rho" not in args                   # None -> keep checkpoint value


def test_phase2_flags_only_when_refining():
    off = params.generate_args(BASE_CONFIG)
    assert "--min_heavy_atoms" not in off
    assert "--refine_fragments" not in off

    cfg = {**BASE_CONFIG,
           "inpainting": {**BASE_CONFIG["inpainting"], "refine_fragments": True}}
    on = params.generate_args(cfg)
    assert "--refine_fragments" in on
    assert "--min_heavy_atoms 15" in on
    assert "--p2_max_rounds 3" in on


def test_per_target_overrides_win():
    args = params.generate_args(BASE_CONFIG,
                                {"resamplings": "20", "n_samples": "250"})
    assert "--resamplings 20" in args
    assert "--n_samples 250" in args
    assert "--resamplings 10" not in args


def test_empty_override_cell_keeps_default():
    args = params.generate_args(BASE_CONFIG, {"resamplings": ""})
    assert "--resamplings 10" in args


def test_unknown_override_key_is_ignored():
    args = params.generate_args(BASE_CONFIG, {"not_a_flag": "7"})
    assert "not_a_flag" not in args


@pytest.mark.parametrize("value,expected", [
    (True, True), (False, False), ("true", True), ("False", False),
    ("yes", True), ("no", False), (1, True), (0, False), ("", False),
    (None, False),
])
def test_as_bool(value, expected):
    assert params.as_bool(value) is expected


def test_as_bool_rejects_nonsense():
    with pytest.raises(params.ConfigError):
        params.as_bool("maybe")


def test_pocket_args_ref_ligand():
    out = params.pocket_args({"target": "T", "ref_ligand": "ref.sdf"})
    assert out == "--ref_ligand ref.sdf"


def test_pocket_args_pocket_ids():
    out = params.pocket_args({"target": "T", "pocket_ids": "A:1 A:2"})
    assert out == "--pocket_ids A:1 A:2"


def test_pocket_args_rejects_both_and_neither():
    with pytest.raises(params.ConfigError):
        params.pocket_args({"target": "T", "ref_ligand": "r.sdf",
                            "pocket_ids": "A:1"})
    with pytest.raises(params.ConfigError):
        params.pocket_args({"target": "T"})


def test_paths_with_spaces_are_quoted():
    out = params.pocket_args({"target": "T", "ref_ligand": "/a b/ref.sdf"})
    assert out == "--ref_ligand '/a b/ref.sdf'"


def test_target_name_rejects_underscore():
    # analysis/docking.py splits the SDF stem on '_' to find the receptor
    with pytest.raises(params.ConfigError):
        params.validate_target_name("my_target")
    assert params.validate_target_name("my-target") == "my-target"


# --------------------------------------------------------------------------
# build_report.py
# --------------------------------------------------------------------------

def write_metrics(path, n, source="t_gen.sdf"):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Pocket Index", "QED", "SA", "LogP", "Lipinski",
                         "Diversity", "Source File"])
        for i in range(n):
            writer.writerow([0, 0.5 + i / 100, 2.0, 1.0, 4, 0.8, source])


def write_docking(path, scores):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "receptor", "ligand", "scores"])
        writer.writerow([0, "r.pdbqt", "t_gen.sdf", repr(list(scores))])


def test_report_joins_when_counts_match(tmp_path):
    m, d = tmp_path / "m.csv", tmp_path / "d.csv"
    write_metrics(m, 3)
    write_docking(d, [-7.5, -6.0, -8.1])

    data = build_report.build("TGT", build_report.read_metrics(str(m)),
                              build_report.read_docking(str(d)))
    assert data["aligned"] is True
    assert data["n_metrics"] == 3 and data["n_scores"] == 3
    assert data["top"][0]["Vina"] == -8.1          # best score first
    assert data["summary"]["Vina"]["n"] == 3


def test_report_flags_mismatch_instead_of_misaligning(tmp_path):
    m, d = tmp_path / "m.csv", tmp_path / "d.csv"
    write_metrics(m, 3)
    write_docking(d, [-7.5, -6.0])                 # one molecule unparsable

    data = build_report.build("TGT", build_report.read_metrics(str(m)),
                              build_report.read_docking(str(d)))
    assert data["aligned"] is False
    assert all(row["Vina"] is None for row in data["rows"])
    html = build_report.render_html(data)
    assert "Not joined" in html
    assert "Top" in html                           # falls back to QED ranking


def test_report_without_docking(tmp_path):
    m = tmp_path / "m.csv"
    write_metrics(m, 2)
    data = build_report.build("TGT", build_report.read_metrics(str(m)), [])
    assert data["n_scores"] == 0
    assert build_report.render_html(data).startswith("<!DOCTYPE html>")


def test_report_cli_writes_both_files(tmp_path):
    m, d = tmp_path / "m.csv", tmp_path / "d.csv"
    write_metrics(m, 2)
    write_docking(d, [-5.0, -9.0])
    out_html, out_csv = tmp_path / "r" / "report.html", tmp_path / "r.csv"

    rc = build_report.main(["--target", "TGT", "--metrics", str(m),
                            "--docking", str(d), "--out-html", str(out_html),
                            "--out-csv", str(out_csv)])
    assert rc == 0
    assert out_html.exists() and out_csv.exists()
    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert len(rows) == 2
    assert rows[0]["target"] == "TGT"
    assert float(rows[1]["Vina"]) == -9.0


def test_missing_files_are_tolerated(tmp_path):
    assert build_report.read_metrics(str(tmp_path / "nope.csv")) == []
    assert build_report.read_docking(str(tmp_path / "nope.csv")) == []
    assert build_report.read_metrics(None) == []
