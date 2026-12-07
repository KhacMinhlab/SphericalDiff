import os
import argparse
import csv
from analysis.metrics import MoleculeProperties
from typing import List, Optional, Sequence
from rdkit import Chem


DEFAULT_OUTNAME = "metrics.csv"
FIELDNAMES = ["Pocket Index", "QED", "SA", "LogP", "Lipinski", "Diversity",
              "Source File"]


def main(pocket_mols: List[List[Chem.Mol]], output_dir: str,
         outfile: Optional[str] = None,
         pocket_files: Optional[Sequence[str]] = None) -> str:
    """Compute per-molecule properties and write them to a CSV.

    The output path is deterministic so that workflow managers (Snakemake /
    Nextflow) can declare it as a rule output: <output_dir>/metrics.csv by
    default, or `outfile` if given (absolute, or relative to output_dir).
    """
    mol_metrics = MoleculeProperties()
    all_qed, all_sa, all_logp, all_lipinski, per_pocket_diversity = \
        mol_metrics.evaluate(pocket_mols)

    if outfile is None:
        log_filepath = os.path.join(output_dir, DEFAULT_OUTNAME)
    elif os.path.isabs(outfile):
        log_filepath = outfile
    else:
        log_filepath = os.path.join(output_dir, outfile)

    parent = os.path.dirname(log_filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(log_filepath, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(FIELDNAMES)
        for i, (qed_list, sa_list, logp_list, lipinski_list, diversity) in \
                enumerate(zip(all_qed, all_sa, all_logp, all_lipinski,
                              per_pocket_diversity)):
            source = pocket_files[i] if pocket_files is not None else ""
            # Write each molecule's metrics for the current pocket
            for j in range(len(qed_list)):
                writer.writerow([i, qed_list[j], sa_list[j], logp_list[j],
                                 lipinski_list[j], diversity, source])

    print(f"Metrics for {len(pocket_mols)} pocket(s) -> {log_filepath}")
    return log_filepath


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculate molecule properties for each pocket.")
    parser.add_argument("input_directory", type=str,
                        help="Path to the directory containing SDF files.")
    parser.add_argument("output_directory", type=str,
                        help="Path to the directory for saving log files.")
    parser.add_argument("--outfile", type=str, default=None,
                        help=f"Output CSV path (default: "
                             f"<output_directory>/{DEFAULT_OUTNAME}). Relative "
                             f"paths are resolved inside output_directory.")
    args = parser.parse_args()

    # Sorted walk: the Pocket Index column is then reproducible across runs
    # and across machines, instead of depending on filesystem order.
    sdf_paths = []
    for root, dirs, files in os.walk(args.input_directory):
        dirs.sort()
        for file in sorted(files):
            if file.endswith(".sdf"):
                sdf_paths.append(os.path.join(root, file))

    if not sdf_paths:
        raise SystemExit(f"No .sdf files found under {args.input_directory}")

    pocket_mols, pocket_files = [], []
    for pocket_path in sdf_paths:
        suppl = Chem.SDMolSupplier(pocket_path)
        mols = [mol for mol in suppl if mol is not None]
        pocket_mols.append(mols)
        pocket_files.append(os.path.relpath(pocket_path,
                                            args.input_directory))

    main(pocket_mols, args.output_directory,
         outfile=args.outfile, pocket_files=pocket_files)
