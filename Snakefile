# =============================================================================
# SphericalDiff - structure-based ligand generation workflow
# =============================================================================
# Inference only: pocket-conditioned generation -> molecular metrics ->
# QuickVina 2 docking -> report. Training is intentionally out of scope.
#
# Single target:
#   snakemake --use-apptainer --cores 8 \
#       --config pdb=examples/demo/protein.pdb \
#                ref_ligand=examples/demo/ligand.sdf target=demo \
#                checkpoint=checkpoints/model.ckpt
#
# Several targets (targets.tsv):
#   snakemake --use-apptainer --cores 8
#
# Dry run (prints the plan, runs nothing):
#   snakemake -n -r
#
# See docs/WORKFLOW.md for the full description.
# =============================================================================

from snakemake.utils import min_version

min_version("8.0")


configfile: "config.yaml"


include: "workflow/rules/common.smk"
include: "workflow/rules/generate.smk"
include: "workflow/rules/metrics.smk"
include: "workflow/rules/docking.smk"
include: "workflow/rules/report.smk"


# Run on the submitting host rather than as cluster jobs. stage_receptor is a
# single `cp`; report and summary are pure-stdlib scripts. None of the three
# declares a container, so as cluster jobs they would call whatever `python`
# a compute node happens to expose -- usually none, since a bare `python` is
# absent until a module is loaded. Keeping them local also stops them from
# occupying a GPU partition node for a few seconds of bookkeeping.
localrules: all, stage_receptor, report, summary


rule all:
    default_target: True
    input:
        final_outputs()
