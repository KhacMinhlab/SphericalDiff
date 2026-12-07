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


rule all:
    default_target: True
    input:
        final_outputs()
