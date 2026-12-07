# Aggregate the per-target results into an HTML report plus a flat CSV.

def report_inputs(wildcards):
    """Only ask for the stages that are switched on in the config."""
    wanted = {}
    if as_bool(config.get("metrics", {}).get("enabled", True)):
        wanted["metrics"] = f"{OUTDIR}/{wildcards.target}/metrics.csv"
    if as_bool(config.get("docking", {}).get("enabled", True)):
        wanted["docking"] = f"{OUTDIR}/{wildcards.target}/qvina/qvina2_scores.csv"
    if not wanted:
        # nothing enabled: still depend on the generated molecules
        wanted["sdf"] = f"{OUTDIR}/{wildcards.target}/sdf/{wildcards.target}_gen.sdf"
    return wanted


rule report:
    input:
        unpack(report_inputs)
    output:
        html = OUTDIR + "/{target}/report.html",
        csv  = OUTDIR + "/{target}/report.csv",
    params:
        metrics = lambda w, input: getattr(input, "metrics", ""),
        docking = lambda w, input: getattr(input, "docking", ""),
        src     = SRC,
    log:
        OUTDIR + "/{target}/logs/report.log",
    threads: 1
    resources:
        mem_mb = 2000,
        runtime = 15,
    shell:
        'python -u "{params.src}/workflow/scripts/build_report.py"'
        "  --target {wildcards.target}"
        '  --metrics "{params.metrics}"'
        '  --docking "{params.docking}"'
        '  --out-html "{output.html}"'
        '  --out-csv "{output.csv}"'
        '  > "{log}" 2>&1'


rule summary:
    """One table across all targets."""
    input:
        expand(OUTDIR + "/{target}/report.csv", target=sorted(TARGETS)),
    output:
        csv = OUTDIR + "/summary.csv",
    params:
        src = SRC,
    log:
        OUTDIR + "/logs/summary.log",
    threads: 1
    resources:
        mem_mb = 2000,
        runtime = 15,
    shell:
        'python -u "{params.src}/workflow/scripts/merge_summary.py"'
        '  --inputs {input:q} --out "{output.csv}"'
        '  > "{log}" 2>&1'
