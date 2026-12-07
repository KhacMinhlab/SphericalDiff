# Molecular property metrics: QED, SA, LogP, Lipinski, per-pocket diversity.

rule metrics:
    """eval_ligands.py on the generated SDF.

    It takes a *directory* and walks it recursively, which is why generate
    writes into results/<target>/sdf/. --outfile makes the output name
    deterministic so it can be declared here.
    """
    input:
        sdf = OUTDIR + "/{target}/sdf/{target}_gen.sdf",
    output:
        csv = OUTDIR + "/{target}/metrics.csv",
    params:
        sdf_dir = OUTDIR + "/{target}/sdf",
        out_dir = OUTDIR + "/{target}",
        src     = SRC,
    log:
        OUTDIR + "/{target}/logs/metrics.log",
    container:
        config["containers"]["main"]
    threads: 2
    resources:
        mem_mb = 8000,
        runtime = 60,
    shell:
        'python -u "{params.src}/eval_ligands.py"'
        '  "{params.sdf_dir}" "{params.out_dir}"'
        "  --outfile metrics.csv"
        '  > "{log}" 2>&1'
