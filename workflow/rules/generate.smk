# Phase 1: pocket-conditioned molecule generation (GPU).

rule generate:
    """generate_ligands.py for one target.

    The SDF is written as <target>_gen.sdf inside its own directory because
    two downstream scripts expect that shape:
      * eval_ligands.py takes an input *directory* and scans it recursively
      * analysis/docking.py (name_scheme=crossdocked) derives the receptor
        file name from the part of the SDF stem before the first '_'
    """
    input:
        pdb        = lambda w: TARGETS[w.target]["pdb"],
        checkpoint = CHECKPOINT,
        ref_ligand = optional_input("ref_ligand"),
        fix_atoms  = optional_input("fix_atoms"),
    output:
        sdf = OUTDIR + "/{target}/sdf/{target}_gen.sdf",
    params:
        pocket = lambda w: pocket_args(TARGETS[w.target]),
        fix    = lambda w: fix_atoms_args(TARGETS[w.target]),
        args   = lambda w: generate_args(config, overrides(w)),
        src    = SRC,
    log:
        OUTDIR + "/{target}/logs/generate.log",
    benchmark:
        OUTDIR + "/{target}/logs/generate.benchmark.tsv"
    container:
        config["containers"]["main"]
    threads: 4
    resources:
        gpu = 1,
        mem_mb = 32000,
        runtime = 720,            # minutes; used by the SLURM profile
    shell:
        'python -u "{params.src}/generate_ligands.py"'
        '  --checkpoint "{input.checkpoint}"'
        '  --pdbfile "{input.pdb}"'
        "  {params.pocket}"
        "  {params.fix}"
        '  --outfile "{output.sdf}"'
        "  {params.args}"
        '  > "{log}" 2>&1'
