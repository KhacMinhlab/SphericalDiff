# QuickVina 2 docking. Two steps in two different containers, because
# prepare_receptor4.py only runs under Python 2.7.

rule stage_receptor:
    """analysis/docking_py27.py globs <pdb_dir>/*.pdb, so the receptor gets a
    directory of its own holding exactly one file, named after the target."""
    input:
        pdb = lambda w: TARGETS[w.target]["pdb"],
    output:
        pdb = OUTDIR + "/{target}/receptor/{target}.pdb",
    threads: 1
    resources:
        mem_mb = 1000,
        runtime = 10,
    shell:
        'cp "{input.pdb}" "{output.pdb}"'


rule prep_receptor:
    """PDB -> PDBQT, in the MGLTools / Python 2.7 side-car image."""
    input:
        pdb = OUTDIR + "/{target}/receptor/{target}.pdb",
    output:
        pdbqt = OUTDIR + "/{target}/pdbqt/{target}.pdbqt",
    params:
        pdb_dir   = OUTDIR + "/{target}/receptor",
        pdbqt_dir = OUTDIR + "/{target}/pdbqt",
        prep      = lambda w: config["docking"]["receptor_prep"],
        src       = SRC,
    log:
        OUTDIR + "/{target}/logs/prep_receptor.log",
    container:
        config["containers"]["mgltools"]
    threads: 1
    resources:
        mem_mb = 4000,
        runtime = 30,
    shell:
        # docking_py27.py does not create its output directory
        'mkdir -p "{params.pdbqt_dir}" && '
        'python2 "{params.src}/analysis/docking_py27.py"'
        '  "{params.pdb_dir}" "{params.pdbqt_dir}" {params.prep}'
        '  > "{log}" 2>&1 && '
        'test -s "{output.pdbqt}"'


rule dock:
    """QuickVina 2 scoring of every generated molecule.

    The box is centred on each molecule's own centroid (size 20 A), so no
    reference ligand is needed here. Partial results are cached by
    analysis/docking.py itself: an existing *_out.sdf is reused.
    """
    input:
        pdbqt = OUTDIR + "/{target}/pdbqt/{target}.pdbqt",
        sdf   = OUTDIR + "/{target}/sdf/{target}_gen.sdf",
    output:
        csv = OUTDIR + "/{target}/qvina/qvina2_scores.csv",
    params:
        pdbqt_dir = OUTDIR + "/{target}/pdbqt",
        sdf_dir   = OUTDIR + "/{target}/sdf",
        out_dir   = OUTDIR + "/{target}/qvina",
        scheme    = lambda w: config["docking"]["name_scheme"],
        dict_flag = lambda w: "--write_dict" if as_bool(
            config["docking"].get("write_dict", False)) else "",
        src       = SRC,
    log:
        OUTDIR + "/{target}/logs/dock.log",
    benchmark:
        OUTDIR + "/{target}/logs/dock.benchmark.tsv"
    container:
        config["containers"]["main"]
    threads: 8
    resources:
        mem_mb = 16000,
        runtime = 480,
    shell:
        'mkdir -p "{params.out_dir}" && '
        'python -u "{params.src}/analysis/docking.py"'
        '  --pdbqt_dir "{params.pdbqt_dir}"'
        '  --sdf_dir "{params.sdf_dir}"'
        '  --out_dir "{params.out_dir}"'
        "  --dataset {params.scheme}"
        "  --write_csv {params.dict_flag}"
        '  > "{log}" 2>&1'
