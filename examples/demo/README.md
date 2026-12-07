# Demo target

A single prepared target for trying SphericalDiff end to end without
downloading a dataset.

| File | Contents |
|---|---|
| `protein.pdb` | receptor, chain A, 392 residues, 6400 atoms (prepared in MOE) |
| `ligand.sdf` | reference ligand `lig14bqu`, 32 heavy atoms (+36 H), 3D |

The reference ligand is bound in the pocket (1.96 A to the nearest receptor
atom); 60 residues lie within 8 A of it. It is used only to *define* the
pocket by distance cutoff — it is not an input to the model.

## Run the whole pipeline

```bash
snakemake --profile workflow/profiles/local \
    --config pdb=examples/demo/protein.pdb \
             ref_ligand=examples/demo/ligand.sdf \
             target=demo \
             checkpoint=<your-checkpoint>.ckpt
```

Results appear in `results/demo/` (generated SDF, metrics, docking scores,
report). See [`docs/WORKFLOW.md`](../../docs/WORKFLOW.md).

## Or just the generation step

```bash
python generate_ligands.py \
    --checkpoint <your-checkpoint>.ckpt \
    --pdbfile examples/demo/protein.pdb \
    --ref_ligand examples/demo/ligand.sdf \
    --outfile results/demo.sdf \
    --n_samples 10 --sanitize --relax
```

`--n_samples 10` keeps the demo short; the default is 100.

## Defining the pocket by residue instead

The same pocket, given explicitly (residues within 8 A of the reference
ligand, chain A):

```bash
--pocket_ids A:155 A:158 A:162 A:165 A:199 A:200 A:202 A:203 A:204 A:205 \
             A:206 A:207 A:208 A:209 A:210 A:211 A:213 A:214 A:234 A:275 \
             A:276 A:277 A:278 A:279 A:280 A:281 A:282 A:283 A:284 A:285 \
             A:286 A:287 A:288 A:289 A:290 A:291 A:309 A:310 A:311 A:312 \
             A:313 A:314 A:315 A:316 A:317 A:318 A:319 A:320 A:321 A:322 \
             A:323 A:324 A:325 A:326 A:327 A:352 A:355 A:359 A:362 A:363
```

Use one or the other, never both.
