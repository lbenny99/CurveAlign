# CurveAlign

CurveAlign extends TreeAlign to infer continuous copy-number dosage-response relationships from unpaired single-cell DNA and RNA data. This repository contains the library-size-adjusted MAP-EM model and the experiments and figure scripts used in our CPSC 536 project.

## Setup

Create a parent project directory and clone the CurveAlign and TreeAlign repositories into it using the commands below.

```bash
mkdir CurveAlign_project
cd CurveAlign_project
git clone https://github.com/lbenny99/CurveAlign.git
git clone https://github.com/shahcompbio/TreeAlign.git
```

The directory should look like this:

```text
CurveAlign_project/
├── TreeAlign/          # Original package and external data
└── CurveAlign/
    ├── README.md
    ├── requirements.txt
    ├── src/
    │   ├── curvealign.py
    │   ├── experiments/
    │   └── figures/
    └── results/        # Created when scripts are run
```

Create a virtual environment in the CurveAlign directory (Python 3.10 or 3.11 recommended):

```bash
cd CurveAlign
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e ../TreeAlign
```

On Windows, activate the environment using `.venv\Scripts\Activate.ps1` in PowerShell instead. TreeAlign and CloneAlign comparisons use the original TreeAlign package; its source code is not duplicated here. CurveAlign itself only requires NumPy, pandas and SciPy.

Run all subsequent commands from the CurveAlign repository root with the virtual environment activated.

## Data

No patient data or fitted results are included in this repository.

The simulations and three-clone Patient 022 analysis use the public example data included in the TreeAlign checkout. No separate download is needed for these experiments. The scripts look for `example_expr.csv`, `example_gene_cnv.csv` and `example_cell_clone.csv` in `TreeAlign/data/` or `TreeAlign/data/example/`.

For the fourteen-clone analysis and buffered simulation, download the following archives from the original authors' [TreeAlign Zenodo dataset](https://doi.org/10.5281/zenodo.7517412):

- `scdna_data.tar.gz`
- `scrna_data.tar.gz`
- `treealign_data.tar.gz`

Extract the archives outside CurveAlign. Locate the processed Patient SPECTRUM-OV-022 RNA counts, gene-level CN matrix, genomic-bin CN matrix (for SITKA) and published total-CN gene dependency scores. Place or link these files at the following paths relative to the parent project directory:

```text
TreeAlign/data/
├── patient_022/
│   ├── SPECTRUM-OV-022_expr.csv
│   ├── SPECTRUM-OV-022_gene_cnv.csv
│   └── SPECTRUM-OV-022_cnv.csv
└── OV2298/treealign_data_availability/
    └── SPECTRUM-OV-022_gene_type_score_tree_total_cn.csv
```

These are the paths expected by the experiment scripts, not necessarily the directory structure inside the downloaded archives. The RNA and gene-level CN matrices are genes × cells. The genomic-bin CN file has chromosome row labels, `start` and `end` columns, and one column per DNA cell. The archive extraction and exact full-cohort data mapping have not been independently verified in a fresh installation. The dependency score file location can also be supplied with `--scores` to `src.experiments.patient022`.

## SITKA phylogeny (fourteen-clone analysis)

We reconstructed the Patient 022 phylogeny from genomic-bin CN profiles using [SITKA](https://github.com/UBC-Stat-ML/sitkatree). This step is only needed for the higher-resolution analysis, not the quick test or three-clone analysis. SITKA remains a separate external dependency. Install Java 8 (set `JAVA_HOME` and `PATH` accordingly) and R with `Rscript` available, then run from the CurveAlign root:

```bash
git clone https://github.com/UBC-Stat-ML/sitkatree.git ../sitkatree
Rscript -e 'install.packages(c("dplyr", "tidyr", "reshape2", "data.table", "optparse"), repos="https://cloud.r-project.org")'
(cd ../sitkatree/sitka && chmod +x gradlew && ./gradlew installDist)
```

See the official SITKA installation instructions if the Gradle build fails. The original run used Java 8; neither Java nor R is installed by `pip`.

After obtaining the genomic-bin CN file above, run:

```bash
# Optional input-format check only (no Java or R required)
python -m src.experiments.sitka_tree --prepare-only

# Full tree construction
python -m src.experiments.sitka_tree
```

The wrapper formats the input, invokes the official `cntob.R` and SITKA binaries for jitter correction, marker filtering, posterior inference, averaging and greedy estimation. It uses the original settings: neighbourhood size 2, lower marker frequency 0.05, global parameterization, FPR bound 0.1, FNR bound 0.5, PT with FORWARD initialization, 1,000 scans, one pass per scan, one chain and no logistic transform during averaging. The validated Newick tree, run logs and manifest are written to `results/sitka/`. To use a different installation or genomic-bin CN file, pass `--sitka /path/to/sitkatree` or `--cnv /path/to/cnv.csv`.

The fourteen-clone analysis automatically reads the generated `results/sitka/SPECTRUM-OV-022_cell_tree.newick`. It groups terminal cells sharing a direct parent, selects groups of at least 20 cells at 60% CN consensus, and merges groups with identical CN profiles. If the original generated tree is already available, skip the expensive SITKA run and provide it with `--tree /path/to/original.newick` to `src.experiments.patient022`. The original SITKA revision and RNG state are not established; a regenerated tree may yield a different partition. The fourteen-clone experiment checks the manuscript cohort dimensions rather than silently treating a different partition as the published result.

## Quick test

```bash
python -m src.figures.figure1
python -m src.experiments.simulations --quick
```

The quick test runs a single non-binary simulation comparing CurveAlign, TreeAlign and CloneAlign with reduced fitting settings. It tests installation and model execution rather than reproducing the full benchmark.

## Experiments

```bash
# Binary and non-binary simulations, CN diversity and ablations (Figure 2)
python -m src.experiments.simulations
python -m src.experiments.sparsity
python -m src.experiments.ablations

# Patient 022 integration and phylogenetic resolution (Figures 3 and 4)
python -m src.experiments.patient022 --part three
# Generate the SITKA tree as described above before the next command.
python -m src.experiments.patient022 --part fourteen

# Buffered population simulation (Figure 4G–H)
python -m src.experiments.buffered
```

Run the fourteen-clone analysis before the buffered simulation. The full experiments may be computationally expensive. The default input repository is `../TreeAlign`; use `--treealign /path/to/TreeAlign` if it is elsewhere. Experiment scripts also accept `--results /path/to/results`.

## Figures

After running the corresponding experiments:

```bash
python -m src.figures.figure1
python -m src.figures.figure2
python -m src.figures.figure3
python -m src.figures.figure4
```

Figure 1 is schematic and requires no fitted results. Figure 3 also uses the fourteen-clone resolution sweep. Figures and numerical outputs are written to `results/`, which is excluded from Git.

## Model

The main implementation is `src/curvealign.py`. `LibrarySizeNBEM.fit()` accepts a cell-by-gene raw RNA count matrix and a clone-by-gene consensus CN matrix with aligned gene identifiers. Library sizes, when provided, are total UMI counts per RNA cell before gene selection. The `experiments/` directory contains the fitting and evaluation procedures, and `figures/` contains the plotting scripts.

## Reproduction notes

The quick three-method simulation and the public three-clone experiment have been tested on a clean local installation. The full fourteen-clone pipeline and complete benchmark sweep have not been independently rerun from a fresh checkout. Exact numerical reproduction of the full benchmark also depends on the original simulation settings and TreeAlign version; the original revision was not recorded. The three-clone script uses gene-alignment checks rather than the former 931-gene assertion; the public dataset yielded 1,793 eligible genes. The standalone SITKA wrapper preserves the settings from the original tree-construction notebook. It has not been rerun with real SITKA binaries or the full original genomic-bin data in this version.

## Reference

Shi et al. (2024). Allele-specific transcriptional effects of subclonal copy number alterations enable genotype-phenotype mapping in cancer cells. *Nature Communications*, 15, 2482. [https://doi.org/10.1038/s41467-024-46710-0](https://doi.org/10.1038/s41467-024-46710-0).

Salehi et al. (2023). Cancer phylogenetic tree inference at scale from 1000s of single cell genomes. *Peer Community Journal*, 3, e63. [https://doi.org/10.24072/pcjournal.292](https://doi.org/10.24072/pcjournal.292).
