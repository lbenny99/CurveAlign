"""Generate the Patient 022 Newick phylogeny using the external SITKA tools."""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Phylo

from src.experiments.common import ROOT

PATIENT = 'SPECTRUM-OV-022'
TREE_NAME = f'{PATIENT}_cell_tree.newick'


def prepare_cn(source, destination):
    """Convert genomic-bin CN data into SITKA's locus-by-cell CSV format."""
    raw = pd.read_csv(source, index_col=0, low_memory=False)
    raw.index = raw.index.astype(str).str.replace('chr', '', regex=False)
    if not {'start', 'end'}.issubset(raw.columns):
        raise ValueError('Use the genomic-bin CN matrix, with chromosome index and start/end columns.')
    raw['start'] = pd.to_numeric(raw['start'], errors='raise')
    raw['end'] = pd.to_numeric(raw['end'], errors='raise')
    chromosome_order = {str(i): i for i in range(1, 23)}
    chromosome_order.update({'X': 23, 'Y': 24})
    raw['_chrom'] = raw.index
    raw['_chrom_order'] = raw['_chrom'].map(chromosome_order)
    if raw['_chrom_order'].isna().any():
        raise ValueError('Unexpected chromosome labels in genomic-bin CN input.')
    raw = raw.sort_values(['_chrom_order', 'start', 'end'], kind='stable')
    cn = raw.drop(columns=['start', 'end', '_chrom', '_chrom_order']).apply(pd.to_numeric, errors='raise')
    values = cn.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isclose(values, np.round(values)).all():
        raise ValueError('SITKA requires finite integer copy numbers.')
    cn = cn.astype(int)
    cn.index = [f'{chrom}_{int(start)}_{int(end)}'
                for chrom, start, end in zip(raw['_chrom'], raw['start'], raw['end'])]
    cn.columns = cn.columns.astype(str)
    if cn.empty or not cn.index.is_unique or not cn.columns.is_unique:
        raise ValueError('Empty matrix or duplicate locus/cell identifiers.')
    # The original cntob.R expects a header containing only cell IDs.
    with destination.open('w') as f:
        f.write(','.join(cn.columns) + '\n')
        cn.to_csv(f, header=False, index=True)
    print(f'Prepared {cn.shape[0]} genomic bins x {cn.shape[1]} DNA cells.', flush=True)
    return set(cn.columns)


def run_command(command, cwd, log):
    """Run an external command, preserving its output for provenance."""
    command = list(map(str, command))
    print('$ ' + ' '.join(command), flush=True)
    result = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    log.write_text(result.stdout)
    if result.returncode != 0:
        raise RuntimeError(f'{command[0]} failed (exit {result.returncode}); see {log}')
    return result.stdout


def run_stage(binary, args, expected_file, work):
    """Copy each timestamped SITKA output before the next stage changes latest."""
    stdout = run_command([binary, *args], work, work / f'{binary.name}.log')
    match = re.search(r'outputFolder\s*:\s*(.+)', stdout)
    if not match:
        raise RuntimeError(f'Could not locate outputFolder; see {binary.name}.log')
    folder = Path(match.group(1).strip())
    if not folder.is_absolute():
        folder = work / folder
    files = sorted(folder.rglob(expected_file))
    if len(files) != 1:
        raise RuntimeError(f'Expected one {expected_file} in {folder}; found {len(files)}.')
    output = work / expected_file
    shutil.copy2(files[0], output)
    return output


def validate_tree(path, expected_cells):
    """All original DNA cells must appear exactly once in the tree."""
    tree = Phylo.read(path, 'newick')
    labels = [leaf.name.removeprefix('cell_') for leaf in tree.get_terminals()
              if leaf.name is not None]
    if (len(labels) != len(tree.get_terminals()) or len(labels) != len(set(labels))
            or set(labels) != expected_cells):
        raise ValueError('Tree tips do not match the genomic-bin CN cell identifiers exactly.')
    print(f'Validated Newick tree: {len(labels)} DNA cells.', flush=True)


def git_commit(root):
    result = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def build_tree(sitka, cnv, results, prepare_only=False):
    sitka, cnv = Path(sitka).resolve(), Path(cnv).resolve()
    work = Path(results).resolve() / 'sitka'
    if not cnv.is_file():
        raise FileNotFoundError(f'Original genomic-bin CN file not found: {cnv}')
    bin_dir = sitka / 'sitka/build/install/nowellpack/bin'
    converter = sitka / 'example/cntob.R'
    executables = ['corrupt-straighten', 'corrupt-filter', 'corrupt-infer-with-noisy-params',
                   'corrupt-average', 'corrupt-greedy']
    if not prepare_only:
        if not converter.is_file() or not all((bin_dir / name).is_file() for name in executables):
            raise FileNotFoundError('SITKA is not built. See the README setup instructions.')
        if not shutil.which('Rscript') or not shutil.which('java'):
            raise RuntimeError('Rscript and Java 8 must be available on PATH.')
    work.mkdir(parents=True, exist_ok=True)
    prepared = work / 'sitka_cnv.csv'
    expected_cells = prepare_cn(cnv, prepared)
    if prepare_only:
        return prepared

    # Preserve the original recorded SITKA settings and stage order.
    binary = work / 'binary.csv'
    run_command(['Rscript', converter, '-i', prepared, '-o', binary],
                work, work / 'cntob.log')
    if not binary.is_file():
        raise FileNotFoundError(f'CN conversion did not create {binary}.')
    straightened = run_stage(bin_dir / 'corrupt-straighten',
                             ['--input', binary, '--neighborhoodSize', '2'],
                             'output.csv', work)
    run_stage(bin_dir / 'corrupt-filter',
              ['--input', straightened, '--lowerFraction', '0.05'],
              'filtered.csv', work)
    phylo = run_stage(bin_dir / 'corrupt-infer-with-noisy-params', [
        '--model.globalParameterization', 'true',
        '--model.binaryMatrix', 'filtered.csv',
        '--model.fprBound', '0.1', '--model.fnrBound', '0.5',
        '--engine', 'PT', '--engine.initialization', 'FORWARD',
        '--engine.nScans', '1000', '--engine.nPassesPerScan', '1',
        '--engine.nChains', '1'], 'phylo.csv', work)
    run_stage(bin_dir / 'corrupt-average',
              ['--csvFile', phylo, '--logisticTransform', 'false'],
              'average.csv', work)
    tree = run_stage(bin_dir / 'corrupt-greedy',
                     ['--tipInclusionProbabilities', 'ReadOnlyCLMatrix', 'average.csv'],
                     'tree.newick', work)
    validate_tree(tree, expected_cells)
    destination = work / TREE_NAME
    shutil.copy2(tree, destination)
    manifest = {'input': str(cnv), 'sitka_commit': git_commit(sitka),
                'tree': str(destination), 'dna_cells': len(expected_cells),
                'neighborhoodSize': 2, 'lowerFraction': 0.05,
                'globalParameterization': True, 'fprBound': 0.1, 'fnrBound': 0.5,
                'engine': 'PT', 'initialization': 'FORWARD', 'nScans': 1000,
                'nPassesPerScan': 1, 'nChains': 1, 'logisticTransform': False,
                'tree_method': 'greedy'}
    (work / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Saved tree: {destination}')
    return destination


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--treealign', type=Path, default=ROOT.parent / 'TreeAlign')
    p.add_argument('--sitka', type=Path, default=ROOT.parent / 'sitkatree')
    p.add_argument('--cnv', type=Path, help='Original genomic-bin CN CSV (not gene-level CN)')
    p.add_argument('--results', type=Path, default=ROOT / 'results')
    p.add_argument('--prepare-only', action='store_true', help='Validate and format CN input without R/Java')
    a = p.parse_args()
    cnv = a.cnv or a.treealign / 'data/patient_022' / f'{PATIENT}_cnv.csv'
    build_tree(a.sitka, cnv, a.results, a.prepare_only)
