"""Generate the *raw* measure-level crosswalk from codebook/UWEXP_codebook.xlsx.

Output: release_split/variable_tier_generated.csv, the automated measure-tier
pass straight from the workbook. It is not the source of truth at split time;
`build_variable_tier.py` merges it with `tier_overrides.csv` to produce
`variable_tier.csv`.

Usage (from analysis-scripts/):  python3 release_split/generate_crosswalk.py
"""
from pathlib import Path
from release_split.crosswalk import build_crosswalk, write_crosswalk

ROOT = Path(__file__).resolve().parents[1]          # analysis-scripts/
XLSX = ROOT.parent / 'codebook' / 'UWEXP_codebook.xlsx'   # project-root/codebook/
OUT = Path(__file__).resolve().parent / 'variable_tier_generated.csv'

if __name__ == '__main__':
    rows = build_crosswalk(str(XLSX))
    write_crosswalk(rows, str(OUT))
    n_unres = sum(1 for r in rows if r['tier'] == '')
    print(f'wrote {OUT} with {len(rows)} rows; {n_unres} with no tier '
          f'(resolved via tier_overrides.csv)')
