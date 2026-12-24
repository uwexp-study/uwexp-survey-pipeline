"""k-anonymity report backing the de-identification claims.

Two scopes are written to release/deidentification_report.csv:

  public  - the deposited files, keyed on the quasi-identifiers that survive
            there. Demographics are withheld, so the only one left is the shared
            study calendar `date`.
  vde     - the enclave (VDE) demographic data, escalating QI combinations
            (gender, +race, +income, ...) to show that raw demographics drive
            most participants below k=5.

k is measured in distinct participants: rows are grouped by the QI columns and
each group's size is its number of distinct PIDs (so repeated EMA rows for one
person count once). In the date-keyed files only rows holding an answer count: the
combined EMA files carry a row for every participant on every date, and counting the
blank ones would make every date look full. k_min is the smallest group; pct_below is the share of
participants whose group is smaller than the threshold.
"""
import csv
import glob
import os

import pandas as pd

from release_split.tiers import IDENTIFIERS

PHASE_YEAR = {'I': '2018', 'II': '2019', 'III': '2020',
              'IV': '2021', 'V': '2022', 'VI': '2023'}

PUBLIC_THRESHOLD = 11
MANAGED_THRESHOLD = 5

# `date` is the only QI that can appear in the open deposit; the rest are withheld.
QI_DATE = 'date'
# Cumulative demographic combinations for the managed-scope escalation.
MANAGED_ESCALATION = [
    ['gender'],
    ['gender', 'race'],
    ['gender', 'race', 'income'],
    ['gender', 'race', 'income', 'orientation'],
    ['gender', 'race', 'income', 'orientation', 'generation'],
    ['age', 'gender', 'race'],
]


def k_stats(df, qi_cols, threshold):
    """Return (n_units, k_min, n_below, pct_below) over the given QI columns.

    Units are distinct PIDs when a PID column is present, else rows. Rows missing
    every QI value are ignored. k_min/pct are None when nothing is measurable.
    """
    cols = [c for c in qi_cols if c in df.columns]
    if not cols:
        return (0, None, None, None)
    sub = df.dropna(subset=cols, how='all').copy()
    key = 'PID' if 'PID' in sub.columns else None
    if key:
        sizes = sub.groupby(cols)[key].nunique()
        n_units = int(sub[key].nunique())
    else:
        sizes = sub.groupby(cols).size()
        n_units = int(len(sub))
    if not len(sizes) or not n_units:
        return (n_units, None, None, None)
    k_min = int(sizes.min())
    below = sizes[sizes < threshold]
    n_below = int(below.sum())
    return (n_units, k_min, n_below, round(100 * n_below / n_units, 1))


def answered(df):
    """Boolean mask of the rows that hold at least one non-key value."""
    cols = [c for c in df.columns if c not in IDENTIFIERS]
    return df[cols].notna().any(axis=1)


def sparse_dates(df, threshold=PUBLIC_THRESHOLD):
    """Dates on which 1 to threshold-1 participants answered."""
    if QI_DATE not in df.columns or 'PID' not in df.columns:
        return set()
    sizes = df[answered(df)].groupby(QI_DATE)['PID'].nunique()
    return set(sizes[sizes < threshold].index)


def blank_dates(df, dates):
    """Copy of df with every non-key value removed on the given dates; rows stay."""
    if QI_DATE not in df.columns or not dates:
        return df
    hit = df[QI_DATE].isin(dates)
    cols = [c for c in df.columns if c not in IDENTIFIERS]
    out = df.copy()
    out[cols] = out[cols].mask(hit)
    return out


def public_rows(release_dir, threshold=PUBLIC_THRESHOLD):
    """One report row per deposited public file, keyed on its `date` column."""
    rows = []
    pattern = os.path.join(release_dir, 'public', '**', '*.csv')
    for path in sorted(glob.glob(pattern, recursive=True)):
        df = pd.read_csv(path, low_memory=False)
        if QI_DATE not in df.columns:
            continue  # no quasi-identifier in this file
        n, kmin, nb, pct = k_stats(df[answered(df)], [QI_DATE], threshold)
        rel = os.path.relpath(path, release_dir)
        rows.append({
            'scope': 'public', 'unit': rel, 'qi_set': QI_DATE,
            'n_participants': n, 'k_min': kmin, 'n_below': nb,
            'pct_below': pct, 'threshold': threshold,
            'passes': int(kmin is not None and kmin >= threshold),
        })
    return rows


def managed_rows(results_dir, threshold=MANAGED_THRESHOLD,
                 phases=tuple(PHASE_YEAR)):
    """Escalating QI combinations on each cohort's raw demographic data."""
    from release_split import composition
    rows = []
    for ph in phases:
        path = f'{results_dir}/prepost/UW-phase{ph}/UWEXP-demo-phase{ph}_prepped.csv'
        if not os.path.exists(path):
            continue
        df = composition.apply_quality_fixes(pd.read_csv(path, low_memory=False), ph)
        for qi in MANAGED_ESCALATION:
            if not all(c in df.columns for c in qi):
                continue
            n, kmin, nb, pct = k_stats(df, qi, threshold)
            rows.append({
                'scope': 'vde', 'unit': PHASE_YEAR.get(ph, ph),
                'qi_set': '+'.join(qi), 'n_participants': n, 'k_min': kmin,
                'n_below': nb, 'pct_below': pct, 'threshold': threshold,
                'passes': int(kmin is not None and kmin >= threshold),
            })
    return rows


def write(release_dir, results_dir, path=None):
    """Write release/deidentification_report.csv and return its path."""
    rows = public_rows(release_dir) + managed_rows(results_dir)
    if path is None:
        path = os.path.join(release_dir, 'deidentification_report.csv')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = ['scope', 'unit', 'qi_set', 'n_participants', 'k_min', 'n_below',
              'pct_below', 'threshold', 'passes']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ('' if r.get(k) is None else r[k]) for k in fields})
    return path
