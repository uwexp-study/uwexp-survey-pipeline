"""Aggregate sample-composition table for the deposit.

Demographics are not released per person, so the deposit ships one aggregate
table instead: per-cohort counts and percentages for each demographic variable.
A reader can see the sample composition without any record-level demographic data.

The demographic variables are exactly the columns the splitter tags 'managed'
(so the table and the withheld set never drift apart), minus age and the questions
answered by typing. Text typed into any other question is counted as TYPED, so no
participant's own words reach the table. Two coding
differences are handled first: the 2019 sex field is coded {0,1} instead of {1,2}, and
income code 0 ("Prefer not to respond", recoded from 8) is counted as missing.

Output: release/sample_composition.csv, long format
  cohort_year, phase, variable, category, n, pct, suppressed
Binary indicator columns collapse to a single 'endorsed' category; other columns
are reported per response code. Cells below `suppress_lt` are blanked but kept as
rows. The percentages give away each variable's total, so further cells are blanked
until the hidden ones cannot be worked out by subtraction.
"""
import csv
import os

import pandas as pd

from release_split.tiers import resolve_tier, IDENTIFIERS, strip_to_base

PHASE_YEAR = {'I': '2018', 'II': '2019', 'III': '2020',
              'IV': '2021', 'V': '2022', 'VI': '2023'}

# Withheld and not summarized here either: age, and the questions answered by typing
# (employment dates and the disability accommodations received).
EXCLUDE = {'age', 'workstart', 'workend', 'drs_services'}

# The only words allowed as a category. Anything else that is not a number was typed
# by a participant and is counted under TYPED instead of being shown.
LABELS = {'Asian', 'Biracial', 'Black', 'Latinx', 'White',   # race
          'Like', 'Neutral', 'Dislike'}                      # 2018 SES ladder
TYPED = 'typed answer (not shown)'


def demographic_columns(df, crosswalk, prefixes):
    """Columns of df the splitter would withhold as 'managed' (minus EXCLUDE)."""
    out = []
    for col in df.columns:
        if col in IDENTIFIERS:
            continue
        if any(f in EXCLUDE for f in strip_to_base(col)):
            continue
        if resolve_tier(col, crosswalk, prefixes=prefixes) == 'managed':
            out.append(col)
    return out


def apply_quality_fixes(df, phase):
    """Return df with the demographic coding fixes applied.

    - Phase II (2019) 'sex' is coded {0,1}; shift to the {1,2} used elsewhere.
    - 'income' code 0 is "Prefer not to respond" (recoded from 8); count it as missing.
    """
    df = df.copy()
    if phase == 'II' and 'sex' in df.columns:
        df['sex'] = pd.to_numeric(df['sex'], errors='coerce') + 1
    if 'income' in df.columns:
        inc = pd.to_numeric(df['income'], errors='coerce')
        df['income'] = inc.where(inc != 0)
    return df


def _is_binary(series):
    vals = set(series.dropna().unique())
    return vals and vals <= {0, 1, 0.0, 1.0, True, False}


def _rows_for(series, cohort_n):
    """Yield (category, n, denominator) triples describing one column.

    Binary indicators (mostly multi-select checkboxes coded 1/blank) collapse to
    a single 'endorsed' count taken over the whole cohort, since a blank means
    'not endorsed' rather than 'no answer'. Other columns list each response code
    with the count of non-null responses as the denominator.
    """
    if _is_binary(series):
        yield ('endorsed', int((series == 1).sum()), cohort_n)
    else:
        s = series.dropna()
        n_valid = int(s.shape[0])
        num = pd.to_numeric(s, errors='coerce')
        if num.notna().all():
            keyed = num
        else:
            keyed = s.astype(str).str.strip()
            keyed = keyed.where(num.notna() | keyed.isin(LABELS), TYPED)
        for cat, cnt in keyed.value_counts().sort_index().items():
            cat = int(cat) if isinstance(cat, float) and float(cat).is_integer() else cat
            yield (cat, int(cnt), n_valid)


def _suppressed(counts, suppress_lt):
    """Indexes of the cells to blank in one variable's list of counts.

    Starts from the cells below suppress_lt, then adds the smallest remaining cells
    until at least two are hidden and together they reach suppress_lt.
    """
    hidden = {i for i, n in enumerate(counts) if 0 < n < suppress_lt}
    if not hidden or len(counts) == 1:
        return hidden
    rest = sorted((n, i) for i, n in enumerate(counts) if n >= suppress_lt)
    while rest and (len(hidden) < 2
                    or sum(counts[i] for i in hidden) < suppress_lt):
        hidden.add(rest.pop(0)[1])
    return hidden


def build_rows(results_dir, crosswalk, prefixes, phases=tuple(PHASE_YEAR),
               suppress_lt=5):
    """Build the long-format composition rows across all cohorts."""
    rows = []
    for ph in phases:
        path = f'{results_dir}/prepost/UW-phase{ph}/UWEXP-demo-phase{ph}_prepped.csv'
        if not os.path.exists(path):
            continue
        df = apply_quality_fixes(pd.read_csv(path, low_memory=False), ph)
        year = PHASE_YEAR.get(ph, ph)
        cohort_n = len(df)
        for col in demographic_columns(df, crosswalk, prefixes):
            cells = list(_rows_for(df[col], cohort_n))
            hidden = _suppressed([n for _, n, _ in cells], suppress_lt)
            for i, (cat, n, n_valid) in enumerate(cells):
                suppressed = i in hidden
                rows.append({
                    'cohort_year': year, 'phase': ph, 'variable': col,
                    'category': cat,
                    'n': '' if suppressed else n,
                    'pct': '' if suppressed or not n_valid
                           else round(100 * n / n_valid, 1),
                    'suppressed': int(suppressed),
                })
    return rows


def write(results_dir, crosswalk, prefixes, phases=tuple(PHASE_YEAR),
          suppress_lt=5, path=None):
    """Write release/sample_composition.csv and return its path."""
    rows = build_rows(results_dir, crosswalk, prefixes, phases, suppress_lt)
    if path is None:
        path = os.path.join(results_dir, 'release', 'sample_composition.csv')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = ['cohort_year', 'phase', 'variable', 'category', 'n', 'pct',
              'suppressed']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path
