"""Find the processed survey files and split each into the public/dua trees.

Input files, per phase I-VI:
  item-level : per-survey prepped files (raw item responses)
      results/prepost/UW-phaseX/UWEXP-{demo,pre,post,pre1}-phaseX_prepped.csv
      results/emas/UW-phaseX/<daypart>-phaseX_prepped.csv
  composite  : person-level derived / aggregated files
      results/emas/UW-phaseX/aggregated-ema-phaseX.csv  -> ema.csv
      results/prepost/UWEXP-phaseX_merged.csv           -> prepost.csv  (outer join)

Only these exact patterns are read, so intermediates (*_cleaned, *_unfinished,
*_agg, *_merged_inner, *_special, *parical, *pre_demo, run logs) are left out.

Output goes to release/{tier}/{kind}/{year}/{name}.csv, where kind is 'composite'
(composite/summary scores) or 'item-level' (raw item responses of measures with no
composite score). The two kinds hold disjoint columns: the composite prepost file is
reduced to its scores, the item-level pre/post files to their no-composite items, and
the aggregated EMA is split by column into a composite ema.csv and an item-level
ema.csv. Unclassified columns are dropped; exact-duplicate columns are removed; both
are recorded in the manifest.
"""
import csv
import glob
import os
import re

import pandas as pd

from release_split import (composite_scores, composition, derive_composites,
                           ema_composites, gpa, kanon, pid_randomize)
from release_split.splitter import split_frame
from release_split.tiers import IDENTIFIERS

PHASES = ['I', 'II', 'III', 'IV', 'V', 'VI']

# Cohort year per phase.
PHASE_YEAR = {'I': '2018', 'II': '2019', 'III': '2020',
              'IV': '2021', 'V': '2022', 'VI': '2023'}

_EXCLUDE = ('_cleaned', '_unfinished')

# Individual pre/post survey files that ship composite-only for scales with a composite
# ('special' is the SpecialPost 2020 cohort's post-equivalent survey).
PRE_POST_NAMES = {'demo', 'pre', 'post', 'pre1', 'special'}


def _ok(path):
    name = os.path.basename(path)
    return not any(tag in name for tag in _EXCLUDE)


def _individual_name(path, ph):
    """Survey-type stem from an individual prepped filename (no phase or ext)."""
    name = os.path.basename(path)
    # 'UWEXP-<type>-phaseX_prepped.csv' or '<daypart>-phaseX_prepped.csv'
    m = re.match(rf'(?:UWEXP-)?(.+?)-phase{ph}_prepped\.csv$', name)
    return m.group(1) if m else os.path.splitext(name)[0]


def discover_inputs(results_dir, phases=PHASES):
    """List every input file as {'path', 'kind', 'phase', 'year', 'name'}."""
    inputs = []

    def add(path, kind, ph, name):
        inputs.append({'path': path, 'kind': kind, 'phase': ph,
                       'year': PHASE_YEAR.get(ph, ph), 'name': name})

    for ph in phases:
        pp = f'{results_dir}/prepost/UW-phase{ph}'
        em = f'{results_dir}/emas/UW-phase{ph}'
        for path in sorted(glob.glob(f'{pp}/UWEXP-*-phase{ph}_prepped.csv')):
            if _ok(path):
                add(path, 'item-level', ph, _individual_name(path, ph))
        for path in sorted(glob.glob(f'{em}/*-phase{ph}_prepped.csv')):
            if _ok(path):
                add(path, 'item-level', ph, _individual_name(path, ph))
        agg = f'{em}/aggregated-ema-phase{ph}.csv'
        if os.path.exists(agg):
            add(agg, 'composite', ph, 'ema')
        merged = f'{results_dir}/prepost/UWEXP-phase{ph}_merged.csv'
        if os.path.exists(merged):
            add(merged, 'composite', ph, 'prepost')
    return inputs


def survey_pids(results_dir, ph):
    """PIDs seen in any prepped survey file for a phase (prepost + EMA)."""
    pids = set()
    for base in (f'{results_dir}/prepost/UW-phase{ph}', f'{results_dir}/emas/UW-phase{ph}'):
        for path in glob.glob(f'{base}/*_prepped.csv'):
            try:
                pids |= set(pd.read_csv(path, usecols=['PID'])['PID'].dropna().astype('int64'))
            except (ValueError, KeyError):
                pass
    return pids


def gpa_frames(results_dir, phases=PHASES):
    """Clean GPA frames as (item, df) pairs, ready to split like a normal input.

    Reads results/GPA/UWEXP-GPA-phaseX.csv (and the phase III special cohort),
    keeps survey-linked participants only, and labels each as a composite file.
    """
    out = []
    for ph in phases:
        pids = survey_pids(results_dir, ph)
        # Prefer a corrected/clean file over the raw registrar export.
        main = next((p for p in (f'{results_dir}/GPA/gpa-clean-phase{ph}.csv',
                                  f'{results_dir}/GPA/UWEXP-GPA-phase{ph}.csv')
                     if os.path.exists(p)), None)
        sources = []
        if main:
            sources.append((main, 'gpa'))
        special = f'{results_dir}/GPA/UWEXP-GPA-special-cohort-phase{ph}.csv'
        if os.path.exists(special):
            sources.append((special, 'gpa-special'))
        for path, name in sources:
            df = gpa.clean_gpa(gpa.extract_gpa(pd.read_csv(path)), pids)
            if len(df):
                out.append(({'kind': 'composite', 'phase': ph,
                             'year': PHASE_YEAR.get(ph, ph), 'name': name}, df))
            else:
                print(f'  warning: {os.path.basename(path)} has no participants that '
                      f'match phase {ph} survey PIDs; no GPA released for this cohort')
    return out


def load_crosswalk(path):
    """Read variable_tier.csv into {variable_name: tier}, skipping empty tiers."""
    out = {}
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            tier = (row.get('tier') or '').strip()
            name = (row.get('variable_name') or '').strip()
            if name and tier:
                out[name] = tier
    return out


def load_prefixes(path):
    """Read measure_prefix_tier.csv into a [(prefix, tier)] list."""
    out = []
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            prefix = (row.get('prefix') or '').strip()
            tier = (row.get('tier') or '').strip()
            if prefix and tier:
                out.append((prefix, tier))
    return out


def drop_duplicate_columns(df):
    """Remove 'base.N' columns that are identical to 'base'.

    Some aggregated files carry a column more than once; pandas reads the copies
    as base.1, base.2, ... We drop a copy only when it exactly equals the base
    column (NaNs included). Copies that actually differ are kept.

    Returns (deduped_df, [dropped names]).
    """
    dropped, keep = [], []
    for col in df.columns:
        m = re.match(r'^(.*)\.\d+$', str(col))
        if m and m.group(1) in df.columns and df[col].equals(df[m.group(1)]):
            dropped.append(col)
        else:
            keep.append(col)
    return df[keep], dropped


MANAGED_README = """# Virtual Data Enclave tier (ICPSR-administered)

This folder is the most restricted layer of the UWEXP release. It is deposited at
ICPSR for access **only in ICPSR's Virtual Data Enclave (VDE)**: the data stay on
ICPSR's servers, approved researchers analyze them remotely, and ICPSR staff review
every output for disclosure risk before it is released. The files cannot be
downloaded. Do not place them in a public-use or downloadable restricted-use file.

It holds the identifying data withheld from the open and restricted (DUA) tiers:

- **demographics** (age, sex, gender, race/ethnicity, orientation, income,
  disability, generation, housing, SES, etc.),
- **GPA** (registrar term and cumulative GPA, rounded to two decimals; FERPA
  education records),
- **UWEXP_pid_mapping.xlsx** (cross-cohort PID linkage for returning participants).

The sensitive scales (PTSD, EDS, CEDH, MED, BYAACQ, CSU, MLE, ACE, and the BDI-II
suicidal-ideation item) are released as composite/summary scores only, in the open
or DUA tier; their item-level responses are not released in any tier, and are not
kept here.

Files mirror the deposit layout: <kind>/<year>/<name>.csv, joinable to the open and
DUA files on PID. The original-to-code crosswalk (pid_crosswalk_RETAINED.csv) is a
re-identification key: it is kept by the research team and never deposited.
"""


def _find_pid_mapping(results_dir):
    """Path to the cross-cohort PID linkage file, or None."""
    candidates = [os.path.join(results_dir, 'pid_mapping.csv'),
                  os.path.join(os.path.dirname(results_dir), 'pid_mapping.csv')]
    return next((p for p in candidates if os.path.exists(p)), None)


def _answered_pids(df):
    """Original PIDs with at least one non-missing value outside the join keys."""
    if 'PID' not in df.columns:
        return set()
    values = df.drop(columns=[c for c in df.columns if c in IDENTIFIERS])
    if values.shape[1] == 0:
        return set()
    pids = pd.to_numeric(df.loc[values.notna().any(axis=1), 'PID'], errors='coerce')
    return set(pids.dropna().astype('int64'))


def _write_managed_readme(managed_root):
    os.makedirs(managed_root, exist_ok=True)
    with open(os.path.join(managed_root, 'README.md'), 'w') as f:
        f.write(MANAGED_README)


def iso_dates(df):
    """Copy of df with the `date` column written as YYYY-MM-DD (the EMA prep writes
    YYYY/MM/DD); the academic calendar and every other dated file use ISO dates."""
    if 'date' not in df.columns:
        return df
    out = df.copy()
    parsed = pd.to_datetime(out['date'], format='mixed', errors='raise')
    out['date'] = parsed.dt.strftime('%Y-%m-%d').where(out['date'].notna())
    return out


def released_rows(manifest, written):
    """Manifest rows for the files actually written. public/dua columns are kept
    only if their file was written in that tier; key columns ('both') only if the
    file exists in a deposited tier, else, when it exists only in the VDE tier,
    they are listed as 'vde'; withheld ('managed') columns are listed as 'vde'.
    Dropped and duplicate columns are left out."""
    out = []
    for r in manifest:
        tier, src = r['tier'], r['source']
        if tier in ('public', 'dua'):
            if (tier, src) in written:
                out.append(r)
        elif tier == 'both':
            if ('public', src) in written or ('dua', src) in written:
                out.append(r)
            elif ('vde', src) in written:
                out.append({**r, 'tier': 'vde'})
        elif tier == 'managed' and ('vde', src) in written:
            out.append({**r, 'tier': 'vde'})
    return out


def run(results_dir, crosswalk, phases=PHASES, prefixes=None):
    """Split every input file and write the release tree, manifests and reports.

    Resolves all frames first, then writes, so a run produces the whole tree or
    nothing. 'managed' columns (demographics), GPA and the cross-cohort linkage go
    to a separate managed_access/ tree, never into the deposit. The composite prepost
    file is reduced to its composite scores, the item-level pre/post files to their
    no-composite items, and the aggregated EMA is split (in handle) into a composite
    ema.csv and an item-level ema.csv. Only PIDs in the linkage registry that have at least
    one answer somewhere are released, remapped to a
    random code; the original->code crosswalk is retained outside the
    deposit. Unresolved columns are dropped and identical duplicates removed.
    """
    prepared = []  # (kind, year, name, public_df, dua_df, managed_df)
    manifest = []

    def emit(kind, name, phase, year, frame, dropped=(), dupes=()):
        """Tier one frame and record it under kind/year/name.csv."""
        source = f"{kind}/{year}/{name}.csv"
        pub, dua, managed, rows = split_frame(
            frame, crosswalk, source=source, prefixes=prefixes)
        if kind == 'composite' and name == 'prepost':
            # This file ships composite/subscale scores only. Filter before logging
            # so the manifest does not list the withheld items as released.
            pub = composite_scores.composite_only(pub)
            dua = composite_scores.composite_only(dua)
            kept = set(pub.columns) | set(dua.columns)
            for r in rows:
                if r['tier'] in ('public', 'dua') and r['column'] not in kept:
                    r['tier'] = 'drop'
        for col in dupes:
            rows.append({'source': source, 'column': col, 'tier': 'duplicate'})
        for col in dropped:
            rows.append({'source': source, 'column': col, 'tier': 'drop'})
        for r in rows:
            r['kind'], r['phase'], r['year'] = kind, phase, year
        prepared.append((kind, year, name, pub, dua, managed))
        manifest.extend(rows)

    def handle(item, df, dupes):
        name, phase, year = item['name'], item['phase'], item['year']
        if item['kind'] == 'composite' and name == 'ema':
            # The aggregated EMA carries both composite scores and item-level
            # aggregates; split it so the composite scores stay in composite/ and
            # the item-level aggregates move to item-level/ (codebook EMA col F).
            emit('composite', name, phase, year,
                 ema_composites.ema_composite_only(df), dupes=dupes)
            emit('item-level', name, phase, year,
                 ema_composites.ema_items_only(df))
        elif item['kind'] == 'item-level' and name in PRE_POST_NAMES:
            # Item-level pre/post files keep only measures with no composite score;
            # the composites ship from composite/prepost.csv and the items of scales
            # that have a composite are withheld (composite-only release).
            kept, dropped = composite_scores.keep_noncomposite_items(df)
            emit('item-level', name, phase, year, kept, dropped=dropped, dupes=dupes)
        elif item['kind'] == 'item-level':
            # Per-occasion EMA prompt files: drop the composite scores, keep the raw
            # items (the composites ship, aggregated, from composite/ema.csv).
            emit('item-level', name, phase, year,
                 ema_composites.ema_items_only(df), dupes=dupes)
        else:
            emit(item['kind'], name, phase, year, df, dupes=dupes)

    for item in discover_inputs(results_dir, phases=phases):
        df = pd.read_csv(item['path'], low_memory=False)
        df, dupes = drop_duplicate_columns(df)
        # Derive the ACE score before tiering drops the raw ACE items.
        df = derive_composites.add_derived(df)
        handle(item, df, dupes)

    gpa_out = list(gpa_frames(results_dir, phases=phases))
    linkage_path = _find_pid_mapping(results_dir)
    linkage = pd.read_csv(linkage_path) if linkage_path else None

    # A code is released only if it has at least one answer somewhere: in any tier
    # of any file, or in GPA. Codes with nothing but join keys (blank rows of the
    # EMA date grid) are not participants in the data.
    answered = set()
    for _k, _y, _n, pub, dua, managed in prepared:
        for fr in (pub, dua, managed):
            answered |= _answered_pids(fr)
    for _gitem, gdf in gpa_out:
        answered |= _answered_pids(gdf)

    # The linkage file is the enrollment registry: only PIDs listed there (and
    # answered) are released. With no linkage present, nothing is filtered.
    valid_pids = None
    if linkage is not None:
        valid_pids = {int(x) for c in linkage.columns
                      for x in pd.to_numeric(linkage[c], errors='coerce').dropna().astype('int64')}
        valid_pids &= answered

    def keep_valid(df):
        if valid_pids is None or 'PID' not in df.columns:
            return df
        return df[pd.to_numeric(df['PID'], errors='coerce').isin(valid_pids)]

    # One PID mapping over the released participants, applied to every file.
    if valid_pids is not None:
        pid_source = valid_pids
    else:
        pid_source = set()
        for _k, _y, _n, pub, dua, managed in prepared:
            for fr in (pub, dua, managed):
                if 'PID' in fr.columns:
                    pid_source |= set(fr['PID'].dropna().astype('int64'))
    crosswalk_path = os.path.join(results_dir, 'pid_crosswalk_RETAINED.csv')
    pid_map = pid_randomize.build_pid_map(
        pid_source, existing=pid_randomize.load_crosswalk(crosswalk_path))

    release = os.path.join(results_dir, 'release')
    written = set()  # (tier, source) of every file actually written; 'vde' = managed
    for tier in ('public', 'dua'):
        for kind, year, name, pub, dua, _managed in prepared:
            frame = pub if tier == 'public' else dua
            frame = keep_valid(frame)
            # Dates only a few participants answered on (late or stray submissions)
            # would single them out, so those answers are blanked. Judged per file:
            # a date can be sparse in the scores but well filled in the items.
            frame = kanon.blank_dates(frame, kanon.sparse_dates(frame))
            frame = iso_dates(frame)
            if not set(frame.columns) - IDENTIFIERS or frame.empty:
                continue  # nothing but join keys, or no registry participants
            out_dir = os.path.join(release, tier, kind, year)
            os.makedirs(out_dir, exist_ok=True)
            pid_randomize.remap_pid(frame, pid_map).to_csv(
                os.path.join(out_dir, f'{name}.csv'), index=False)
            written.add((tier, f'{kind}/{year}/{name}.csv'))

    # Managed-access layer: withheld demographics, GPA and the linkage, written
    # outside the release tree so it is never uploaded with the deposit.
    managed_root = os.path.join(results_dir, 'managed_access')
    for kind, year, name, _pub, _dua, managed in prepared:
        managed = keep_valid(managed)
        if not set(managed.columns) - IDENTIFIERS or managed.empty:
            continue  # no withheld columns / no registry participants
        out_dir = os.path.join(managed_root, kind, year)
        os.makedirs(out_dir, exist_ok=True)
        pid_randomize.remap_pid(managed, pid_map).to_csv(
            os.path.join(out_dir, f'{name}.csv'), index=False)
        written.add(('vde', f'{kind}/{year}/{name}.csv'))
    gpa_rows = []
    for gitem, gdf in gpa_out:
        gdf = keep_valid(gdf)
        if gdf.empty:
            continue
        out_dir = os.path.join(managed_root, gitem['kind'], gitem['year'])
        os.makedirs(out_dir, exist_ok=True)
        pid_randomize.remap_pid(gdf, pid_map).to_csv(
            os.path.join(out_dir, f"{gitem['name']}.csv"), index=False)
        gsource = f"{gitem['kind']}/{gitem['year']}/{gitem['name']}.csv"
        written.add(('vde', gsource))
        gpa_rows.extend({'source': gsource, 'kind': gitem['kind'], 'phase': gitem['phase'],
                         'year': gitem['year'], 'column': c, 'tier': 'vde'}
                        for c in gdf.columns)
    if linkage is not None:
        os.makedirs(managed_root, exist_ok=True)
        # Codes left out above map to blank; a row with no released code is dropped.
        pid_randomize.remap_linkage(linkage, pid_map).dropna(how='all').to_excel(
            os.path.join(managed_root, 'UWEXP_pid_mapping.xlsx'), index=False)
    _write_managed_readme(managed_root)

    # The original->random crosswalk is a re-identification key: kept outside the
    # deposit and managed tree, never uploaded.
    pd.DataFrame({'original_pid': list(pid_map), 'random_pid': list(pid_map.values())}
                 ).to_csv(crosswalk_path, index=False)

    fields = ['source', 'kind', 'phase', 'year', 'column', 'tier']

    def write_manifest(path, rows):
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, '') for k in fields})

    write_manifest(os.path.join(release, 'manifest.csv'), manifest)
    write_manifest(os.path.join(release, 'manifest_released.csv'),
                   released_rows(manifest, written) + gpa_rows)

    # De-identification artefacts: sample-composition table and k-anonymity report.
    composition.write(results_dir, crosswalk, prefixes, phases=phases)
    kanon.write(release, results_dir)
    return release


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    # Processed-survey tree; defaults to <package>/../results. Set UWEXP_RESULTS
    # to point at a checkout somewhere else.
    results = os.environ.get('UWEXP_RESULTS', os.path.join(os.path.dirname(here), 'results'))
    cw = load_crosswalk(os.path.join(here, 'variable_tier.csv'))
    pf = load_prefixes(os.path.join(here, 'measure_prefix_tier.csv'))
    out = run(results, cw, prefixes=pf)
    print(f'wrote split release under {out}')
