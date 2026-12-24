"""Safety invariants against the real generated release tree.

Skips if the release has not been generated yet (run release_split/run_split.py).
"""
import glob
import os
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
RESULTS = os.path.join(os.path.dirname(PKG), 'results')
RELEASE = os.path.join(RESULTS, 'release')
MANAGED = os.path.join(RESULTS, 'managed_access')

pytestmark = pytest.mark.skipif(
    not os.path.isdir(RELEASE), reason='run release_split/run_split.py first')


def _public_files():
    return glob.glob(f'{RELEASE}/public/**/*.csv', recursive=True)


def _deposited_files():
    """Every per-person file in either deposited tier (public and dua)."""
    return (glob.glob(f'{RELEASE}/public/**/*.csv', recursive=True)
            + glob.glob(f'{RELEASE}/dua/**/*.csv', recursive=True))


def _crosswalk():
    from release_split.run_split import load_crosswalk, load_prefixes
    cw = load_crosswalk(os.path.join(PKG, 'variable_tier.csv'))
    pf = load_prefixes(os.path.join(PKG, 'measure_prefix_tier.csv'))
    return cw, pf


def _dua_only_names():
    from release_split.run_split import load_crosswalk
    cw = load_crosswalk(os.path.join(PKG, 'variable_tier.csv'))
    return {k for k, v in cw.items() if v == 'dua'}


def test_no_public_file_contains_a_dua_only_column():
    """No public column may resolve (after suffix stripping) to a DUA base.

    Checks every derived/suffixed form, not just exact names, so e.g.
    'EDS_gender_special' is caught even though the bare 'EDS_gender' is DUA.
    """
    from release_split.tiers import strip_to_base
    dua_names = _dua_only_names()
    for path in _public_files():
        for col in pd.read_csv(path, nrows=0).columns:
            leaked = [f for f in strip_to_base(str(col)) if f in dua_names]
            assert not leaked, f'{path}: {col} resolves to DUA base {leaked}'


def test_no_public_file_contains_free_text():
    """Free-text is DUA by policy, except a reviewed allowlist of insensitive
    time/duration fields explicitly marked public in the crosswalk."""
    from release_split.run_split import load_crosswalk
    from release_split.tiers import strip_to_base
    cw = load_crosswalk(os.path.join(PKG, 'variable_tier.csv'))
    allow = {k for k, v in cw.items() if k.endswith('_text') and v == 'public'}
    for path in _public_files():
        for col in pd.read_csv(path, nrows=0).columns:
            text_form = next((f for f in strip_to_base(str(col)) if f.endswith('_text')), None)
            assert text_form is None or text_form in allow, \
                f'{path}: unexpected free-text column {col} in public'


# The only words the deposited data files may contain. Everything else is a number.
FIXED_LABELS = {'YES', 'NO', 'UNSURE', 'GOOD', 'POOR', 'NORMAL', 'MILD', 'MODERATE',
                'SEVERE'}


# The 2018 sleep diary asked for times as typed answers. They were read in full and
# are kept; they are checked for direct identifiers below instead.
TYPED_SLEEP = ('sleep_bed_time_text', 'sleep_asleep_time_text',
               'sleep_morning_wake_text', 'sleep_awakening_minutes_text')
IDENTIFIER_PATTERNS = (r'[\w.+-]+@[\w-]+',              # email
                       r'https?:|www\.',                 # web address
                       r'(^|\s)@\w',                     # social media handle
                       r'\d{3}\D{0,2}\d{3}\D?\d{4}',      # phone number
                       r'\d{6,}',                        # ID number
                       r'(?i)\b(my name|named|dr\.?|mr\.?|mrs\.?|ms\.?)\s')


def test_typed_sleep_times_hold_no_identifiers():
    hits = []
    for path in _deposited_files():
        df = pd.read_csv(path, low_memory=False, dtype=str)
        for col in [c for c in df.columns if c in TYPED_SLEEP]:
            values = df[col].dropna()
            for pattern in IDENTIFIER_PATTERNS:
                found = values[values.str.contains(pattern, regex=True)]
                hits += [(path, col, v) for v in found.unique()]
    assert not hits, hits[:5]


def test_deposited_values_are_numbers_or_fixed_labels():
    """Catches typed answers by content, whatever the column is called."""
    from release_split.tiers import IDENTIFIERS
    for path in _deposited_files():
        df = pd.read_csv(path, low_memory=False, dtype=str)
        for col in df.columns.difference(list(IDENTIFIERS) + list(TYPED_SLEEP)):
            values = df[col].dropna()
            words = values[pd.to_numeric(values, errors='coerce').isna()]
            typed = set(words.str.upper()) - FIXED_LABELS
            assert not typed, f'{path}: {col} holds typed answers'


def test_sample_composition_has_no_typed_answers():
    """Categories are codes or fixed labels, never a participant's own words."""
    from release_split import composition
    table = pd.read_csv(os.path.join(RELEASE, 'sample_composition.csv'), dtype=str)
    words = table.category[pd.to_numeric(table.category, errors='coerce').isna()]
    typed = set(words) - composition.LABELS - {'endorsed', composition.TYPED}
    assert not typed, f'{len(typed)} typed answers in sample_composition.csv'
    assert not set(table.variable) & composition.EXCLUDE


def test_released_manifest_matches_the_files():
    """manifest_released.csv lists exactly the columns that are in the files:
    public/dua rows match the deposited files, key ('both') rows point only at
    deposited files, and 'vde' rows match the VDE (managed_access) files."""
    keys = {'PID', 'date', 'day', 'week', 'wk'}
    m = pd.read_csv(os.path.join(RELEASE, 'manifest_released.csv'))
    listed = m[m['tier'].isin(['public', 'dua'])]
    listed = set(zip(listed['tier'], listed['source'], listed['column']))
    actual, sources = set(), set()
    for path in _deposited_files():
        tier, source = os.path.relpath(path, RELEASE).split(os.sep, 1)
        sources.add(source)
        for col in pd.read_csv(path, nrows=0).columns:
            if col not in keys:
                actual.add((tier, source, col))
    assert listed == actual
    assert set(m.loc[m['tier'] == 'both', 'source']) <= sources
    vde = m[m['tier'] == 'vde']
    vde = {(s, c) for s, c in zip(vde['source'], vde['column']) if c not in keys}
    held = set()
    for path in glob.glob(f'{MANAGED}/**/*.csv', recursive=True):
        source = os.path.relpath(path, MANAGED)
        for col in pd.read_csv(path, nrows=0).columns:
            if col not in keys:
                held.add((source, col))
    assert vde == held
    assert set(m['tier']) <= {'public', 'dua', 'both', 'vde'}


def test_rows_do_not_follow_enrollment_order():
    """Files are sorted by the random code, so row order says nothing."""
    for path in _deposited_files():
        cols = pd.read_csv(path, nrows=0).columns
        if 'PID' in cols:
            assert pd.read_csv(path, usecols=['PID'])['PID'].is_monotonic_increasing, path


def test_no_public_file_contains_known_pii():
    pii = {'phoneNumber', 'ID', 'timestamp', 'timezone', 'duration',
           'recorded_date', 'end_date', 'current_date', 'current_time'}
    for path in _public_files():
        cols = set(pd.read_csv(path, nrows=0).columns)
        leaked = cols & pii
        assert not leaked, f'{path} leaks PII/metadata: {leaked}'


def test_public_files_keep_pid_join_key():
    for path in _public_files():
        cols = pd.read_csv(path, nrows=0).columns
        assert 'PID' in cols, f'{path} missing PID join key'


# De-identification invariants: demographics, GPA and the cross-cohort linkage
# move to managed access and must not appear anywhere in the deposit.

def test_no_deposited_file_contains_a_managed_column():
    """No identifier/quasi-identifier (tier 'managed': demographics, GPA, linkage)
    survives in either deposited tier."""
    from release_split.tiers import resolve_tier, IDENTIFIERS
    cw, pf = _crosswalk()
    for path in _deposited_files():
        for col in pd.read_csv(path, nrows=0).columns:
            if col in IDENTIFIERS:
                continue
            tier = resolve_tier(str(col), cw, prefixes=pf)
            assert tier != 'managed', f'{path}: managed column {col} in deposit'


def test_no_gpa_files_in_deposit():
    hits = glob.glob(f'{RELEASE}/**/gpa*.csv', recursive=True)
    assert not hits, f'GPA must be managed-access only, found: {hits}'


def test_no_pid_mapping_in_deposit():
    hits = [p for p in glob.glob(f'{RELEASE}/**/*', recursive=True)
            if 'pid_mapping' in os.path.basename(p).lower()]
    assert not hits, f'cross-cohort linkage must be managed-access only: {hits}'


def test_pids_are_randomized_codes():
    """Every deposited PID is a random 16-char alphanumeric code, not an original
    sequential (numeric) ID."""
    import re
    code = re.compile(r'^[ABCDEFGHJKMNPQRSTUVWXYZ23456789]{16}$')
    for path in _deposited_files():
        if 'PID' not in pd.read_csv(path, nrows=0).columns:
            continue
        pids = pd.read_csv(path, usecols=['PID'], dtype=str)['PID'].dropna()
        bad = [p for p in pids.unique() if not code.match(p)]
        assert not bad, f'{path}: non-randomized PID present, e.g. {bad[:3]}'


def test_retained_pid_crosswalk_not_deposited():
    """The original->random PID crosswalk is a re-identification key and must not
    appear in the deposit or the managed tree."""
    hits = (glob.glob(f'{RELEASE}/**/pid_crosswalk*', recursive=True)
            + glob.glob(f'{MANAGED}/**/pid_crosswalk*', recursive=True))
    assert not hits, f'PID re-identification key must not be shipped: {hits}'


def test_sensitive_ema_free_text_not_in_deposit():
    """The sensitive EMA blocks are deposited at item level, but their free-text
    fields are never released."""
    from release_split.tiers import (SENSITIVE_EMA_PREFIXES, strip_to_base,
                                     _prefix_matches, IDENTIFIERS)
    for path in _deposited_files():
        for col in pd.read_csv(path, nrows=0).columns:
            if col in IDENTIFIERS:
                continue
            forms = strip_to_base(str(col))
            is_sensitive = any(_prefix_matches(f, p)
                               for f in forms for p in SENSITIVE_EMA_PREFIXES)
            if not is_sensitive:
                continue
            assert not any(f.endswith('_text') for f in forms), \
                f'{path}: sensitive-block free-text {col} in deposit'


def test_sensitive_ema_items_present_in_dua():
    """The sensitive EMA blocks (summary and granular) are in the DUA tier."""
    dua = glob.glob(f'{RELEASE}/dua/**/*.csv', recursive=True)
    present = set()
    for path in dua:
        present |= set(str(c) for c in pd.read_csv(path, nrows=0).columns)
    for expected in ('unfair', 'unfair_stress', 'unfair_where_class'):
        assert expected in present, f'expected sensitive-EMA field {expected} missing from DUA'


def test_public_tier_clears_k_anonymity_threshold():
    """The deidentification report shows every public file at k >= 11."""
    import csv
    report = os.path.join(RELEASE, 'deidentification_report.csv')
    assert os.path.exists(report), 'deidentification_report.csv not written'
    with open(report) as f:
        public = [r for r in csv.DictReader(f) if r['scope'] == 'public']
    assert public, 'no public-scope rows in the k-anonymity report'
    for r in public:
        assert r['passes'] == '1', f"public file {r['unit']} below k: {r['k_min']}"


def test_no_released_date_has_few_respondents():
    """In both tiers, every date with any answer has at least 11 respondents."""
    from release_split import kanon
    for tier in ('public', 'dua'):
        for path in glob.glob(os.path.join(RELEASE, tier, '*', '*', 'ema.csv')):
            df = pd.read_csv(path, low_memory=False)
            assert not kanon.sparse_dates(df), f'sparse response dates in {path}'


# Composite-only sensitive scales: the discrimination, trauma, substance-use,
# life-event and childhood-adversity scales ship their composite/summary only;
# their item-level responses are dropped. (foodSecurity has no composite, so its
# items stay in the DUA.)

COMPOSITE_ONLY_SCALES = ('PTSD', 'EDS', 'CEDH', 'MED', 'BYAACQ', 'CSU', 'MLE', 'ACE')


def test_sensitive_scale_items_not_in_deposit():
    """No item-level response for a composite-only sensitive scale appears anywhere
    in the deposit (public or DUA)."""
    from release_split.composite_scores import is_composite
    dep = set()
    for p in _deposited_files():
        dep |= set(str(c) for c in pd.read_csv(p, nrows=0).columns)
    for m in COMPOSITE_ONLY_SCALES:
        items = [c for c in dep if c.startswith(m + '_') and not is_composite(c)]
        assert not items, f'{m}: item-level columns leaked into deposit: {items[:5]}'
    # specific high-harm items must be gone
    for item in ('PTSD_memories', 'EDS_race', 'CEDH_job', 'MED_national',
                 'BYAACQ_hangover', 'ACE_insult', 'BDI2_suicidal'):
        assert not any(str(c).startswith(item) for c in dep), \
            f'{item} must not be released (composite-only)'


def test_sensitive_scale_summaries_present():
    """The composite/summary each sensitive scale ships instead is deposited,
    including the derived ACE score."""
    dep = set()
    for p in _deposited_files():
        dep |= set(str(c) for c in pd.read_csv(p, nrows=0).columns)
    for comp in ('EDS', 'CEDH', 'MED', 'PTSD', 'BYAACQ', 'CSU_smoking',
                 'CSU_marijuana', 'MLE_count', 'ACE'):
        assert any(str(c) == comp or str(c).startswith(comp + '_') for c in dep), \
            f'{comp} summary missing from deposit'


def test_codebook_by_request_demographics_not_in_deposit():
    """Demographic fields the codebook marks 'By Request' (Disability-services,
    second major, direct-to-college, employment hours/dates) must be managed, not
    deposited."""
    from release_split.tiers import resolve_tier
    cw, pf = _crosswalk()
    for name in ('drs_registered', 'second_major', 'second_major_yesno', 'DTC',
                 'workhours'):
        assert resolve_tier(name, cw, prefixes=pf) == 'managed', \
            f'{name} is a By-Request demographic; must resolve to managed'
    deposited = set()
    for path in _deposited_files():
        deposited |= set(str(c) for c in pd.read_csv(path, nrows=0).columns)
    leaked = [c for c in deposited
              if c.startswith(('drs_', 'second_major', 'DTC', 'workhours',
                               'workstart', 'workend'))]
    assert not leaked, f'By-Request demographics in deposit: {leaked}'


def test_typed_demographic_answers_are_in_no_tier():
    """Accommodation descriptions and exact job dates are not released, not even by
    request."""
    for path in _deposited_files() + glob.glob(f'{MANAGED}/**/*.csv', recursive=True):
        found = [c for c in pd.read_csv(path, nrows=0).columns
                 if str(c).startswith(('drs_services', 'workstart', 'workend'))]
        assert not found, f'{path}: {found}'


def test_substance_items_from_open_blocks_are_dua_only():
    """Alcohol, smoking and substance-use answers are never in the open files."""
    names = ('activity_alcohol', 'activity_smoking', 'strategy_substance')
    for path in _public_files():
        found = [c for c in pd.read_csv(path, nrows=0).columns
                 if str(c).startswith(names)]
        assert not found, f'{path}: {found}'
    dua = set()
    for path in glob.glob(f'{RELEASE}/dua/**/*.csv', recursive=True):
        dua |= set(str(c) for c in pd.read_csv(path, nrows=0).columns)
    for name in names:
        assert any(c.startswith(name) for c in dua), f'{name} missing from DUA files'


def test_scale_composites_present_in_deposit():
    """The composites we promised to keep are actually deposited."""
    pub, dua = set(), set()
    for p in glob.glob(f'{RELEASE}/public/**/*.csv', recursive=True):
        pub |= set(str(c) for c in pd.read_csv(p, nrows=0).columns)
    for p in glob.glob(f'{RELEASE}/dua/**/*.csv', recursive=True):
        dua |= set(str(c) for c in pd.read_csv(p, nrows=0).columns)
    from release_split.tiers import strip_to_base

    def has(cols, base):
        return any(strip_to_base(str(c))[-1] == base for c in cols)
    for comp in ('PTSD', 'EDS', 'CEDH', 'BDI2'):
        assert has(pub, comp), f'public composite {comp} missing'
    for comp in ('MED', 'BYAACQ', 'CSU_smoking', 'MLE_simple_bigT'):
        assert has(dua, comp), f'dua composite {comp} missing'


@pytest.mark.skipif(not os.path.isdir(MANAGED),
                    reason='run release_split/run_split.py first')
def test_managed_tree_holds_only_identifiers_and_is_separate():
    """managed_access/ carries only identifiers (demographics + GPA + linkage) and
    is not inside release/. Sensitive scale items are NOT here (they are in the DUA)."""
    assert not os.path.isdir(os.path.join(RELEASE, 'managed_access'))
    cols = set()
    for p in glob.glob(f'{MANAGED}/**/*.csv', recursive=True):
        cols |= set(str(c) for c in pd.read_csv(p, nrows=0).columns)
    # demographics are here
    assert {'age', 'gender'} & cols, 'demographics missing from managed tree'
    # sensitive scale items are NOT withheld anymore (they are DUA)
    assert not any(str(c).startswith(('PTSD_', 'MLE_', 'ACE_', 'EDS_', 'CEDH_'))
                   for c in cols), 'sensitive scale items should be DUA, not managed'
    # GPA and the linkage are here
    assert glob.glob(f'{MANAGED}/**/gpa*.csv', recursive=True), 'GPA missing'
    assert os.path.exists(os.path.join(MANAGED, 'UWEXP_pid_mapping.xlsx')), 'linkage missing'


def test_prepost_scales_composite_only_ema_item_level():
    """Composite scores live only in composite/prepost.csv; item-level pre/post
    files hold only measures with no composite (no composite score and no
    composite-scale item leaks in). Measures with no composite keep their items,
    and the EMA aggregation is the composite EMA product."""
    from release_split.composite_scores import (is_composite, _strip_merge_suffixes,
                                                MEASURES_WITH_COMPOSITE)
    from release_split.tiers import IDENTIFIERS

    def cols(pat):
        s = set()
        for f in glob.glob(pat, recursive=True):
            s |= set(str(c) for c in pd.read_csv(f, nrows=0).columns)
        return s

    # composite/prepost is composite-only
    prepost = cols(f'{RELEASE}/*/composite/*/prepost.csv')
    items = [c for c in prepost if c not in IDENTIFIERS and not is_composite(c)]
    assert not items, f'non-composite columns in composite/prepost.csv: {items[:10]}'

    # item-level pre/post files hold ONLY measures with no composite: no composite
    # score and no scale-with-composite item survives there
    pp = set()
    for name in ('demo', 'pre', 'post', 'pre1', 'special'):
        pp |= cols(f'{RELEASE}/*/item-level/*/{name}.csv')
    for c in pp:
        if c in IDENTIFIERS:
            continue
        assert not is_composite(c), \
            f'composite score {c} should ship from composite/prepost.csv, not an item-level file'
        measure = _strip_merge_suffixes(str(c)).split('_')[0]
        assert measure not in MEASURES_WITH_COMPOSITE, \
            f'scale item {c} not withheld from a composite-only pre/post file'

    # measures with no composite still keep their items
    assert any(c.startswith(('SF12_', 'SMuse_')) for c in pp), \
        'no-composite measure items should remain in the item-level pre/post files'

    # EMA is split the same way: composite scores vs raw items (codebook EMA col F).
    from release_split.ema_composites import is_ema_composite
    # composite/ema.csv holds only EMA composite scores
    for c in cols(f'{RELEASE}/*/composite/*/ema.csv'):
        assert c in IDENTIFIERS or is_ema_composite(c), \
            f'non-composite column {c} in composite/ema.csv'
    # item-level/ema.csv and the per-prompt EMA files hold no composite score
    ema_items = cols(f'{RELEASE}/*/item-level/*/ema.csv')
    for c in ema_items:
        assert c in IDENTIFIERS or not is_ema_composite(c), \
            f'composite score {c} in item-level/ema.csv'
    assert any(c not in IDENTIFIERS for c in ema_items), \
        'item-level/ema.csv should carry the item-level aggregates'
    for name in ('morning', 'evening', 'weekly', 'sun', 'wed'):
        for c in cols(f'{RELEASE}/*/item-level/*/{name}.csv'):
            assert c in IDENTIFIERS or not is_ema_composite(c), \
                f'composite score {c} left in per-prompt item-level file {name}.csv'


def _released(pattern):
    return [(f, pd.read_csv(f, low_memory=False))
            for f in glob.glob(f'{RELEASE}/{pattern}', recursive=True)]


def test_released_scores_stay_inside_their_scale_range():
    """A score outside its scale's range means an item was coded or summed wrongly
    (2018 pre PSQI items were once 1-4 instead of 0-3, and 2019 PSS-4 was doubled)."""
    from release_split.composite_scores import _strip_merge_suffixes
    from release_split.ema_composites import _strip_agg
    limits = {'PSQI': (0, 21), 'PSQI_duration': (0, 3), 'PSQI_disturbance': (0, 3),
              'PSQI_latency': (0, 3), 'PSQI_daytime_dysfunction': (0, 3),
              'PSQI_efficiency': (0, 3), 'PSQI_quality': (0, 3), 'PSQI_medication': (0, 3),
              'BDI2': (0, 63), 'PSS_10items': (0, 40), 'PSS_14items': (0, 56),
              'pss4': (0, 16), 'phq4': (0, 12), 'phq4_anxiety': (0, 6),
              'phq4_depression': (0, 6), 'maas': (0, 6),
              'CSU_smoking': (0, 1), 'CSU_marijuana': (0, 1), 'TM_study_time': (1, 5),
              'TM_assignments': (1, 5), 'TM_good_skills': (1, 5)}
    bad, seen = [], set()
    for path, df in _released('*/*/*/*.csv'):
        for col in df.columns:
            base = next((b for b in (_strip_merge_suffixes(col), _strip_agg(col))
                         if b in limits), None)
            vals = pd.to_numeric(df[col], errors='coerce').dropna() if base else []
            if len(vals):
                seen.add(base)
                lo, hi = limits[base]
                if vals.min() < lo or vals.max() > hi:
                    bad.append((path, col, vals.min(), vals.max()))
    assert not bad, bad
    assert seen == set(limits), f'never checked: {set(limits) - seen}'


def test_weekly_file_is_sunday_plus_wednesday():
    """The combined weekly file holds each Sunday/Wednesday response exactly once."""
    for tier in ('public', 'dua'):
        for year in ('2019', '2020', '2021', '2022', '2023'):
            n = {s: len(pd.read_csv(f'{RELEASE}/{tier}/item-level/{year}/{s}.csv', usecols=['PID']))
                 for s in ('sun', 'wed', 'weekly')}
            assert n['weekly'] == n['sun'] + n['wed'], (tier, year, n)


def test_promised_modules_have_data():
    """Winter 2018 scores are released."""
    d = pd.read_csv(f'{RELEASE}/public/composite/2018/prepost.csv')
    for c in ('PSQI_pre1', 'CESD_20items_pre1', 'STAIS_pre1', 'UCLA_20items_pre1'):
        assert d[c].notna().sum() > 150, c


def test_covid_exposure_not_in_deposit():
    """The COVID-19 exposure module (CE_*) is not released in any tier."""
    for path, df in _released('*/*/*/*.csv'):
        assert not [c for c in df.columns if c.startswith('CE_')], path


def test_maas_state_points_the_same_way_every_year():
    """Higher state mindfulness goes with less stress (2023 items were once unreversed)."""
    for year in ('2019', '2020', '2021', '2022', '2023'):
        d = pd.read_csv(f'{RELEASE}/public/composite/{year}/ema.csv', low_memory=False)
        m = d.groupby('PID')[['maas', 'pss4']].mean()
        assert m['maas'].corr(m['pss4']) < -0.2, year


def _all_tier_files():
    """Every per-person file in any tier: public, dua and managed access."""
    return (_deposited_files()
            + glob.glob(f'{MANAGED}/**/*.csv', recursive=True))


def test_every_released_code_has_an_answer():
    """A code made only of blank rows (the EMA date grid) is not a participant."""
    keys = {'PID', 'date', 'day', 'week', 'wk'}
    seen, answered = {}, {}
    for path in _all_tier_files():
        df = pd.read_csv(path, low_memory=False)
        if 'PID' not in df.columns:
            continue
        year = os.path.basename(os.path.dirname(path))
        values = df.drop(columns=[c for c in df.columns if c in keys])
        seen.setdefault(year, set()).update(df['PID'].dropna())
        if values.shape[1]:
            answered.setdefault(year, set()).update(
                df.loc[values.notna().any(axis=1), 'PID'].dropna())
    for year, codes in seen.items():
        empty = codes - answered.get(year, set())
        assert not empty, f'{year}: {len(empty)} codes have no answer in any file'


def test_linkage_lists_each_code_once_and_only_released_codes():
    path = os.path.join(MANAGED, 'UWEXP_pid_mapping.xlsx')
    if not os.path.exists(path):
        pytest.skip('no linkage file')
    link = pd.read_excel(path)
    released = set()
    for p in _all_tier_files():
        df = pd.read_csv(p, usecols=lambda c: c == 'PID')
        if 'PID' in df.columns:
            released |= set(df['PID'].dropna())
    for col in link.columns:
        codes = link[col].dropna()
        assert not codes.duplicated().any(), f'{col}: a code appears in two rows'
        assert set(codes) <= released, f'{col}: linkage lists codes with no data'
    assert not link.isna().all(axis=1).any(), 'linkage has an empty row'


def test_removed_items_absent_from_every_tier():
    """Accessibility barriers, strategy_social_media and disrespect_covid are
    released nowhere: not in public, DUA, VDE, nor the released manifest."""
    from release_split.tiers import is_removed
    paths = glob.glob(f'{RELEASE}/public/**/*.csv', recursive=True)
    paths += glob.glob(f'{RELEASE}/dua/**/*.csv', recursive=True)
    paths += glob.glob(os.path.join(RESULTS, 'managed_access', '**', '*.csv'), recursive=True)
    assert paths
    bad = []
    for path in paths:
        for c in pd.read_csv(path, nrows=0).columns:
            if is_removed(str(c)):
                bad.append((os.path.relpath(path, RELEASE), c))
    assert not bad, bad[:10]
    man = pd.read_csv(f'{RELEASE}/manifest_released.csv', dtype=str)
    col = 'column' if 'column' in man.columns else man.columns[0]
    assert not man[col].map(is_removed).any()


def test_income_and_financial_aid_enclave_only():
    """Household income and financial-aid receipt are held only in the enclave (VDE)
    tier, never in the open or DUA files."""
    from release_split.tiers import strip_to_base
    bad = []
    for base in (f'{RELEASE}/public', f'{RELEASE}/dua'):
        for path in glob.glob(f'{base}/**/*.csv', recursive=True):
            for c in pd.read_csv(path, nrows=0).columns:
                if {'income', 'financial_aid'} & set(strip_to_base(str(c))):
                    bad.append((path, c))
    assert not bad, bad[:5]
