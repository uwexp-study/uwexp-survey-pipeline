import numpy as np
import pandas as pd

from release_split import composition


def test_2019_sex_shifted_to_one_two():
    df = pd.DataFrame({'sex': [0, 1, 0, 1]})
    fixed = composition.apply_quality_fixes(df, 'II')
    assert set(fixed['sex'].dropna()) == {1, 2}


def test_other_phase_sex_untouched():
    df = pd.DataFrame({'sex': [1, 2, 1, 2]})
    fixed = composition.apply_quality_fixes(df, 'III')
    assert set(fixed['sex']) == {1, 2}


def test_binary_indicator_reported_as_endorsed_over_cohort():
    # checkbox style: 1 if endorsed, blank otherwise; denominator is the cohort
    s = pd.Series([1, 1, np.nan, np.nan, np.nan])
    (cat, n, denom), = list(composition._rows_for(s, cohort_n=5))
    assert cat == 'endorsed' and n == 2 and denom == 5


def test_categorical_reported_per_code_over_valid():
    s = pd.Series([1, 1, 2, 3, np.nan])
    rows = list(composition._rows_for(s, cohort_n=5))
    cats = {c: (n, d) for c, n, d in rows}
    assert cats[1] == (2, 4) and cats[2] == (1, 4) and cats[3] == (1, 4)


def test_build_rows_suppresses_small_cells(tmp_path):
    demo = tmp_path / 'prepost' / 'UW-phaseI'
    demo.mkdir(parents=True)
    # one rare gender code (n=2 < 5); the next smallest is hidden with it
    pd.DataFrame({'PID': list(range(1, 19)),
                  'gender': [1] * 10 + [2] * 2 + [3] * 6}).to_csv(
        demo / 'UWEXP-demo-phaseI_prepped.csv', index=False)
    rows = composition.build_rows(str(tmp_path), {'gender': 'managed'},
                                  [('gender', 'managed')], phases=('I',),
                                  suppress_lt=5)
    by_cat = {r['category']: r for r in rows}
    assert by_cat[1]['n'] == 10 and by_cat[1]['suppressed'] == 0
    assert by_cat[2]['n'] == '' and by_cat[2]['suppressed'] == 1
    assert by_cat[3]['n'] == '' and by_cat[3]['suppressed'] == 1


def test_write_produces_expected_columns(tmp_path):
    # a tiny synthetic results tree with one demo file
    demo = tmp_path / 'prepost' / 'UW-phaseI'
    demo.mkdir(parents=True)
    pd.DataFrame({'PID': [1, 2, 3, 4, 5, 6],
                  'gender': [1, 1, 2, 2, 2, 1],
                  'orientation': [1, 1, 2, 2, 3, 3]}).to_csv(
        demo / 'UWEXP-demo-phaseI_prepped.csv', index=False)
    crosswalk = {'gender': 'managed', 'orientation': 'managed'}
    prefixes = [('gender', 'managed'), ('orientation', 'managed')]
    out = composition.write(str(tmp_path), crosswalk, prefixes,
                            phases=('I',), suppress_lt=5)
    got = pd.read_csv(out)
    assert list(got.columns) == ['cohort_year', 'phase', 'variable', 'category',
                                 'n', 'pct', 'suppressed']
    assert set(got['variable']) == {'gender', 'orientation'}


def test_lone_small_cell_cannot_be_recovered_by_subtraction():
    # 100 total is public through the percentages, so hiding only the 3 is not enough
    assert composition._suppressed([60, 37, 3], 5) == {1, 2}


def test_hidden_cells_must_reach_the_threshold_together():
    # 1 + 1 hidden out of a known total would reveal both
    assert composition._suppressed([50, 10, 1, 1], 5) == {1, 2, 3}


def test_no_small_cells_means_nothing_hidden():
    assert composition._suppressed([50, 10, 5], 5) == set()


def test_typed_answers_never_become_categories():
    s = pd.Series(['1', '2', '2', 'Older Sister', 'my roommate ', np.nan])
    rows = list(composition._rows_for(s, cohort_n=6))
    assert {c: n for c, n, _ in rows} == {'1': 1, '2': 2, composition.TYPED: 2}


def test_questions_answered_by_typing_are_left_out():
    df = pd.DataFrame({'gender': [1], 'workstart': ['01/01/2019'],
                       'workend': ['02/01/2019'], 'drs_services': ['extra time']})
    assert composition.demographic_columns(
        df, {c: 'managed' for c in df.columns}, []) == ['gender']


def test_income_zero_treated_as_missing():
    df = pd.DataFrame({'income': [0, 0, 1, 2, 7]})
    fixed = composition.apply_quality_fixes(df, 'IV')
    assert fixed['income'].isna().sum() == 2
    assert set(fixed['income'].dropna()) == {1, 2, 7}
