from pathlib import Path
import pandas as pd
import pytest
from release_split.run_split import discover_inputs, load_crosswalk, run
from release_split.splitter import UnclassifiedColumnError


def _touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('PID\n1\n')


def test_discover_classifies_all_release_classes(tmp_path):
    results = tmp_path / 'results'
    # individual item-level
    _touch(results / 'prepost' / 'UW-phaseVI' / 'UWEXP-pre-phaseVI_prepped.csv')
    _touch(results / 'emas' / 'UW-phaseVI' / 'morning-phaseVI_prepped.csv')
    # aggregated EMA + merged person-level (outer)
    _touch(results / 'emas' / 'UW-phaseVI' / 'aggregated-ema-phaseVI.csv')
    _touch(results / 'prepost' / 'UWEXP-phaseVI_merged.csv')
    # excluded: composite _agg, inner merge, intermediates
    _touch(results / 'prepost' / 'UW-phaseVI' / 'UWEXP-pre-phaseVI_agg.csv')
    _touch(results / 'prepost' / 'UWEXP-phaseVI_merged_inner.csv')
    _touch(results / 'emas' / 'UW-phaseVI' / 'morning-phaseVI_cleaned.csv')

    inputs = discover_inputs(str(results), phases=['VI'])
    rel = {(i['kind'], i['year'], i['name']) for i in inputs}
    assert ('item-level', '2023', 'pre') in rel
    assert ('item-level', '2023', 'morning') in rel
    # aggregated EMA and prepost merge both live under the 'composite' kind
    assert ('composite', '2023', 'ema') in rel
    assert ('composite', '2023', 'prepost') in rel
    # the old kind names are gone; inner merge excluded
    assert not any(i['kind'] in ('individual', 'combined') for i in inputs)
    assert all('_merged_inner' not in Path(i['path']).name for i in inputs)


def test_merged_outer_not_inner_or_special(tmp_path):
    results = tmp_path / 'results'
    _touch(results / 'prepost' / 'UWEXP-phaseIII_merged.csv')
    _touch(results / 'prepost' / 'UWEXP-phaseIII_merged_inner.csv')
    _touch(results / 'prepost' / 'UWEXP-phaseIII_special_merged.csv')
    _touch(results / 'prepost' / 'UWEXP-phaseIII-parical_merged.csv')
    inputs = discover_inputs(str(results), phases=['III'])
    merged = [i for i in inputs if i['name'] == 'prepost']
    assert len(merged) == 1
    assert Path(merged[0]['path']).name == 'UWEXP-phaseIII_merged.csv'


def test_intermediates_excluded(tmp_path):
    results = tmp_path / 'results'
    _touch(results / 'emas' / 'UW-phaseVI' / 'morning-phaseVI_cleaned.csv')
    _touch(results / 'prepost' / 'UW-phaseVI' / 'UWEXP-pre-phaseVI_unfinished.csv')
    inputs = discover_inputs(str(results), phases=['VI'])
    names = {Path(i['path']).name for i in inputs}
    assert all('_cleaned' not in n and '_unfinished' not in n for n in names)


def test_phaseI_pre1_included(tmp_path):
    results = tmp_path / 'results'
    _touch(results / 'prepost' / 'UW-phaseI' / 'UWEXP-pre1-phaseI_prepped.csv')
    inputs = discover_inputs(str(results), phases=['I'])
    names = {Path(i['path']).name for i in inputs}
    assert 'UWEXP-pre1-phaseI_prepped.csv' in names


def test_load_crosswalk_reads_tier_map(tmp_path):
    cw = tmp_path / 'variable_tier.csv'
    cw.write_text('variable_name,measure,is_free_text,tier,notes\n'
                  'feel_anxious,PANAS,False,public,\n'
                  'unfair_other,Unfair,False,dua,\n'
                  'blank_row,X,False,,\n')
    m = load_crosswalk(str(cw))
    assert m == {'feel_anxious': 'public', 'unfair_other': 'dua'}


def test_run_writes_year_grouped_trees_and_manifest(tmp_path):
    results = tmp_path / 'results'
    d = results / 'emas' / 'UW-phaseVI'
    d.mkdir(parents=True)
    pd.DataFrame({'PID': [1], 'feel_anxious': [3], 'ACE_1': ['x']}).to_csv(
        d / 'aggregated-ema-phaseVI.csv', index=False)
    crosswalk = {'feel_anxious': 'public', 'ACE_1': 'dua'}

    run(str(results), crosswalk, phases=['VI'])

    # feel_anxious and ACE_1 are EMA items, so they land in item-level/ema.csv
    pub = pd.read_csv(results / 'release' / 'public' / 'item-level' / '2023' / 'ema.csv')
    dua = pd.read_csv(results / 'release' / 'dua' / 'item-level' / '2023' / 'ema.csv')
    assert list(pub.columns) == ['PID', 'feel_anxious']
    assert 'ACE_1' not in pub.columns
    assert list(dua.columns) == ['PID', 'ACE_1']
    assert (results / 'release' / 'manifest.csv').exists()


def test_aggregated_ema_splits_into_composite_and_item_level(tmp_path):
    """The aggregated EMA is split by column: composite scores (e.g. positive_affect,
    with an aggregation suffix) go to composite/ema.csv; raw item aggregates (e.g.
    feel_anxious) go to item-level/ema.csv."""
    results = tmp_path / 'results'
    d = results / 'emas' / 'UW-phaseVI'
    d.mkdir(parents=True)
    pd.DataFrame({'PID': [1], 'positive_affect_morning': [3.0],
                  'feel_anxious_morning': [2]}).to_csv(
        d / 'aggregated-ema-phaseVI.csv', index=False)
    run(str(results), {'positive_affect_morning': 'public',
                       'feel_anxious_morning': 'public'}, phases=['VI'])
    comp = pd.read_csv(results / 'release' / 'public' / 'composite' / '2023' / 'ema.csv')
    item = pd.read_csv(results / 'release' / 'public' / 'item-level' / '2023' / 'ema.csv')
    assert list(comp.columns) == ['PID', 'positive_affect_morning']
    assert list(item.columns) == ['PID', 'feel_anxious_morning']


def test_run_writes_merged_grouped_by_year(tmp_path):
    results = tmp_path / 'results'
    (results / 'prepost').mkdir(parents=True)
    pd.DataFrame({'PID': [1], 'BDI2_post': [12]}).to_csv(
        results / 'prepost' / 'UWEXP-phaseI_merged.csv', index=False)
    run(str(results), {'BDI2': 'public'}, phases=['I'])
    pub = pd.read_csv(results / 'release' / 'public' / 'composite' / '2018' / 'prepost.csv')
    assert 'BDI2_post' in pub.columns  # composite kept; merge suffix stripped to base tier


def test_composite_prepost_is_composite_only(tmp_path):
    """The composite prepost file keeps composites; item-level columns are dropped
    there (they remain in the item-level files)."""
    results = tmp_path / 'results'
    (results / 'prepost').mkdir(parents=True)
    # a composite (BDI2) and an item (BDI2_sadness) in the merged prepost file
    pd.DataFrame({'PID': [1], 'BDI2_post': [12], 'BDI2_sadness_post': [2]}).to_csv(
        results / 'prepost' / 'UWEXP-phaseI_merged.csv', index=False)
    run(str(results), {'BDI2': 'public', 'BDI2_sadness': 'public'}, phases=['I'])
    pub = pd.read_csv(results / 'release' / 'public' / 'composite' / '2018' / 'prepost.csv')
    assert 'BDI2_post' in pub.columns              # composite kept
    assert 'BDI2_sadness_post' not in pub.columns  # item dropped from composite prepost


def test_item_level_prepost_keeps_only_noncomposite_measures(tmp_path):
    """An item-level pre file drops composite scores (they ship from composite/
    prepost.csv) and composite-scale items, keeping only measures with no
    composite. A file left with just PID is not written."""
    results = tmp_path / 'results'
    d = results / 'prepost' / 'UW-phaseVI'
    d.mkdir(parents=True)
    # BDI2 composite + a BDI2 item (both withheld from item-level) and an SF12
    # item + a COVID19 item (kept, they have no composite)
    pd.DataFrame({'PID': [1], 'BDI2': [12], 'BDI2_sadness': [2],
                  'SF12_general': [3], 'COVID19_credits': [1]}).to_csv(
        d / 'UWEXP-pre-phaseVI_prepped.csv', index=False)
    run(str(results), {'BDI2': 'public', 'BDI2_sadness': 'public',
                       'SF12_general': 'public', 'COVID19_credits': 'dua'},
        phases=['VI'])
    pub = pd.read_csv(results / 'release' / 'public' / 'item-level' / '2023' / 'pre.csv')
    assert list(pub.columns) == ['PID', 'SF12_general']  # composite + its item gone
    dua = pd.read_csv(results / 'release' / 'dua' / 'item-level' / '2023' / 'pre.csv')
    assert list(dua.columns) == ['PID', 'COVID19_credits']
    # BDI2 item is logged as dropped; the composite is not (it ships from prepost)
    manifest = pd.read_csv(results / 'release' / 'manifest.csv')
    src = manifest[manifest.source == 'item-level/2023/pre.csv']
    assert 'BDI2_sadness' in set(src.loc[src.tier == 'drop', 'column'])
    assert 'BDI2' not in set(src.column)


def test_run_drops_unclassified_and_logs_it(tmp_path):
    results = tmp_path / 'results'
    d = results / 'emas' / 'UW-phaseVI'
    d.mkdir(parents=True)
    pd.DataFrame({'PID': [1], 'feel_anxious': [3], 'mystery': [9]}).to_csv(
        d / 'aggregated-ema-phaseVI.csv', index=False)

    run(str(results), {'feel_anxious': 'public'}, phases=['VI'])

    pub = pd.read_csv(results / 'release' / 'public' / 'item-level' / '2023' / 'ema.csv')
    assert 'mystery' not in pub.columns
    manifest = pd.read_csv(results / 'release' / 'manifest.csv')
    dropped = set(manifest.loc[manifest.tier == 'drop', 'column'])
    assert 'mystery' in dropped


def test_prefix_fallback_threads_through_run(tmp_path):
    results = tmp_path / 'results'
    d = results / 'emas' / 'UW-phaseVI'
    d.mkdir(parents=True)
    pd.DataFrame({'PID': [1], 'ACE_child': [1]}).to_csv(
        d / 'aggregated-ema-phaseVI.csv', index=False)

    run(str(results), {}, phases=['VI'], prefixes=[('ACE_', 'dua')])

    dua = pd.read_csv(results / 'release' / 'dua' / 'item-level' / '2023' / 'ema.csv')
    assert 'ACE_child' in dua.columns


def test_managed_columns_go_to_managed_tree_not_deposit(tmp_path):
    results = tmp_path / 'results'
    d = results / 'emas' / 'UW-phaseVI'
    d.mkdir(parents=True)
    pd.DataFrame({'PID': [1], 'feel_anxious': [3], 'age': [19]}).to_csv(
        d / 'aggregated-ema-phaseVI.csv', index=False)

    run(str(results), {'feel_anxious': 'public', 'age': 'managed'}, phases=['VI'])

    pub = pd.read_csv(results / 'release' / 'public' / 'item-level' / '2023' / 'ema.csv')
    assert 'age' not in pub.columns
    managed = pd.read_csv(results / 'managed_access' / 'item-level' / '2023' / 'ema.csv')
    assert 'age' in managed.columns and 'PID' in managed.columns
    # the managed tree is a sibling of release/, never inside it
    assert (results / 'managed_access').is_dir()
    assert not (results / 'release' / 'managed_access').exists()
    assert (results / 'managed_access' / 'README.md').exists()


def test_participants_absent_from_linkage_are_removed(tmp_path):
    """Only participants listed in the linkage registry (pid_mapping.csv) are
    released; data for any other PID is dropped from every file."""
    results = tmp_path / 'results'
    d = results / 'emas' / 'UW-phaseVI'
    d.mkdir(parents=True)
    pd.DataFrame({'PID': [1, 2, 999], 'feel_anxious': [3, 4, 5]}).to_csv(
        d / 'aggregated-ema-phaseVI.csv', index=False)
    # registry lists only 1 and 2; 999 is not enrolled
    pd.DataFrame({'PID VI': [1, 2]}).to_csv(results / 'pid_mapping.csv', index=False)

    run(str(results), {'feel_anxious': 'public'}, phases=['VI'])

    ema = pd.read_csv(results / 'release' / 'public' / 'item-level' / '2023' / 'ema.csv')
    assert len(ema) == 2  # PID 999's row dropped
    cw = pd.read_csv(results / 'pid_crosswalk_RETAINED.csv')
    assert set(cw['original_pid']) == {1, 2}  # 999 never assigned a code


def test_pid_mapping_copied_into_managed_tree(tmp_path):
    results = tmp_path / 'results'
    d = results / 'emas' / 'UW-phaseVI'
    d.mkdir(parents=True)
    pd.DataFrame({'PID': [1], 'feel_anxious': [3]}).to_csv(
        d / 'aggregated-ema-phaseVI.csv', index=False)
    pd.DataFrame({'PID_2018': [1], 'PID_2023': [2]}).to_csv(
        results / 'pid_mapping.csv', index=False)

    run(str(results), {'feel_anxious': 'public'}, phases=['VI'])
    assert (results / 'managed_access' / 'UWEXP_pid_mapping.xlsx').exists()


def test_released_manifest_follows_written_files_and_lists_vde(tmp_path):
    """manifest_released.csv lists only files that were written: a file left with
    nothing but PID in the deposited tiers gets no public/dua row, and columns
    held in the VDE (managed) tier are listed with tier 'vde'."""
    results = tmp_path / 'results'
    d = results / 'emas' / 'UW-phaseVI'
    d.mkdir(parents=True)
    pd.DataFrame({'PID': [1], 'feel_anxious': [3]}).to_csv(
        d / 'aggregated-ema-phaseVI.csv', index=False)
    s = results / 'prepost' / 'UW-phaseVI'
    s.mkdir(parents=True)
    # a demographic file whose only non-key column is VDE-held
    pd.DataFrame({'PID': [1], 'age': [19]}).to_csv(
        s / 'UWEXP-demo-phaseVI_prepped.csv', index=False)

    run(str(results), {'feel_anxious': 'public', 'age': 'managed'}, phases=['VI'])

    rel = pd.read_csv(results / 'release' / 'manifest_released.csv')
    written = {str(p.relative_to(results / 'release' / t)).replace('\\', '/')
               for t in ('public', 'dua')
               for p in (results / 'release' / t).rglob('*.csv')}
    deposited = rel[rel.tier.isin(['public', 'dua', 'both'])]
    assert set(deposited.source) <= written
    vde = rel[rel.tier == 'vde']
    assert ('age' in set(vde.column))
    assert set(vde.source) <= {str(p.relative_to(results / 'managed_access')).replace('\\', '/')
                               for p in (results / 'managed_access').rglob('*.csv')}


def test_iso_dates_rewrites_slash_dates_and_keeps_blanks():
    from release_split.run_split import iso_dates
    df = pd.DataFrame({'PID': [1, 2, 3], 'date': ['2018/01/11', None, '2023/03/19']})
    out = iso_dates(df)
    assert out['date'].tolist()[0] == '2018-01-11'
    assert pd.isna(out['date'].iloc[1])
    assert out['date'].iloc[2] == '2023-03-19'
    assert df['date'].iloc[0] == '2018/01/11'  # input untouched
    assert iso_dates(pd.DataFrame({'PID': [1]})).columns.tolist() == ['PID']


def test_stress_text_topics_is_dropped():
    from release_split.build_variable_tier import build_overrides
    rows = {r['variable_name']: r['tier'] for r in build_overrides([])}
    assert rows['stress_text_topics'] == 'drop'
