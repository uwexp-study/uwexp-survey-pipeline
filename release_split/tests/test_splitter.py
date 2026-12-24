import pandas as pd
import pytest
from release_split.splitter import split_frame, UnclassifiedColumnError

CROSSWALK = {'feel_anxious': 'public', 'ACE_1': 'dua', 'gender_text': 'dua',
             'age': 'managed'}


def _df():
    return pd.DataFrame({
        'PID': [1, 2],
        'feel_anxious_morning': [3, 4],
        'ACE_1': ['x', 'y'],
        'gender_text': ['a', 'b'],
        'age': [19, 20],
    })


def test_public_frame_has_public_cols_plus_id():
    pub, dua, managed, _ = split_frame(_df(), CROSSWALK, source='t.csv')
    assert list(pub.columns) == ['PID', 'feel_anxious_morning']


def test_dua_frame_has_dua_cols_plus_id():
    pub, dua, managed, _ = split_frame(_df(), CROSSWALK, source='t.csv')
    # gender_text is free-text -> dropped, so it is not in the DUA frame
    assert list(dua.columns) == ['PID', 'ACE_1']


def test_managed_frame_has_managed_cols_plus_id():
    pub, dua, managed, _ = split_frame(_df(), CROSSWALK, source='t.csv')
    assert list(managed.columns) == ['PID', 'age']


def test_managed_column_never_reaches_deposit():
    pub, dua, managed, _ = split_frame(_df(), CROSSWALK, source='t.csv')
    assert 'age' not in pub.columns and 'age' not in dua.columns


def test_no_managed_frame_when_no_managed_columns():
    df = pd.DataFrame({'PID': [1], 'feel_anxious': [3]})
    pub, dua, managed, _ = split_frame(df, {'feel_anxious': 'public'}, source='t.csv')
    assert list(managed.columns) == []


def test_no_dua_column_leaks_into_public():
    pub, dua, managed, _ = split_frame(_df(), CROSSWALK, source='t.csv')
    assert 'ACE_1' not in pub.columns
    assert 'gender_text' not in pub.columns


def test_manifest_records_every_column():
    _, _, _, manifest = split_frame(_df(), CROSSWALK, source='t.csv')
    cols = {m['column']: m['tier'] for m in manifest}
    assert cols['feel_anxious_morning'] == 'public'
    assert cols['ACE_1'] == 'dua'
    assert cols['age'] == 'managed'
    assert cols['PID'] == 'both'


def test_unclassified_column_dropped_not_leaked():
    df = _df().assign(mystery=[1, 2])
    pub, dua, managed, manifest = split_frame(df, CROSSWALK, source='t.csv')
    # unresolved column appears in no frame...
    assert 'mystery' not in pub.columns
    assert 'mystery' not in dua.columns
    assert 'mystery' not in managed.columns
    # ...but is recorded as a drop in the manifest (auditable, not silent)
    drops = {m['column'] for m in manifest if m['tier'] == 'drop'}
    assert 'mystery' in drops


def test_strict_mode_still_aborts():
    df = _df().assign(mystery=[1, 2])
    with pytest.raises(UnclassifiedColumnError) as exc:
        split_frame(df, CROSSWALK, source='t.csv', strict=True)
    assert 'mystery' in str(exc.value)


def test_prefix_fallback_resolves_derived():
    df = _df().assign(feel_happy_morning=[1, 2])  # not in crosswalk
    prefixes = [('feel_', 'public')]
    pub, dua, managed, _ = split_frame(df, CROSSWALK, source='t.csv', prefixes=prefixes)
    assert 'feel_happy_morning' in pub.columns
