import pandas as pd

from release_split import kanon


def test_k_stats_counts_distinct_participants():
    # PID 1 appears on many rows sharing one date; it is one participant.
    df = pd.DataFrame({'PID': [1, 1, 1, 2, 3],
                       'date': ['d1', 'd1', 'd1', 'd1', 'd2']})
    n, kmin, nbelow, pct = kanon.k_stats(df, ['date'], threshold=5)
    # date d1 has participants {1,2} (=2), d2 has {3} (=1)
    assert n == 3
    assert kmin == 1
    assert nbelow == 3  # all 3 participants fall in classes < 5


def test_k_stats_falls_back_to_rows_without_pid():
    df = pd.DataFrame({'g': [1, 1, 1, 2]})
    n, kmin, nbelow, pct = kanon.k_stats(df, ['g'], threshold=3)
    assert n == 4 and kmin == 1 and nbelow == 1  # group 2 has 1 row


def test_k_stats_no_qi_columns():
    df = pd.DataFrame({'PID': [1, 2]})
    assert kanon.k_stats(df, ['nonexistent'], threshold=5) == (0, None, None, None)


def test_public_rows_flags_pass(tmp_path):
    release = tmp_path / 'release'
    d = release / 'public' / 'item-level' / '2020'
    d.mkdir(parents=True)
    # 20 participants all sharing one date -> k = 20 >= 11
    pd.DataFrame({'PID': range(20), 'date': ['d'] * 20,
                  'score': range(20)}).to_csv(d / 'morning.csv', index=False)
    rows = kanon.public_rows(str(release), threshold=11)
    assert len(rows) == 1
    assert rows[0]['k_min'] == 20 and rows[0]['passes'] == 1


def test_public_rows_skips_files_without_date(tmp_path):
    release = tmp_path / 'release'
    d = release / 'public' / 'composite' / '2020'
    d.mkdir(parents=True)
    pd.DataFrame({'PID': range(5), 'score': range(5)}).to_csv(
        d / 'prepost.csv', index=False)
    assert kanon.public_rows(str(release)) == []


def _padded(n_full=12):
    """Every PID has a row on every date; only PID 0 answered on d2."""
    rows = [{'PID': p, 'date': d, 'day': 1, 'week': 1, 'wk': 1,
             'score': 1.0 if d == 'd1' or p == 0 else None}
            for p in range(n_full) for d in ('d1', 'd2', 'd3')]
    df = pd.DataFrame(rows)
    df.loc[df['date'] == 'd3', 'score'] = None
    return df


def test_public_rows_ignores_blank_padding(tmp_path):
    release = tmp_path / 'release'
    d = release / 'public' / 'item-level' / '2020'
    d.mkdir(parents=True)
    _padded().to_csv(d / 'ema.csv', index=False)
    row = kanon.public_rows(str(release), threshold=11)[0]
    assert row['k_min'] == 1 and row['passes'] == 0


def test_sparse_dates_skips_empty_and_full_dates():
    assert kanon.sparse_dates(_padded(), threshold=11) == {'d2'}


def test_blank_dates_keeps_rows_and_other_dates():
    df = _padded()
    out = kanon.blank_dates(df, {'d2'})
    assert len(out) == len(df)
    assert out.loc[out['date'] == 'd2', 'score'].isna().all()
    assert out.loc[out['date'] == 'd1', 'score'].equals(df.loc[df['date'] == 'd1', 'score'])
    assert out[['PID', 'date', 'day', 'week', 'wk']].equals(
        df[['PID', 'date', 'day', 'week', 'wk']])
    assert df.loc[(df['date'] == 'd2') & (df['PID'] == 0), 'score'].notna().all()
