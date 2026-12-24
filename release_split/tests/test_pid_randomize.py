import re

import pandas as pd

from release_split.pid_randomize import (build_pid_map, load_crosswalk, remap_linkage,
                                         remap_pid)

_CODE_RE = re.compile(r'^[ABCDEFGHJKMNPQRSTUVWXYZ23456789]{16}$')


def test_map_is_unique_and_16_char_alnum():
    m = build_pid_map([1, 2, 3, 300, 301])
    assert len(set(m.values())) == 5
    assert all(_CODE_RE.match(v) for v in m.values())


def test_map_cannot_be_regenerated_from_the_code():
    # the code is public, so two fresh runs must not agree on anything
    a, b = build_pid_map(range(1, 51)), build_pid_map(range(1, 51))
    assert not set(a.values()) & set(b.values())


def test_rerun_reuses_the_retained_crosswalk(tmp_path):
    first = build_pid_map([5, 1, 9])
    path = tmp_path / 'crosswalk.csv'
    pd.DataFrame({'original_pid': list(first), 'random_pid': list(first.values())}
                 ).to_csv(path, index=False)
    again = build_pid_map([9, 5, 1, 2], existing=load_crosswalk(str(path)))
    assert {p: again[p] for p in first} == first
    assert len(set(again.values())) == 4


def test_missing_crosswalk_is_empty(tmp_path):
    assert load_crosswalk(str(tmp_path / 'none.csv')) == {}


def test_rows_are_reordered_by_code_keeping_each_persons_order():
    m = build_pid_map(range(1, 31))
    df = pd.DataFrame({'PID': [p for p in range(1, 31) for _ in range(2)],
                       'day': [1, 2] * 30})
    out = remap_pid(df, m)
    assert out['PID'].is_monotonic_increasing
    assert out['day'].tolist() == [1, 2] * 30


def test_map_breaks_sequential_order():
    # consecutive originals should not map to lexicographically ordered codes
    m = build_pid_map(list(range(1, 51)))
    codes = [m[i] for i in range(1, 51)]
    assert codes != sorted(codes)


def test_same_original_maps_consistently_across_frames():
    m = build_pid_map([10, 20])
    a = remap_pid(pd.DataFrame({'PID': [10, 20], 'x': [1, 2]}), m)
    b = remap_pid(pd.DataFrame({'PID': [20, 10], 'y': [3, 4]}), m)
    assert a.loc[a.x == 1, 'PID'].iloc[0] == b.loc[b.y == 4, 'PID'].iloc[0]  # PID 10


def test_remap_linkage_handles_all_columns_and_nan():
    m = build_pid_map([10, 20])
    df = pd.DataFrame({'PID I': [10, None], 'PID II': [20, 10]})
    out = remap_linkage(df, m)
    rows = {(None if pd.isna(a) else a, b) for a, b in zip(out['PID I'], out['PID II'])}
    assert rows == {(m[10], m[20]), (None, m[10])}
