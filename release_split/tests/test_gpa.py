import pandas as pd
from release_split.gpa import extract_gpa, clean_gpa, GPA_COLS


def test_extract_handles_both_naming_schemes():
    early = pd.DataFrame({'PID': [1], 'GPAAut17': [3.5], 'GPAWin18': [3.6],
                          'GPASpr18': [3.7], 'CUMGPA': [3.6]})
    late = pd.DataFrame({'PID': [1], 'qtrUWGPAAut19': [3.5], 'qtrUWGPAWin20': [3.6],
                         'qtrUWGPASpr20': [3.7], 'CUMGPA': [3.6]})
    for df in (early, late):
        out = extract_gpa(df)
        assert list(out.columns) == ['PID'] + GPA_COLS
        assert out.loc[0, 'AutGPA'] == 3.5 and out.loc[0, 'SprGPA'] == 3.7


def test_extract_ignores_change_columns():
    df = pd.DataFrame({'PID': [1], 'GPAAut18': [3.0], 'ChangeGPAWin18': [0.2],
                       'GPAWin19': [3.1], 'GPASpr19': [3.2], 'CUMGPA': [3.1]})
    assert extract_gpa(df).loc[0, 'WinGPA'] == 3.1  # not the Change column


def test_extract_strips_pid_whitespace():
    df = pd.DataFrame({'PID ': [1], 'qtrUWGPAAut19': [3.5], 'CUMGPA': [3.6]})
    assert 'PID' in extract_gpa(df).columns


def test_clean_dedupes_keeping_the_filled_row():
    df = pd.DataFrame({'PID': [5, 5, 5], 'AutGPA': [3.8, None, None],
                       'WinGPA': [3.9, None, None], 'SprGPA': [3.7, None, None],
                       'CUMGPA': [3.8, None, None]})
    out = clean_gpa(df)
    assert len(out) == 1 and out.loc[0, 'AutGPA'] == 3.8


def test_clean_drops_orphans_and_empty_rows():
    df = pd.DataFrame({'PID': [1, 2, 3], 'AutGPA': [3.0, None, 3.5],
                       'WinGPA': [3.0, None, 3.5], 'SprGPA': [3.0, None, 3.5],
                       'CUMGPA': [3.0, None, 3.5]})
    out = clean_gpa(df, survey_pids={1, 2})   # 3 is orphan, 2 is all-null
    assert set(out['PID']) == {1}


def test_extract_passes_through_clean_columns():
    df = pd.DataFrame({'PID': [1], 'AutGPA': [3.5], 'WinGPA': [3.6],
                       'SprGPA': [3.7], 'CUMGPA': [3.6]})
    out = extract_gpa(df)
    assert out.loc[0, 'AutGPA'] == 3.5 and out.loc[0, 'CUMGPA'] == 3.6


def test_clean_rounds_to_two_decimals():
    df = pd.DataFrame({'PID': [1], 'AutGPA': [3.428571], 'WinGPA': [3.753846],
                       'SprGPA': [None], 'CUMGPA': [3.595348]})
    out = clean_gpa(df)
    assert out.loc[0, 'AutGPA'] == 3.43 and out.loc[0, 'WinGPA'] == 3.75
    assert out.loc[0, 'CUMGPA'] == 3.60 and pd.isna(out.loc[0, 'SprGPA'])
