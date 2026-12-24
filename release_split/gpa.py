"""Turn the registrar GPA files into clean per-cohort GPA frames.

Each raw file names its term GPA columns like 'GPAAut17' (phases I-II) or
'qtrUWGPAAut19' (phases III+), plus a 'CUMGPA'. We keep PID and the four
composites, collapse to one row per participant, drop rows for participants who
are not in that cohort's survey data, round GPA to two decimals, and leave the
rest to the splitter.
"""
import re

import pandas as pd

GPA_COLS = ['AutGPA', 'WinGPA', 'SprGPA', 'CUMGPA']

_TERM = {
    'AutGPA': re.compile(r'^(?:qtrUW)?GPAAut\d+$'),
    'WinGPA': re.compile(r'^(?:qtrUW)?GPAWin\d+$'),
    'SprGPA': re.compile(r'^(?:qtrUW)?GPASpr\d+$'),
}


def extract_gpa(df):
    """Keep PID and the four GPA composites.

    Works on a raw registrar frame (term columns named like 'GPAAut17' or
    'qtrUWGPAAut19') and on an already-clean frame that names them 'AutGPA' etc.,
    so a corrected/hand-cleaned file can be dropped in as a source.
    """
    df = df.rename(columns=lambda c: str(c).strip())
    out = pd.DataFrame({'PID': df['PID']})
    for target, pattern in _TERM.items():
        if target in df.columns:
            out[target] = df[target]
        else:
            col = next((c for c in df.columns if pattern.match(c)), None)
            out[target] = df[col] if col else pd.NA
    out['CUMGPA'] = df['CUMGPA'] if 'CUMGPA' in df.columns else pd.NA
    return out


def clean_gpa(df, survey_pids=None):
    """One row per participant, no empty rows, optionally survey-linked only.

    Keeps, for each PID, the row with the most non-null GPA values (so a real
    row wins over a stray all-null duplicate). Drops participants with no GPA at
    all, and, when survey_pids is given, anyone not present in the survey data.
    """
    df = df.dropna(subset=['PID']).copy()
    df['PID'] = df['PID'].astype('int64')
    filled = df[GPA_COLS].notna().sum(axis=1)
    df = df.assign(_filled=filled).sort_values('_filled', ascending=False)
    df = df.drop_duplicates('PID').drop(columns='_filled')
    df = df[df[GPA_COLS].notna().any(axis=1)]
    if survey_pids is not None:
        df = df[df['PID'].isin(survey_pids)]
    # Rounded to two decimals, as on a transcript: the registrar exports carry up to
    # six decimals, which add no analytic value and make each value more distinctive.
    df[GPA_COLS] = df[GPA_COLS].apply(pd.to_numeric, errors='coerce').round(2)
    return df[['PID'] + GPA_COLS].sort_values('PID').reset_index(drop=True)
