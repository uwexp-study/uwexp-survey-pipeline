import numpy as np
import pandas as pd

from release_split.derive_composites import add_derived


def test_ace_score_is_sum_of_binary_items():
    df = pd.DataFrame({'PID': [1, 2], 'ACE_insult': [1, 0], 'ACE_hurt': [1, 1],
                       'x': [5, 5]})
    out = add_derived(df)
    assert list(out['ACE']) == [2, 1]


def test_ace_score_nan_for_participant_who_answered_no_ace_item():
    df = pd.DataFrame({'ACE_insult': [1, np.nan], 'ACE_hurt': [0, np.nan]})
    out = add_derived(df)
    assert out['ACE'].iloc[0] == 1
    assert pd.isna(out['ACE'].iloc[1])


def test_frame_without_ace_items_is_unchanged():
    df = pd.DataFrame({'PID': [1], 'feel_anxious': [3]})
    out = add_derived(df)
    assert 'ACE' not in out.columns


def test_non_binary_ace_columns_excluded_from_score():
    # a coded non-0/1 ACE column (e.g. a year field) must not inflate the count
    df = pd.DataFrame({'ACE_insult': [1, 1], 'ACE_year': [114, 130]})
    out = add_derived(df)
    assert list(out['ACE']) == [1, 1]


# --- PPH (poor physical health, derived from CHIPS) -------------------------
# Upstream counts a blank CHIPS item as "not bothered", so a participant who
# skipped CHIPS gets PPH = 0. PPH is blanked wherever that wave's CHIPS is blank.

def test_pph_blank_where_chips_blank():
    df = pd.DataFrame({'CHIPS_pre': [40.0, np.nan, np.nan],
                       'PPH_pre': [1, 0, 0],
                       'CHIPS_post': [10.0, 12.0, np.nan],
                       'PPH_post': [0, 0, 0]})
    out = add_derived(df)
    assert out['PPH_pre'].iloc[0] == 1
    assert out['PPH_pre'].iloc[1:].isna().all()
    assert list(out['PPH_post'].iloc[:2]) == [0, 0]
    assert pd.isna(out['PPH_post'].iloc[2])


def test_pph_unsuffixed_and_special_wave():
    df = pd.DataFrame({'CHIPS': [np.nan, 5.0], 'PPH': [0, 0],
                       'CHIPS_special': [np.nan, 3.0], 'PPH_special': [0, 0]})
    out = add_derived(df)
    assert pd.isna(out['PPH'].iloc[0]) and out['PPH'].iloc[1] == 0
    assert pd.isna(out['PPH_special'].iloc[0]) and out['PPH_special'].iloc[1] == 0


def test_pph_without_matching_chips_column_is_untouched():
    df = pd.DataFrame({'PPH_pre': [0, 1]})
    out = add_derived(df)
    assert list(out['PPH_pre']) == [0, 1]


def test_pph_fix_does_not_modify_input_frame():
    df = pd.DataFrame({'CHIPS_pre': [np.nan], 'PPH_pre': [0]})
    add_derived(df)
    assert df['PPH_pre'].iloc[0] == 0
