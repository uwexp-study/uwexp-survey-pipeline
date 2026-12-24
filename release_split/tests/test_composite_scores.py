import pandas as pd
from release_split.composite_scores import (is_composite, composite_only,
                                            drop_scale_items, keep_noncomposite_items)


def test_drop_scale_items_keeps_composites_and_nocomposite_measures():
    df = pd.DataFrame({'PID': [1], 'BDI2': [10], 'BDI2_sadness': [1], 'PSS': [20],
                       'PSS_control': [2], 'SF12_general': [3], 'SMuse_hours': [4]})
    out, dropped = drop_scale_items(df)
    assert set(dropped) == {'BDI2_sadness', 'PSS_control'}          # items of composite scales
    assert list(out.columns) == ['PID', 'BDI2', 'PSS', 'SF12_general', 'SMuse_hours']


def test_keep_noncomposite_items_drops_composites_and_composite_scale_items():
    df = pd.DataFrame({'PID': [1], 'BDI2': [10], 'BDI2_sadness': [1], 'PSS': [20],
                       'PSS_control': [2], 'SF12_general': [3], 'SMuse_hours': [4]})
    out, withheld = keep_noncomposite_items(df)
    # only measures with no composite (plus PID) remain
    assert list(out.columns) == ['PID', 'SF12_general', 'SMuse_hours']
    # composite-scale items are reported withheld; the composite scores are not
    # (they ship from composite/prepost.csv)
    assert set(withheld) == {'BDI2_sadness', 'PSS_control'}


def test_bare_and_merge_suffixed_composites_recognized():
    assert is_composite('BDI2')
    assert is_composite('BDI2_post')
    assert is_composite('2waySSS_giving_emotional_pre')
    assert is_composite('MLE_simple_bigT_special')
    assert is_composite('PSQI_poor_sleep_demo')


def test_items_are_not_composites():
    assert not is_composite('BDI2_sadness')
    assert not is_composite('BDI2_sadness_post')
    assert not is_composite('EDS_race')
    assert not is_composite('2waySSS_can_talk_pre')


def test_daypart_item_not_mistaken_for_composite():
    # CSU_marijuana is a composite; CSU_marijuana_evening is a time-of-use item.
    # Only merge suffixes are peeled, so the daypart item is not collapsed.
    assert is_composite('CSU_marijuana_post')
    assert not is_composite('CSU_marijuana_evening_post')


def test_composite_only_keeps_identifiers_and_composites():
    df = pd.DataFrame({'PID': [1], 'date': ['d'], 'BDI2_post': [12],
                       'BDI2_sadness_post': [2], 'EDS_race_pre': [0]})
    out = composite_only(df)
    assert list(out.columns) == ['PID', 'date', 'BDI2_post']
