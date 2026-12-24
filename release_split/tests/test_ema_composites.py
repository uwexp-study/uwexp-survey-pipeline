import pandas as pd
from release_split.ema_composites import (is_ema_composite, ema_composite_only,
                                          ema_items_only)


def test_bare_and_suffixed_composites_recognized():
    assert is_ema_composite('positive_affect')
    assert is_ema_composite('positive_affect_morning')      # daypart suffix
    assert is_ema_composite('negative_affect_weekly')       # summary suffix
    assert is_ema_composite('stress_avg')
    assert is_ema_composite('phq4')
    assert is_ema_composite('phq4_anxiety')
    assert is_ema_composite('unfair_who_count_evening')


def test_stress_type_count_pattern():
    # 'stress_type_count' is realised per stress category
    assert is_ema_composite('stress_type_general_count')
    assert is_ema_composite('stress_type_covid_count_morning')


def test_sub_items_are_not_composites():
    # columns that share a prefix with a composite but are raw items
    assert not is_ema_composite('feel_anxious')
    assert not is_ema_composite('feel_anxious_morning')
    assert not is_ema_composite('phq4_anxious')             # item, not phq4_anxiety
    assert not is_ema_composite('alcohol_amount')
    assert not is_ema_composite('maas_walk_quickly')
    assert not is_ema_composite('unfair_coping_act')
    assert not is_ema_composite('stress_excessive')


def test_composite_and_item_split_is_disjoint_and_complete():
    df = pd.DataFrame({'PID': [1], 'date': ['d'],
                       'positive_affect_morning': [3.0], 'stress_avg': [2.0],
                       'feel_anxious_morning': [1], 'activity_class_morning': [0]})
    comp = ema_composite_only(df)
    item = ema_items_only(df)
    assert list(comp.columns) == ['PID', 'date', 'positive_affect_morning', 'stress_avg']
    assert list(item.columns) == ['PID', 'date', 'feel_anxious_morning',
                                  'activity_class_morning']
    # identifiers appear in both; every non-id column lands in exactly one
    non_id = lambda cs: [c for c in cs if c not in ('PID', 'date')]
    assert set(non_id(comp.columns)).isdisjoint(non_id(item.columns))
    assert set(non_id(comp.columns)) | set(non_id(item.columns)) == set(non_id(df.columns))
