from release_split.tiers import resolve_tier, strip_to_base, IDENTIFIERS

CROSSWALK = {
    'feel_anxious': 'public',
    'positive_affect': 'public',
    'ACE_1': 'dua',
    'BFI10_reserved': 'public',
    'gender_text': 'dua',
}

def test_identifier_is_both():
    assert resolve_tier('PID', CROSSWALK) == 'both'
    assert resolve_tier('date', CROSSWALK) == 'both'

def test_direct_lookup():
    assert resolve_tier('feel_anxious', CROSSWALK) == 'public'
    assert resolve_tier('ACE_1', CROSSWALK) == 'dua'

def test_daypart_suffix_inherits_base():
    assert resolve_tier('feel_anxious_morning', CROSSWALK) == 'public'
    assert resolve_tier('ACE_1_evening1st', CROSSWALK) == 'dua'

def test_stat_suffix_inherits_base():
    assert resolve_tier('feel_anxious_avg', CROSSWALK) == 'public'
    assert resolve_tier('feel_anxious_consis', CROSSWALK) == 'public'
    assert resolve_tier('feel_anxious_dailyavg', CROSSWALK) == 'public'

def test_stat_then_daypart_combo():
    # e.g. a daypart column that also carries a stat suffix
    assert resolve_tier('feel_anxious_morning_avg', CROSSWALK) == 'public'

def test_unresolved_returns_none():
    assert resolve_tier('totally_unknown_col', CROSSWALK) is None

def test_strip_to_base_exposes_reduction():
    assert strip_to_base('feel_anxious_morning_avg') == [
        'feel_anxious_morning_avg', 'feel_anxious_morning', 'feel_anxious',
    ]

def test_identifiers_constant():
    assert 'PID' in IDENTIFIERS


def test_prefix_fallback_used_when_no_exact_or_suffix():
    prefixes = [('CE_', 'public'), ('ACE_', 'dua')]
    assert resolve_tier('CE_action_consult', CROSSWALK, prefixes=prefixes) == 'public'
    assert resolve_tier('ACE_brandnew', CROSSWALK, prefixes=prefixes) == 'dua'


def test_freetext_is_dropped_not_deposited():
    # narrative free-text is never deposited, whatever a prefix or crosswalk says
    prefixes = [('CE_', 'public')]
    assert resolve_tier('CE_action_other_text', CROSSWALK, prefixes=prefixes) == 'drop'
    assert resolve_tier('gender_text', {'gender_text': 'dua'}) == 'drop'


def test_allowlisted_time_freetext_stays_public():
    # the reviewed non-disclosive time/duration text keeps its explicit public entry
    cw = {'sleep_bed_time_text': 'public'}
    assert resolve_tier('sleep_bed_time_text', cw) == 'public'
    assert resolve_tier('sleep_bed_time_text_morning', cw) == 'public'


def test_prefix_boundary_not_substring():
    prefixes = [('EDS', 'public')]
    assert resolve_tier('EDSCEDH', CROSSWALK, prefixes=prefixes) is None
    assert resolve_tier('EDS', CROSSWALK, prefixes=prefixes) == 'public'


# Sensitive-EMA reduction: summary/occurrence fields stay dua, granular and
# free-text fields drop, and this rule overrides even a dua crosswalk entry.

def test_sensitive_ema_summary_kept_dua():
    for col in ('unfair', 'unfair_stress', 'unfair_type_count', 'unfair_who_count',
                'alcohol_yesno', 'drug', 'substance_negative',
                'stimulant_yesno'):
        assert resolve_tier(col, CROSSWALK) == 'dua', col

def test_sensitive_ema_items_are_dua():
    # sensitive EMA blocks are released at item level under the DUA (not identifiable)
    for col in ('unfair', 'unfair_stress', 'unfair_where_class', 'unfair_race',
                'unfair_coping_accept',
                'alcohol_amount', 'drug_cocaine', 'marijuana_how'):
        assert resolve_tier(col, CROSSWALK) == 'dua', col

def test_sensitive_ema_free_text_dropped():
    # free-text is never released, not even under the DUA
    for col in ('unfair_other_text', 'marijuana_high_hours_text'):
        assert resolve_tier(col, CROSSWALK) == 'drop', col

def test_sensitive_ema_free_text_rule_beats_crosswalk():
    # a sensitive-block free-text field is dropped even if the codebook tiered it dua
    cw = {'unfair_other_text': 'dua'}
    assert resolve_tier('unfair_other_text', cw) == 'drop'

def test_sensitive_ema_items_survive_suffixes():
    assert resolve_tier('unfair_stress_morning_avg', CROSSWALK) == 'dua'
    assert resolve_tier('unfair_where_class_morning', CROSSWALK) == 'dua'


# Items removed from the release by the authors drop in every form, whatever the
# crosswalk says.

def test_removed_items_drop_in_every_form():
    cw = {'a11y_barriers': 'dua', 'strategy_social_media': 'public',
          'disrespect_covid': 'dua'}
    for col in ('a11y_barriers', 'a11y_who_TA', 'a11y_time2resolve_text',
                'a11y_barriers_midday2', 'a11y_satification_sun',
                'strategy_social_media', 'strategy_social_media_morning',
                'strategy_social_media_dailyavg', 'strategy_social_media_wed',
                'disrespect_covid', 'disrespect_covid_sun'):
        assert resolve_tier(col, cw) == 'drop', col


def test_removal_does_not_catch_neighbours():
    # token-boundary match: similar names keep their own tier
    cw = {'strategy_social': 'public', 'unfair_how_disrespect': 'dua',
          'strategy_social_support': 'public'}
    assert resolve_tier('strategy_social', cw) == 'public'
    assert resolve_tier('strategy_social_support', cw) == 'public'
    assert resolve_tier('unfair_how_disrespect', cw) == 'dua'
