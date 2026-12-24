"""Composite / summary scores of the pre/post validated scales.

Lists the composite and subscale variable names (from the codebook's "Available
Composite Data" column) and provides the two filters that split a pre/post frame
by data type: the composite prepost file keeps scores only (composite_only), and
the item-level files keep only measures that have no composite score
(keep_noncomposite_items).

Only the merge suffixes are peeled before matching, so BDI2_post reduces to BDI2
while a daypart item like CSU_marijuana_evening_post is left as an item.
"""
from release_split.tiers import IDENTIFIERS, MERGE_SUFFIXES

# Composite and subscale score names for the pre/post validated measures. Scales
# with no composite (SF-12, SMuse, foodSecurity, COVID19) contribute nothing here
# and appear only in the item-level files.
COMPOSITE_SCORES = frozenset({
    # personality
    'BFI10_extroversion', 'BFI10_agreeableness', 'BFI10_conscientiousness',
    'BFI10_neuroticism', 'BFI10_openness',
    # mood / depression / anxiety / stress
    'BDI2', 'CESD', 'CESD_9items', 'CESD_10items', 'CESD_20items',
    'STAI', 'STAIS', 'PSS', 'PSS_10items', 'PSS_14items',
    # social support / belonging
    'UCLA', 'UCLA_10items', 'UCLA_20items',
    '2waySSS', '2waySSS_giving', '2waySSS_receiving', '2waySSS_giving_emotional',
    '2waySSS_receiving_emotional', '2waySSS_giving_instrumental',
    '2waySSS_receiving_instrumental',
    'ISEL12', 'ISEL12_appraisal', 'ISEL12_belonging', 'ISEL12_tangible', 'SocialFit',
    # emotion regulation / rumination / resilience / coping
    'ERQ_reappraisal', 'ERQ_suppression', 'RRQ_rumination', 'RRQ_reflection', 'RSQ',
    'BRS', 'BriefCope_adaptive', 'BriefCope_maladaptive', 'BriefCope_emotion_focused',
    'BriefCope_problem_focused', 'BriefCope_dysfunctional',
    # mindfulness / sleep
    'MAAS', 'MAAS_7items', 'MAAS_15items', 'PSQI', 'PSQI_duration', 'PSQI_disturbance',
    'PSQI_latency', 'PSQI_daytime_dysfunction', 'PSQI_efficiency', 'PSQI_quality',
    'PSQI_medication', 'PSQI_poor_sleep',
    # wellbeing / health / academic
    'FSPWB', 'GQ', 'CHIPS', 'PPH', 'AE_self_regulated_learning',
    'AE_academic_self_efficacy',
    # adversity / discrimination / substance / life events
    'PTSD', 'EDS', 'CEDH', 'MED', 'BYAACQ', 'MLE', 'MLE_count', 'MLE_simple',
    'MLE_simple_bigT', 'CSU_smoking', 'CSU_marijuana',
    # derived ACE endorsement count (its items are dropped; see derive_composites)
    'ACE',
})


# Measure prefixes that have a composite/summary score. Item-level responses for
# these are dropped from the pre/post files (composite-only release); measures absent
# here (SF-12, social-media use, food security, COVID-19) have no composite and keep
# their items. 'BriefCOPE' is added because its items are cased differently from its
# 'BriefCope_*' composites.
MEASURES_WITH_COMPOSITE = frozenset(c.split('_')[0] for c in COMPOSITE_SCORES) | {'BriefCOPE'}


def drop_scale_items(df):
    """Drop item-level responses for measures that have a composite, keeping the
    composites, identifiers, and any measure with no composite. Returns
    (filtered_df, dropped_columns)."""
    drop = []
    for c in df.columns:
        if c in IDENTIFIERS or is_composite(c):
            continue
        measure = _strip_merge_suffixes(str(c)).split('_')[0]
        if measure in MEASURES_WITH_COMPOSITE:
            drop.append(c)
    return df.drop(columns=drop), drop


def keep_noncomposite_items(df):
    """Item-level tier filter: keep identifiers and the item-level responses of
    measures that have NO composite; remove the composite scores (they are released
    from the composite prepost file) and withhold the item-level responses of
    measures that DO have a composite (composite-only release).

    Returns (filtered_df, withheld_item_columns). Only the withheld items are
    reported for the manifest 'drop' log; the removed composite scores are not
    dropped from the deposit -- they ship from composite/prepost.csv.
    """
    keep, withheld = [], []
    for c in df.columns:
        if c in IDENTIFIERS:
            keep.append(c)
        elif is_composite(c):
            continue  # composite score -> released from composite/prepost.csv
        elif _strip_merge_suffixes(str(c)).split('_')[0] in MEASURES_WITH_COMPOSITE:
            withheld.append(c)  # item of a scale with a composite -> withheld
        else:
            keep.append(c)  # measure has no composite -> item-level release
    return df[keep], withheld


def _strip_merge_suffixes(column):
    """Peel only the demo/pre/post merge suffixes (not daypart/stat/period)."""
    col = str(column)
    changed = True
    while changed:
        changed = False
        for suffix in MERGE_SUFFIXES:
            if col.endswith(suffix) and len(col) > len(suffix):
                col = col[:-len(suffix)]
                changed = True
                break
    return col


def is_composite(column):
    """True if a (merge-suffixed) prepost column is a composite/summary score."""
    return _strip_merge_suffixes(column) in COMPOSITE_SCORES


def composite_only(df):
    """Return df with only identifiers and composite-score columns kept."""
    keep = [c for c in df.columns if c in IDENTIFIERS or is_composite(c)]
    return df[keep].copy()
