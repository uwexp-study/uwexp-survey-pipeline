"""Composite / summary scores of the EMA measures.

The EMA prompts carry both raw item responses and the composite/summary scores
derived from them (affect scales, PHQ-4, PSS-4, momentary stress, MAAS-state,
everyday-unfair-treatment and substance summaries, overall-day quality). This
module names those composites -- the list is the codebook's **EMA tab, column F
("Available Composite Data")** -- so the splitter can keep the composite scores
and the raw items in separate files:

  composite/ema.csv   -- the aggregated composite scores only
  item-level/ema.csv  -- the aggregated raw items only
  item-level/<prompt>.csv -- the per-occasion raw items only (composites removed)

The aggregation appends a daypart and/or a summary suffix to every column
(``positive_affect_morning``, ``positive_affect_weekly``, ``feel_anxious_avg``);
those suffixes are peeled before matching so a score is recognised at any
aggregation level.
"""
from release_split.tiers import IDENTIFIERS

# Composite / summary score base names, verbatim from the codebook EMA tab,
# column F. 'stress_type_count' is listed generically there; it is computed per
# stress category (stress_type_general_count, stress_type_covid_count, ...) and is
# matched by the pattern in is_ema_composite, not listed here.
EMA_COMPOSITE_BASES = frozenset({
    # Current Affect (PANAS-SF)
    'positive_affect', 'negative_affect',
    # PHQ-4 (score, subscales, and derived rate / screen flags)
    'phq4', 'phq4_anxiety', 'phq4_depression', 'phq4_rate',
    'phq4_anxiety_yesno', 'phq4_depression_yesno',
    # PSS-4
    'pss4',
    # Stress & Coping (stress_type_count handled by pattern below)
    'stress',
    # Wellbeing indicators / MAAS-state
    'resources_use_level', 'maas',
    # Everyday Unfair Treatment
    'unfair', 'unfair_type_count', 'unfair_who_count',
    # Substance use
    'alcohol', 'drug', 'marijuana',
    # Overall Day Quality
    'overallDay_how_bad', 'overallDay_how_good',
})

# Suffixes the EMA aggregation appends: the survey/daypart it came from, and the
# summary level (per-day average, weekly, cross-day consistency, overall average).
_AGG_SUFFIXES = ('_morning', '_midday1', '_midday2', '_evening1st', '_evening7th',
                 '_evening', '_sun_extra', '_sun', '_wed', '_weekly', '_special',
                 '_dailyavg', '_consis', '_avg')


def _strip_agg(column):
    """Peel the aggregation daypart/summary suffixes to the underlying base name."""
    col = str(column)
    changed = True
    while changed:
        changed = False
        for suffix in _AGG_SUFFIXES:
            if col.endswith(suffix) and len(col) > len(suffix):
                col = col[:-len(suffix)]
                changed = True
                break
    return col


def is_ema_composite(column):
    """True if an EMA column (at any aggregation level) is a composite/summary score."""
    base = _strip_agg(column)
    if base in EMA_COMPOSITE_BASES:
        return True
    # 'stress_type_count' in the codebook is realised per stress category.
    return base.startswith('stress_type_') and base.endswith('_count')


def ema_composite_only(df):
    """Return df with only identifiers and EMA composite-score columns."""
    keep = [c for c in df.columns if c in IDENTIFIERS or is_ema_composite(c)]
    return df[keep].copy()


def ema_items_only(df):
    """Return df with only identifiers and EMA raw-item columns (composites removed)."""
    keep = [c for c in df.columns if c in IDENTIFIERS or not is_ema_composite(c)]
    return df[keep].copy()
