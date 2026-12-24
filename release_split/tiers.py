"""Resolve a data column to its release tier (public / dua / both / drop).

Resolution order:
  1. join/time keys -> 'both'
  1b. items removed from the release by the authors -> 'drop'
  2. sensitive EMA blocks -> free-text 'drop', otherwise 'dua'
  3. free-text ('*_text') -> 'drop', unless an explicit 'public' crosswalk entry
  4. exact crosswalk hit
  5. peel known suffixes (stat, daypart, period, dup, merge) and retry
  6. measure-prefix fallback
  7. otherwise None (the splitter drops and logs these)

Exact and suffix matches beat the prefix fallback, so item-level exceptions
inside a public measure keep their own tier.
"""

# Join/time keys copied into both tiers so files stay linkable. Raw Qualtrics
# timestamps (recorded_date, start_date, end_date) are dropped, not kept as keys.
IDENTIFIERS = {'PID', 'date', 'day', 'week', 'wk'}

# Removed from the release by the authors, in every tier: the accessibility-
# barrier module (answering it implies a disability or chronic condition, which
# links it to the restricted disability items) and two items whose wording is not
# documented. Checked on every stripped form, ahead of any crosswalk entry.
REMOVED_PREFIXES = ('a11y',)
REMOVED_ITEMS = frozenset({'strategy_social_media', 'disrespect_covid'})

# Sensitive EMA blocks (unfair treatment, substance use). Sensitive but not
# identifiable, so released at item level under the DUA; only their free-text
# fields are dropped.
SENSITIVE_EMA_PREFIXES = ('unfair', 'alcohol', 'drug', 'marijuana',
                          'substance', 'stimulant')
# Occurrence/summary base names (documentation only; these and the granular
# breakdowns all resolve to DUA).
SENSITIVE_EMA_SUMMARY = frozenset({
    # everyday unfair treatment: occurrence, counts, weekly-day occurrence, stress
    'unfair', 'unfair_yesno', 'unfair_type_count', 'unfair_who_count',
    'unfair_stress', 'unfair_treatment_today', 'unfair_treatment_lastMon',
    'unfair_treatment_lastTue', 'unfair_treatment_lastWed',
    'unfair_treatment_lastThur', 'unfair_treatment_lastFri',
    'unfair_treatment_lastSat', 'unfair_treatment_lastSun',
    'unfair_treatment_other_days_not',
    # substance use: occurrence indicators and summary indices only
    'alcohol', 'alcohol_yesno', 'drug', 'drug_yesno', 'marijuana',
    'substance', 'substance_negative', 'substance_alone', 'stimulant_yesno',
})

# Daypart / survey occasion. Data uses 'sun_extra' (codebook writes 'sun-extra').
DAYPART_SUFFIXES = [
    '_morning', '_midday1', '_midday2', '_evening1st', '_evening7th', '_evening',
    '_sun_extra', '_sun', '_wed', '_weekly',
]
# Aggregation statistics. Longest first so '_dailyavg' is peeled before '_avg'.
STAT_SUFFIXES = ['_dailyavg', '_avg', '_consis']
# MLE / MED multi-select response periods.
PERIOD_SUFFIXES = ['_quarter', '_year', '_life', '_never', '_na',
                   '_april', '_may', '_june']
# pandas markers for duplicate column names ('.1', '.2', ...).
DUP_SUFFIXES = ['.1', '.2', '.3', '.4', '.5', '.6', '.7', '.8', '.9', '.10']
# Source-survey tags on colliding columns in the demo/pre/post merge. Nothing real
# ends in these, and exact matches are tried first, so peeling recovers the base.
MERGE_SUFFIXES = ['_pre1', '_pre', '_post', '_demo', '_special']

_ALL_SUFFIXES = (STAT_SUFFIXES + DAYPART_SUFFIXES + PERIOD_SUFFIXES
                 + DUP_SUFFIXES + MERGE_SUFFIXES)


def strip_to_base(column):
    """Return the column followed by each shorter form left by peeling suffixes.

    Peels one trailing known suffix at a time until nothing matches.
    """
    forms = [column]
    current = column
    changed = True
    while changed:
        changed = False
        for suffix in _ALL_SUFFIXES:
            if current.endswith(suffix) and len(current) > len(suffix):
                current = current[:-len(suffix)]
                forms.append(current)
                changed = True
                break
    return forms


def _prefix_matches(column, prefix):
    """True if prefix matches column at a token boundary.

    Either the column equals the prefix, the prefix already ends in a separator,
    or the next character is a separator or digit. This keeps 'EDS' from matching
    'EDSCEDH' while still matching 'EDS' and 'EDS_x'.
    """
    if column == prefix:
        return True
    if not column.startswith(prefix):
        return False
    if not prefix[-1].isalnum():
        return True
    nxt = column[len(prefix)]
    return nxt in '_.' or nxt.isdigit()


def _match_prefix(column, prefixes):
    """Tier of the longest matching prefix, or None.

    Longest match wins so 'social_interactions' beats 'social_'.
    """
    best = None
    for prefix, tier in prefixes:
        if _prefix_matches(column, prefix):
            if best is None or len(prefix) > len(best[0]):
                best = (prefix, tier)
    return best[1] if best else None


def is_removed(column):
    """True if the column (or a suffix-stripped form) was removed by the authors."""
    return any(f in REMOVED_ITEMS
               or any(_prefix_matches(f, p) for p in REMOVED_PREFIXES)
               for f in strip_to_base(column))


def _sensitive_ema_tier(column):
    """Tier for a sensitive-EMA column, or None if it is not one.

    Free-text drops; everything else is 'dua'. Checked on every stripped form so
    suffixed variants are classified too.
    """
    forms = strip_to_base(column)
    if not any(_prefix_matches(f, p)
               for f in forms for p in SENSITIVE_EMA_PREFIXES):
        return None
    if any(f.endswith('_text') for f in forms):
        return 'drop'
    return 'dua'


def resolve_tier(column, crosswalk, prefixes=None):
    """Resolve a column to 'public', 'dua', 'both', 'drop', or None if unclassified.

    `prefixes` is the optional (prefix, tier) fallback list, used only when the
    exact and suffix lookups miss.
    """
    if column in IDENTIFIERS:
        return 'both'
    if is_removed(column):
        return 'drop'
    # Sensitive EMA blocks follow their own rule, ahead of the crosswalk.
    sensitive = _sensitive_ema_tier(column)
    if sensitive is not None:
        return sensitive
    forms = strip_to_base(column)
    # Free-text is dropped, unless a stripped form carries an explicit 'public'
    # crosswalk entry (the insensitive time/duration fields).
    if any(f.endswith('_text') for f in forms):
        for f in forms:
            if crosswalk.get(f) == 'public':
                return 'public'
        return 'drop'
    for form in forms:
        if form in crosswalk:
            return crosswalk[form]
    if prefixes is None:
        return None
    return _match_prefix(column, prefixes)
