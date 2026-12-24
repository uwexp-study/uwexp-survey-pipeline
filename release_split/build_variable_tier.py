"""Apply the tier overrides on top of the generated crosswalk.

The generated pass tiers at the measure level; this layers finer-grained
overrides on top:

  - Demographics and GPA -> 'managed' (by-request access, not deposited).
  - Sensitive scales (EDS, CEDH, MED, PTSD, BYAACQ, CSU, MLE, ACE) ship
    composite/summary only; their items are dropped. Public for the
    discrimination/trauma composites, DUA for the substance-use, life-event and
    ACE summaries. foodSecurity has no composite, so its items stay DUA.
  - BDI2_suicidal is dropped (the BDI2 composite stays public).
  - Sleep/PSQI clock-time free-text is published despite the '_text' suffix.

Reads variable_tier_generated.csv, writes tier_overrides.csv and
variable_tier.csv (what the splitter loads).

Usage (from analysis-scripts/):  python3 release_split/build_variable_tier.py
"""
import csv
from pathlib import Path

from release_split.tiers import _match_prefix, is_removed

HERE = Path(__file__).resolve().parent
GENERATED = HERE / 'variable_tier_generated.csv'
OVERRIDES = HERE / 'tier_overrides.csv'
FINAL = HERE / 'variable_tier.csv'
PREFIXES = HERE / 'measure_prefix_tier.csv'

# Sleep/PSQI free-text fields that only hold clock times and hours. They are
# insensitive, so we publish them despite the '_text' suffix.
SLEEP_TIME_TEXT_PUBLIC = [
    'PSQI_duration_text',           # hours of actual sleep (pre/post PSQI)
    'sleep_bed_time_text', 'sleep_asleep_time_text', 'sleep_morning_wake_text',
    'sleep_awakening_minutes_text', 'sleep_hours_text',   # EMA daily sleep diary
]

# Demographic columns the data splits out but the codebook lists as combined
# "x/x_text" rows, so the generator never tiered the real names. All are managed.
DEMO_REAL = ['orientation', 'orientation_text', 'minority', 'minority_text',
             'relationship', 'relationship_text', 'housing', 'housing_text']


def _read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def build_overrides(generated_rows, prefixes=None):
    """Return ordered list of {variable_name, tier, reason} override rows.

    `prefixes` is the measure-prefix map; when given, any generated variable whose
    prefix is a demographic (measure tier 'managed') is forced to 'managed' so a
    codebook-level 'dua' entry can't keep a demographic in the deposit.
    """
    names = [r['variable_name'] for r in generated_rows]
    gen = {r['variable_name']: r for r in generated_rows}
    ov = {}  # name -> (tier, reason); later writes win

    def put(name, tier, reason):
        ov[name] = (tier, reason)

    # Managed prefixes: a variable matching a 'managed' measure prefix is withheld,
    # overriding any 'dua' from the codebook pass. Only demographics/identifiers use
    # a 'managed' prefix; sensitive scale items resolve to 'dua' by their own prefix.
    if prefixes:
        for name in names:
            if '/' in name or name == 'END':
                continue
            if _match_prefix(name, prefixes) == 'managed':
                put(name, 'managed', 'managed access (measure prefix): demographic / identifier, not deposited')

    # Fill rows the generator left untiered.
    for r in generated_rows:
        name = r['variable_name']
        if (r['tier'] or '').strip():
            continue
        if '/' in name or name == 'END':
            continue  # codebook artifacts, not real columns
        if name.startswith(('BFI10', 'BDI2', 'CESD')):
            put(name, 'public', 'banner-fill: measure=Public (xlsx)')
        else:
            put(name, 'managed', 'banner-fill: demographic, managed access (not deposited)')

    # real demographic column names (split out from x/x_text codebook rows)
    for name in DEMO_REAL:
        put(name, 'managed', 'demographic column, managed access (not deposited)')

    # Sensitive-scale items are dropped: these scales ship composite/summary only.
    # They are often Public/DUA at the measure level, so items need an explicit
    # 'drop' to override the inherited tier; the measure-prefix 'drop' catches
    # variants not listed here. foodSecurity has no composite, so its items stay DUA.
    for name in names:
        if name.startswith(('PTSD_', 'EDS_', 'CEDH_', 'MED_', 'BYAACQ_', 'CSU_',
                             'MLE_', 'ACE_')):
            put(name, 'drop', 'sensitive-scale item; not released (scale ships composite/summary only)')
        elif name.startswith('foodSecurity_'):
            put(name, 'dua', 'food-security item; DUA (no composite; sensitive, not identifiable)')
    # The two foodSecurity follow-ups are open answers without a _text suffix.
    put('foodSecurity_resource_yes', 'drop', 'free-text (names a specific resource); not released')
    put('foodSecurity_resource_no', 'drop', 'free-text (explains why not); not released')
    # Typed demographic answers: accommodations describe health conditions, and exact
    # job dates could help identify someone. Not released in any tier.
    for item in ('drs_services', 'workstart', 'workend'):
        put(item, 'drop', 'typed demographic answer; not released')
    # Qualtrics topic tags generated from a free-text answer (2018 weekly EMA). Text-derived
    # and empty in every row, so it is not released.
    put('stress_text_topics', 'drop', 'topic tags derived from free text; not released')
    # Substance-use answers in otherwise open EMA blocks (alcohol and smoking as an
    # activity, substance use as a coping strategy) go with the other EMA substance-use
    # items under the DUA.
    for item in ('activity_alcohol', 'activity_smoking', 'strategy_substance'):
        put(item, 'dua', 'substance-use item in an open block; DUA like the other EMA substance items')
    # Winter 2018 life-event scores: 37 people are marked as having had every event in
    # their lifetime, and most answered "never" in spring. A reporting problem; withheld.
    for score in ('MLE_simple_bigT_pre1', 'MLE_count_pre1'):
        put(score, 'drop', 'winter 2018 responses contradict spring 2018; not released')
    # COVID-19 exposure (CE_*): health information tied to dates. Not released in any tier.
    for item in ('CE_expose2covid', 'CE_reason2expose', 'CE_action_quarantine',
                 'CE_action_test', 'CE_action_consult', 'CE_action_online_info',
                 'CE_action_brochure', 'CE_action_other', 'CE_action_other_text'):
        put(item, 'drop', 'COVID-19 exposure; not released')

    # Scale summary/composite scores are what actually gets released (exact entries
    # beat the item-dropping prefix). Discrimination/trauma composites are Public;
    # substance-use, life-event and ACE summaries are DUA. The ACE score is derived
    # in derive_composites.py.
    for name in ('PTSD', 'EDS', 'CEDH', 'BDI2'):
        put(name, 'public', 'scale composite Public (individual items not released)')
    for name in ('MED', 'BYAACQ', 'CSU_smoking', 'CSU_marijuana',
                 'MLE', 'MLE_count', 'MLE_simple', 'MLE_simple_bigT', 'ACE'):
        put(name, 'dua', 'scale summary/composite DUA (individual items not released)')
    # The single suicidal-ideation item is dropped (the BDI2 composite stays Public).
    put('BDI2_suicidal', 'drop', 'suicidal-ideation item; not released (composite only)')

    # Two MLE variants strip-match the MLE_count/MLE composite but are not canonical
    # summaries; drop them so MLE ships only MLE_count / MLE_simple / MLE_simple_bigT.
    for name in ('MLE_year', 'MLE_count_quarter'):
        put(name, 'drop', 'MLE item/variant; not released (composite-only)')

    # Sleep/PSQI time & duration free-text: only clock times and hours, kept Public,
    # overriding the default free-text->DUA routing. Narrative free-text
    # (concern_*, *_other_text, etc.) is not included and stays DUA.
    for name in SLEEP_TIME_TEXT_PUBLIC:
        put(name, 'public', 'insensitive sleep time/duration free-text (PI review)')

    # Removed by the authors in every tier (accessibility barriers; two items with
    # undocumented wording). tiers.resolve_tier enforces this ahead of the crosswalk;
    # recorded here so the crosswalk says the same thing.
    for name in names:
        if '/' not in name and name != 'END' and is_removed(name):
            put(name, 'drop', 'removed from the release by the authors (not released in any tier)')

    # GPA composites (FERPA) move to managed access; not deposited in either tier.
    for name in ('AutGPA', 'WinGPA', 'SprGPA', 'CUMGPA'):
        put(name, 'managed', 'GPA composite (FERPA); managed access, not deposited')

    return [{'variable_name': n, 'tier': t, 'reason': why}
            for n, (t, why) in ov.items()]


def write_overrides(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['variable_name', 'tier', 'reason'])
        w.writeheader()
        w.writerows(rows)


def merge(generated_rows, override_rows):
    """Apply overrides onto generated rows -> final crosswalk rows.

    Override tier wins; the reason is appended to notes. Override-only names
    (not present in generated) are added as new rows. Codebook artifacts
    ('END', 'x/x_text' combined rows) are dropped from the final.
    """
    ov = {r['variable_name']: r for r in override_rows}
    out = []
    seen = set()
    for r in generated_rows:
        name = r['variable_name']
        if name == 'END' or '/' in name:
            continue
        if name in seen:
            continue
        seen.add(name)
        row = dict(r)
        if name in ov:
            row['tier'] = ov[name]['tier']
            note = ov[name]['reason']
            row['notes'] = (row.get('notes') or '').strip()
            row['notes'] = f"{row['notes']}; {note}".strip('; ') if row['notes'] else note
        out.append(row)
    for name, r in ov.items():
        if name not in seen:
            out.append({'variable_name': name, 'measure': '', 'is_free_text':
                        str(name).endswith('_text'), 'tier': r['tier'],
                        'notes': r['reason']})
            seen.add(name)
    return out


def write_final(rows, path):
    fields = ['variable_name', 'measure', 'is_free_text', 'tier', 'notes']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})


if __name__ == '__main__':
    gen = _read(GENERATED)
    prefixes = [((r.get('prefix') or '').strip(), (r.get('tier') or '').strip())
                for r in _read(PREFIXES) if (r.get('prefix') or '').strip()]
    overrides = build_overrides(gen, prefixes=prefixes)
    write_overrides(overrides, OVERRIDES)
    final = merge(gen, overrides)
    write_final(final, FINAL)
    from collections import Counter
    c = Counter((r['tier'] or '<EMPTY>') for r in final)
    empt = [r['variable_name'] for r in final if not (r['tier'] or '').strip()]
    print(f'wrote {OVERRIDES.name} ({len(overrides)} overrides)')
    print(f'wrote {FINAL.name} ({len(final)} rows) tiers={dict(c)}')
    if empt:
        print(f'  STILL EMPTY ({len(empt)}): {empt}')
