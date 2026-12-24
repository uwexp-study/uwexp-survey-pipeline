"""EMA item display status and per-response item missingness, on the released columns.

For every released per-survey EMA file (item-level/<year>/<survey>.csv, both tiers),
each question is classified from the responses themselves:

  asked of all     shown to everyone who submitted the survey; counted in the
                   missingness measure
  conditional      shown only when an earlier answer met a condition (the gate);
                   blank otherwise by design, so not counted
  not shown        never shown in that survey, or not shown on some dates because
                   the survey version changed; blank by design, so not counted
  no none option   a tick-all question without a "none" option, so a blank cannot
                   be told apart from a skipped question; not counted
  derived          a column computed during processing, not a question

A tick-all question (one column per option, 1 = ticked, blank = not ticked) is one
question; it is answered when any option is ticked.

Rules (thresholds are constants below):
  * Not shown on a date: no answers on a date with at least MIN_N_DATE responses,
    although the question's answer rate on its other dates predicts at least
    MIN_EXPECTED answers.
  * Conditional: a follow-up listed in KNOWN_GATES (from the survey exports' display
    logic) is conditional if a condition on one of its gate questions (a value, being
    answered, or a tick-all option) holds for at most MAX_GATE_RATE of responses and
    contains at least MIN_PRECISION of the follow-up's answers (or was always followed
    and contains at least MIN_PRECISION_FULL of them); the condition that best matches
    when it was answered is reported, with any answers outside it. Any other question is asked of all.
  * Not shown: never answered in the file.

Outputs (results/):
  ema_item_status.csv           one row per year x survey file x question (released
                                names only; aggregate counts; safe to share)
  ema_response_missingness.csv  one row per submitted response: survey, date and the
                                count of asked-of-all questions blank. Carries original
                                PIDs, internal only, never deposited.

Run:  UWEXP_ROOT=/path/to/UWEXP_project python3 validation/ema_item_status.py
"""
import os

import numpy as np
import pandas as pd

# <UWEXP_ROOT>/analysis-scripts; set the UWEXP_ROOT env var to your project tree.
ROOT = os.path.join(os.environ.get('UWEXP_ROOT', '.'), 'analysis-scripts')
RELEASE = os.path.join(ROOT, 'results', 'release')
EMAS = os.path.join(ROOT, 'results', 'emas')
CROSSWALK = os.path.join(ROOT, 'results', 'pid_crosswalk_RETAINED.csv')
OUT_STATUS = os.path.join(ROOT, 'results', 'ema_item_status.csv')
OUT_RESP = os.path.join(ROOT, 'results', 'ema_response_missingness.csv')

PHASES = {'I': 2018, 'II': 2019, 'III': 2020, 'IV': 2021, 'V': 2022, 'VI': 2023}
SURVEYS = ['morning', 'midday1', 'midday2', 'evening', 'evening1st', 'evening7th',
           'sun', 'wed', 'weekly', 'sun_extra']

MIN_N_DATE = 10        # responses on a date before "no answers" can mean "not shown"
MIN_EXPECTED = 10      # answers the question's rate predicts for that date
MAX_GATE_RATE = 0.95   # a gate must exclude some responses
MIN_PRECISION = 0.95   # share of the question's answers that fall inside the gate
MIN_RECALL = 0.05      # share of gated responses that answered
# A gate that every gated response followed is accepted with lower precision (a few
# answers outside it, e.g. from a survey version that showed the question to all).
FULL_RECALL = 0.98
MIN_PRECISION_FULL = 0.60
ASKED_RATE = 0.90      # answered in at least this share: asked of all, no gate search

# Follow-up questions and the questions that can gate them, from the display logic in
# the Qualtrics survey exports (2018-2021; 2022-2023 reuse the 2021 surveys). Each gate
# is confirmed in the data: the rules above must hold for the condition chosen.
STRESS_GATES = ['stress_type', 'stress_excessive']
UNFAIR_GATES = ['unfair', 'unfair_yesno']
KNOWN_GATES = {
    'alcohol_amount': ['alcohol_yesno'], 'alcohol_duration': ['alcohol_yesno'],
    'alcohol_start': ['alcohol_yesno'],
    'drug': ['drug_yesno'], 'drug_duration': ['drug'], 'drug_when': ['drug'],
    'substance_negative': ['drug', 'alcohol_yesno'],
    'substance_alone': ['drug', 'alcohol_yesno'],
    'marijuana_when': ['drug'], 'marijuana_high': ['drug'], 'marijuana_how': ['drug'],
    'marijuana_urge': ['drug'],
    'strategy': STRESS_GATES, 'strategy_success': STRESS_GATES,
    'stress_most_severe': STRESS_GATES, 'stress_severity': STRESS_GATES,
    'unfair_how': UNFAIR_GATES, 'unfair_who': UNFAIR_GATES, 'unfair_where': UNFAIR_GATES,
    'unfair_when': UNFAIR_GATES, 'unfair_stress': UNFAIR_GATES,
    'unfair_coping': UNFAIR_GATES,
    'community_satisfy': ['community_online'],
    'school_question_inclass': ['school_online_attendence'],
    'school_peerquestion_inclass': ['school_online_attendence'],
    'school_talk2peer_inclass': ['school_online_attendence'],
    'fatigue_why_skip_class': ['fatigue_skip_class'],
}

DERIVED = {'stress_general', 'stress_covid', 'stress_text_topics'}
# Tick-all question stems (longest match wins).
STEMS = ['stress_type_', 'stress_excessive_', 'strategy_', 'activity_', 'drug_',
         'unfair_how_', 'unfair_coping_', 'unfair_who_', 'unfair_where_',
         'unfair_treatment_', 'unfair_', 'community_online_', 'community_satisfy_']
# Single questions whose names share a tick-all stem.
SINGLE = {'strategy_success', 'strategy_primary', 'drug_duration', 'drug_when',
          'drug_yesno', 'unfair_yesno', 'unfair_stress', 'unfair_treatment_today',
          'unfair_when', 'stress_excessive'}
NONE_SUFFIXES = ('_not', '_nothing', '_none', '_not_general', '_not_covid')


def released_columns(year, survey):
    cols = []
    for tier in ('public', 'dua'):
        path = os.path.join(RELEASE, tier, 'item-level', str(year), f'{survey}.csv')
        if os.path.exists(path):
            cols += [c for c in pd.read_csv(path, nrows=0).columns if c != 'PID']
    return cols


def prepped_path(phase, survey):
    return os.path.join(EMAS, f'UW-phase{phase}', f'{survey}-phase{phase}_prepped.csv')


def is_tick(series):
    return set(pd.unique(series.dropna())) <= {1, 1.0}


def questions(df, cols):
    """Question name -> its columns (tick-all options grouped)."""
    q = {}
    for c in cols:
        if c in DERIVED:
            continue
        name = c
        if c not in SINGLE:
            for stem in sorted(STEMS, key=len, reverse=True):
                if c.startswith(stem) and is_tick(df[c]):
                    name = stem.rstrip('_')
                    break
        q.setdefault(name, []).append(c)
    return q


def is_tick_all(name, cols):
    return name not in cols


def answered(df, cols):
    return df[cols].notna().any(axis=1)


def conditions(df, q, use):
    """(label, mask) gate conditions from the questions in `use`."""
    for name in use:
        cols = q[name]
        if is_tick_all(name, cols):
            real = [c for c in cols if not c.endswith(NONE_SUFFIXES)]
            if real:
                yield f'any option of {name} other than none ticked', df[real].notna().any(axis=1)
            for c in cols:
                yield f'{c} ticked', df[c].notna()
            continue
        c = cols[0]
        v = pd.to_numeric(df[c], errors='coerce')
        vals = sorted(pd.unique(v.dropna()))
        if not vals or len(vals) > 12:
            continue
        yield f'{c} answered', v.notna()
        for x in vals:
            yield f'{c} = {x:g}', v == x
            yield f'{c} is not {x:g}', v.notna() & (v != x)
            yield f'{c} > {x:g}', v > x


def find_gate(df, q, name, ans, use):
    best = None
    n_ans = ans.sum()
    for label, cond in conditions(df, q, [u for u in use if u != name]):
        rate = cond.mean()
        if rate == 0 or rate > MAX_GATE_RATE:
            continue
        precision = (ans & cond).sum() / n_ans
        recall = (ans & cond).sum() / cond.sum()
        ok = (precision >= MIN_PRECISION and recall >= MIN_RECALL) or \
             (recall >= FULL_RECALL and precision >= MIN_PRECISION_FULL)
        if not ok:
            continue
        agree = (ans == cond).mean()
        if best is None or agree > best[0]:
            best = (agree, label, recall, int((ans & ~cond).sum()))
    return best


def not_shown_dates(dates, ans):
    """Dates on which the question was evidently not in the survey."""
    t = pd.DataFrame({'d': dates, 'a': ans})
    g = t.groupby('d')['a'].agg(['size', 'sum'])
    shown = g[g['sum'] > 0]
    if shown.empty:
        return set()
    rate = shown['sum'].sum() / shown['size'].sum()
    hit = g[(g['sum'] == 0) & (g['size'] >= MIN_N_DATE) & (g['size'] * rate >= MIN_EXPECTED)]
    return set(hit.index)


def classify_file(phase, year, survey, keep_pids):
    cols = released_columns(year, survey)
    df = pd.read_csv(prepped_path(phase, survey), low_memory=False)
    df = df[df['PID'].astype(str).isin(keep_pids)].reset_index(drop=True)
    dates = pd.to_datetime(df['start_date'], errors='coerce').dt.normalize()
    q = questions(df, cols)

    shown = {}   # name -> boolean mask of rows where the question was shown
    rows = []
    for name, qc in q.items():
        ans = answered(df, qc)
        off = not_shown_dates(dates, ans)
        shown[name] = ~dates.isin(off)
        rows.append({'name': name, 'cols': qc, 'ans': ans, 'off': off})

    for r in rows:
        r['rate'] = r['ans'][shown[r['name']]].mean() if shown[r['name']].any() else 0.0

    out = []
    for r in rows:
        name, qc, ans, rate = r['name'], r['cols'], r['ans'], r['rate']
        gate, recall, outside = '', np.nan, 0
        no_none = is_tick_all(name, qc) and not any(c.endswith(NONE_SUFFIXES) for c in qc)
        best = None
        use = [g for g in KNOWN_GATES.get(name, []) if g in q]
        if r['ans'].sum() and rate < ASKED_RATE and use:
            m = shown[name]
            sub, sans = df[m].reset_index(drop=True), ans[m].reset_index(drop=True)
            best = find_gate(sub, q, name, sans, use)
        if r['ans'].sum() == 0:
            status = 'not shown'
        elif best:
            status, gate, recall, outside = 'conditional', best[1], best[2], best[3]
        elif no_none:
            status = 'no none option'
        else:
            status = 'asked of all'
        out.append({
            'year': year, 'survey': survey, 'question': name, 'variables': ' '.join(qc),
            'status': status, 'shown_when': gate,
            'not_shown_on': ' '.join(sorted(d.strftime('%Y-%m-%d') for d in r['off'])),
            'answered_pct_when_shown': round(100 * (recall if status == 'conditional' else rate), 1),
            'answers_outside_gate': outside if status == 'conditional' else '',
            'responses': len(df),
        })

    status = pd.DataFrame(out)
    counted = [(r['name'], r['cols']) for r, s in zip(rows, status['status']) if s == 'asked of all']
    n_items = pd.Series(0, index=df.index)
    n_miss = pd.Series(0, index=df.index)
    for name, qc in counted:
        m = shown[name]
        n_items += m.astype(int)
        n_miss += (m & ~answered(df, qc)).astype(int)
    resp = pd.DataFrame({'year': year, 'survey': survey, 'PID': df['PID'],
                         'start_date': df['start_date'], 'n_items': n_items,
                         'n_missing': n_miss})
    return status, resp


def main():
    keep = set(pd.read_csv(CROSSWALK, dtype=str)['original_pid'])
    statuses, resps = [], []
    for phase, year in PHASES.items():
        for survey in SURVEYS:
            if survey == 'weekly' and year > 2018:
                continue  # 2019-2023 weekly.csv = sun.csv + wed.csv; classified there
            if not released_columns(year, survey) or not os.path.exists(prepped_path(phase, survey)):
                continue
            s, r = classify_file(phase, year, survey, keep)
            statuses.append(s)
            resps.append(r)
    status = pd.concat(statuses, ignore_index=True)
    resp = pd.concat(resps, ignore_index=True)
    status.to_csv(OUT_STATUS, index=False)
    resp.to_csv(OUT_RESP, index=False)
    print(status['status'].value_counts().to_string())
    print(f'wrote {OUT_STATUS} ({len(status)} rows), {OUT_RESP} ({len(resp)} rows)')


if __name__ == '__main__':
    main()
