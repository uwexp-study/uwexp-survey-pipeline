"""Internal consistency (Cronbach's alpha) for the pre/post scales.

We compute alpha on the item responses, flipping reverse-keyed items back to a common
direction first. There is no stored reverse-scoring key, so the direction comes from
each scale's composite (which is scored correctly): an item that correlates negatively
with its composite is reverse-keyed and gets negated. Scales whose length changed
across cohorts are reported once per version; multi-subscale measures are reported per
subscale.

Run from analysis-scripts/:  python3 -m release_split.reliability
"""
import os

import numpy as np
import pandas as pd

from release_split.composite_scores import COMPOSITE_SCORES

PHASES = ['I', 'II', 'III', 'IV', 'V', 'VI']
YEARS = {'I': 2018, 'II': 2019, 'III': 2020, 'IV': 2021, 'V': 2022, 'VI': 2023}
KINDS = ['pre', 'post']
MIN_N = 20  # participants needed to report an alpha

# Single-composite scales: (row label, item prefix, composite).
SIMPLE = [
    ('BDI-II', 'BDI2', 'BDI2'),
    ('Social Fit', 'SocialFit', 'SocialFit'),
    ('ISEL-12', 'ISEL12', 'ISEL12'),
    ('STAI (Trait)', 'STAI', 'STAI'),
    ('RSQ', 'RSQ', 'RSQ'),
    ('BRS', 'BRS', 'BRS'),
    ('FS-PWB', 'FSPWB', 'FSPWB'),
    ('GQ-6', 'GQ', 'GQ'),
    ('CHIPS', 'CHIPS', 'CHIPS'),
    ('PTSD', 'PTSD', 'PTSD'),
    ('EDS', 'EDS', 'EDS'),
    ('CEDH', 'CEDH', 'CEDH'),
    ('ACE', 'ACE', None),  # binary endorsements, no reverse-keyed items -> raw alpha
    ('B-YAACQ', 'BYAACQ', 'BYAACQ'),
]
# MED (4 major-discrimination events) and MLE (life events) are formative event
# indices, not reflective scales, so internal consistency does not apply to them.

# Scales that changed length across cohorts: one row per version. The item set is
# taken from a cohort that ran that version; the composite anchors the direction.
VERSIONED = [
    ('CES-D (9-item)', 'CESD', 'CESD_9items', 'II'),
    ('CES-D (10-item)', 'CESD', 'CESD_10items', 'III'),
    ('CES-D (20-item)', 'CESD', 'CESD_20items', 'I'),
    ('STAI (State)', 'STAIS', 'STAIS', 'I'),
    ('PSS (10-item)', 'PSS', 'PSS_10items', 'I'),
    ('PSS (14-item)', 'PSS', 'PSS_14items', 'II'),
    ('UCLA (10-item)', 'UCLA', 'UCLA_10items', 'II'),
    ('UCLA (20-item)', 'UCLA', 'UCLA_20items', 'I'),
    ('MAAS (7-item)', 'MAAS', 'MAAS_7items', 'I'),
    ('MAAS (15-item)', 'MAAS', 'MAAS_15items', 'II'),
]

# Multi-subscale measures: each item is assigned to the subscale it tracks, then that
# subscale's alpha is reported. Item prefix -> {composite: row label}.
SUBSCALED = {
    'ERQ': {'ERQ_reappraisal': 'ERQ (Reappraisal)', 'ERQ_suppression': 'ERQ (Suppression)'},
    'RRQ': {'RRQ_rumination': 'RRQ (Rumination)', 'RRQ_reflection': 'RRQ (Reflection)'},
    'BriefCOPE': {'BriefCope_adaptive': 'Brief COPE (Adaptive)',
                  'BriefCope_maladaptive': 'Brief COPE (Maladaptive)'},
    '2waySSS': {'2waySSS_giving': '2-Way SSS (Giving)',
                '2waySSS_receiving': '2-Way SSS (Receiving)'},
    'AE': {'AE_academic_self_efficacy': 'Academic Self-Efficacy',
           'AE_self_regulated_learning': 'Self-Regulated Learning'},
}

# Row order for the table and figure, grouped by domain.
ROW_ORDER = [
    'BDI-II', 'CES-D (9-item)', 'CES-D (10-item)', 'CES-D (20-item)',
    'STAI (State)', 'STAI (Trait)', 'PSS (10-item)', 'PSS (14-item)',
    'UCLA (10-item)', 'UCLA (20-item)', '2-Way SSS (Giving)', '2-Way SSS (Receiving)',
    'ISEL-12', 'Social Fit', 'ERQ (Reappraisal)', 'ERQ (Suppression)',
    'RRQ (Rumination)', 'RRQ (Reflection)', 'RSQ', 'BRS',
    'Brief COPE (Adaptive)', 'Brief COPE (Maladaptive)', 'MAAS (7-item)', 'MAAS (15-item)',
    'FS-PWB', 'GQ-6', 'CHIPS', 'Academic Self-Efficacy', 'Self-Regulated Learning',
    'PTSD', 'EDS', 'CEDH', 'ACE', 'B-YAACQ',
]


def _path(results_dir, phase, kind, agg):
    tag = '_agg' if agg else '_prepped'
    return f'{results_dir}/prepost/UW-phase{phase}/UWEXP-{kind}-phase{phase}{tag}.csv'


def load(results_dir, phase, kind, agg=False):
    p = _path(results_dir, phase, kind, agg)
    return pd.read_csv(p) if os.path.exists(p) else None


def scale_items(df, prefix):
    """Numeric item columns for a scale (its composites/summaries are excluded)."""
    out = []
    for c in df.columns:
        name = str(c)
        if name.startswith(prefix + '_') and name not in COMPOSITE_SCORES \
                and pd.to_numeric(df[c], errors='coerce').notna().any():
            out.append(name)
    return out


def cronbach_alpha(frame):
    frame = frame.dropna()
    k = frame.shape[1]
    if len(frame) < MIN_N or k < 2:
        return np.nan
    item_var = frame.var(axis=0, ddof=1).sum()
    total_var = frame.sum(axis=1).var(ddof=1)
    return (k / (k - 1)) * (1 - item_var / total_var) if total_var else np.nan


def _oriented(items, df, composite):
    """Item frame with reverse-keyed items negated, using the composite for direction."""
    X = df[items].apply(pd.to_numeric, errors='coerce')
    for c in items:
        r = X[c].corr(composite)
        if pd.notna(r) and r < 0:
            X[c] = -X[c]
    return X


def _scale_columns(present, df):
    """Keep the items most respondents answer, dropping conditional follow-ups.

    Some scales (e.g. the discrimination measures) have sparse skip-logic sub-items —
    which identity, which quarter — that only a few respondents reach; those aren't
    part of the scale and would empty out a listwise alpha.
    """
    answered = df[present].apply(lambda s: pd.to_numeric(s, errors='coerce').notna().sum())
    return answered[answered >= 0.5 * answered.max()].index.tolist()


def alpha(items, results_dir, phase, kind, composite_name):
    df = load(results_dir, phase, kind)
    if df is None:
        return np.nan
    present = [c for c in items if c in df.columns]
    if len(present) < 4 or len(present) < len(items):
        return np.nan
    core = _scale_columns(present, df)
    if len(core) < 4:
        return np.nan
    if composite_name is None:  # no reverse-keyed items; score as recorded
        return cronbach_alpha(df[core].apply(pd.to_numeric, errors='coerce'))
    agg = load(results_dir, phase, kind, agg=True)
    if agg is None or composite_name not in agg.columns:
        return np.nan
    merged = df[['PID'] + core].merge(agg[['PID', composite_name]], on='PID')
    comp = pd.to_numeric(merged[composite_name], errors='coerce')
    return cronbach_alpha(_oriented(core, merged, comp))


def _subscale_items(prefix, composites, df, agg):
    """Assign each scale item to the subscale composite it correlates with most."""
    items = scale_items(df, prefix)
    present = [s for s in composites if s in agg.columns]
    if not present:
        return {}
    merged = df[['PID'] + items].merge(agg[['PID'] + present], on='PID')
    groups = {s: [] for s in present}
    for c in items:
        col = pd.to_numeric(merged[c], errors='coerce')
        if not col.notna().any():
            continue
        best = max(present, key=lambda s: abs(col.corr(pd.to_numeric(merged[s], errors='coerce'))))
        groups[best].append(c)
    return groups


def compute(results_dir):
    """Return a {row_label: {'YYYY pre'/'YYYY post': alpha}} table."""
    table = {}

    def put(label, phase, kind, value):
        if pd.notna(value):
            table.setdefault(label, {})[f'{YEARS[phase]} {kind}'] = round(value, 3)

    for label, prefix, comp in SIMPLE:
        for phase in PHASES:
            for kind in KINDS:
                df = load(results_dir, phase, kind)
                if df is None:
                    continue
                put(label, phase, kind, alpha(scale_items(df, prefix), results_dir, phase, kind, comp))

    for label, prefix, comp, source in VERSIONED:
        src = load(results_dir, source, 'pre')
        if src is None:
            src = load(results_dir, source, 'post')
        items = scale_items(src, prefix) if src is not None else []
        for phase in PHASES:
            for kind in KINDS:
                put(label, phase, kind, alpha(items, results_dir, phase, kind, comp))

    for prefix, labels in SUBSCALED.items():
        for phase in PHASES:
            for kind in KINDS:
                df = load(results_dir, phase, kind)
                agg = load(results_dir, phase, kind, agg=True)
                if df is None or agg is None:
                    continue
                groups = _subscale_items(prefix, list(labels), df, agg)
                for comp, items in groups.items():
                    put(labels[comp], phase, kind, alpha(items, results_dir, phase, kind, comp))

    return table


def to_frame(table):
    cols = [f'{y} {k}' for y in YEARS.values() for k in KINDS]
    rows = [r for r in ROW_ORDER if r in table] + [r for r in table if r not in ROW_ORDER]
    df = pd.DataFrame(index=rows, columns=cols, dtype=float)
    for label, vals in table.items():
        for col, v in vals.items():
            df.loc[label, col] = v
    df.index.name = 'Scale'
    return df


# --- figure -----------------------------------------------------------------

# Nord Frost ramp (https://www.nordtheme.com), light -> medium, one hue family; the same ramp as Fig. 4.
_RAMP = ['#E5F1F4', '#B8DCE4', '#88C0D0', '#81A1C1', '#5E81AC']
_INK, _EMPTY = '#2E3440', '#ECEFF4'   # nord0 text, nord6 empty cells


def heatmap(df, out_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list('nord_frost', _RAMP)
    cmap.set_bad(_EMPTY)  # missing cells recede to the surface
    vmin, vmax = 0.6, 1.0
    years = list(YEARS.values())
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.34 * len(df) + 1.2),
                             sharey=True, constrained_layout=True)

    for ax, kind in zip(axes, KINDS):
        M = df[[f'{y} {kind}' for y in years]].to_numpy(dtype=float)
        ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isnan(v):
                    continue
                shade = (v - vmin) / (vmax - vmin)
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7.5,
                        color='white' if shade > 0.85 else _INK)
        ax.set_xticks(range(len(years)))
        ax.set_xticklabels(years, fontsize=8)
        ax.set_title(f'{kind.capitalize()}-survey', fontsize=10, color=_INK)
        ax.set_xticks(np.arange(-.5, len(years), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(df), 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1.5)
        ax.tick_params(which='both', length=0)
        for s in ax.spines.values():
            s.set_visible(False)

    axes[0].set_yticks(range(len(df)))
    axes[0].set_yticklabels(df.index, fontsize=8, color=_INK)
    fig.suptitle("Internal consistency (Cronbach's α) by cohort year",
                 fontsize=12, color=_INK)
    fig.savefig(out_path + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(out_path + '.pdf', bbox_inches='tight')
    plt.close(fig)


def main(results_dir='results'):
    table = compute(results_dir)
    df = to_frame(table)
    df.to_csv(f'{results_dir}/cronbach_alpha.csv')
    heatmap(df, f'{results_dir}/visualizations/fig_alpha_heatmap')
    print(f'{len(df)} scales/subscales; alpha range '
          f'{np.nanmin(df.to_numpy(float)):.2f}-{np.nanmax(df.to_numpy(float)):.2f}')


if __name__ == '__main__':
    main()
