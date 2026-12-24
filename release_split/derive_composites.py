"""Derive summary scores for sensitive scales that ship composite-only.

Most sensitive scales already carry a composite from the upstream scoring
pipeline; ACE (Adverse Childhood Experiences) does not, so we derive an
endorsement count from its binary items here. The raw ACE items are then dropped
by the tiering.

The derived `ACE` score is the number of endorsed items, not the canonical
10-category ACE score; this is documented in the codebook.

PPH (poor physical health) comes from upstream as 1 when more than 8 of the 33
CHIPS items are rated above 2, else 0. Upstream counts a blank item as "not
bothered", so a participant who skipped CHIPS got PPH = 0. We blank PPH wherever
the same wave's CHIPS score is blank (CHIPS itself requires every item).
"""
import re

import pandas as pd

_PPH = re.compile(r'^PPH(_\w+)?$')


def _binary_items(df, prefix):
    """ACE item columns whose observed values are 0/1 (excludes any free text)."""
    out = []
    for c in df.columns:
        c = str(c)
        if not c.startswith(prefix) or c.endswith('_text') or c == 'ACE':
            continue
        vals = set(pd.to_numeric(df[c], errors='coerce').dropna().unique())
        if vals and vals <= {0.0, 1.0}:
            out.append(c)
    return out


def blank_pph_without_chips(df):
    """Blank each PPH column where its wave's CHIPS score is blank."""
    pairs = []
    for c in df.columns:
        m = _PPH.match(str(c))
        if m and 'CHIPS' + (m.group(1) or '') in df.columns:
            pairs.append((c, 'CHIPS' + (m.group(1) or '')))
    if not pairs:
        return df
    out = df.copy()
    for pph, chips in pairs:
        out[pph] = out[pph].astype(float).mask(out[chips].isna())
    return out


def add_derived(df):
    """Return df with derived summaries added or corrected: the ACE score, and
    PPH blanked where CHIPS is blank."""
    items = _binary_items(df, 'ACE_')
    if items and 'ACE' not in df.columns:
        df = df.copy()
        vals = df[items].apply(pd.to_numeric, errors='coerce')
        # min_count=1: NaN only if the participant answered no ACE item at all
        df['ACE'] = vals.sum(axis=1, min_count=1)
    return blank_pph_without_chips(df)
