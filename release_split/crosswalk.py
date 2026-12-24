"""Build the variable_tier.csv crosswalk from codebook/UWEXP_codebook.xlsx.

Measure-tier sheets carry `Tier` (Public/DUA) per measure. Items-mapping
sheets list the real variable names beneath full-width merged measure banners.
We walk the mapping sheet, track the current measure from banner rows, look up
that measure's tier, and apply the free-text override.
"""
import csv
import openpyxl

# (measure_sheet, items_mapping_sheet) pairs in the real workbook.
DEFAULT_SHEETS = [
    ('Demo', 'Demo (multi-phase items mapping'),
    ('Pre & Post', 'Pre & Post (multi-phase items m'),
    ('EMA', 'EMA (multi-phase items mapping)'),
]


def is_free_text_name(name):
    """A free open-string field ends in '_text' (lowercase, post-rename)."""
    return isinstance(name, str) and name.endswith('_text')


def _full_width_merged_rows(ws):
    """Row numbers whose column A is part of a merge starting at column 1
    spanning more than one column (section/measure/prompt banners)."""
    rows = set()
    for rng in ws.merged_cells.ranges:
        if rng.min_col == 1 and rng.max_col > 1:
            for r in range(rng.min_row, rng.max_row + 1):
                rows.add(r)
    return rows


def _measure_tiers(ws):
    """Map measure name -> 'public'/'dua' from a measure-tier sheet.

    Rows where column B (name) is populated and column A is 'Public'/'DUA'.
    """
    out = {}
    for row in ws.iter_rows(min_row=2, max_col=2, values_only=True):
        tier, name = row[0], row[1]
        if name is None or tier is None:
            continue
        t = str(tier).strip().lower()
        if t in ('public', 'dua'):
            out[str(name).strip()] = t
    return out


def _normalize(s):
    return ''.join(str(s).split()).lower()


def build_crosswalk(xlsx_path, sheets=DEFAULT_SHEETS):
    """Return list of dict rows: variable_name, measure, is_free_text, tier, notes."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    rows = []
    for measure_sheet, mapping_sheet in sheets:
        tiers = _measure_tiers(wb[measure_sheet])
        tiers_norm = {_normalize(k): v for k, v in tiers.items()}
        ws = wb[mapping_sheet]
        banners = _full_width_merged_rows(ws)
        current_measure = None
        current_tier = None
        for i, row in enumerate(ws.iter_rows(min_row=2, max_col=1, values_only=True), start=2):
            val = row[0]
            if val is None or not str(val).strip():
                continue
            name = str(val).strip()
            if i in banners:
                # Banner: could be category, measure title, or prompt text.
                # Keep it as current measure only if it matches a tier entry.
                key = _normalize(name)
                # Match by containment to tolerate title variations.
                match = next((m for m in tiers_norm if m in key or key in m), None)
                if match is not None:
                    current_measure = name
                    current_tier = tiers_norm[match]
                continue
            # Variable row.
            free = is_free_text_name(name)
            tier = current_tier
            note = ''
            if tier is None:
                note = 'no measure tier resolved'
            elif free and tier == 'public':
                tier = 'dua'
                note = 'free-text override'
            rows.append({
                'variable_name': name,
                'measure': current_measure or '',
                'is_free_text': free,
                'tier': tier if tier is not None else '',
                'notes': note,
            })
    return rows


def write_crosswalk(rows, out_path):
    fields = ['variable_name', 'measure', 'is_free_text', 'tier', 'notes']
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
