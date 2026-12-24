"""Split one DataFrame into public, dua and managed frames.

Every column is resolved through the crosswalk and prefix map. public/dua/both
columns are deposited; 'managed' columns go to a separate managed frame for
by-request access; drop/unresolved columns are recorded in the manifest only.
"""
from release_split.tiers import resolve_tier


class UnclassifiedColumnError(Exception):
    """Raised by split_frame(strict=True) when a column cannot be resolved."""


def split_frame(df, crosswalk, source, prefixes=None, strict=False):
    """Split df into (public_df, dua_df, managed_df, manifest_rows).

    Identifiers (tier 'both') go to the public, dua and managed frames so each
    stays linkable. 'managed' columns are collected into managed_df (with the
    identifiers) for by-request access, not deposited. A column resolving to drop
    or unresolved is recorded in the manifest and written to no frame; unresolved
    columns are logged as 'drop', or raise UnclassifiedColumnError when strict.
    """
    public_cols, dua_cols, managed_cols = [], [], []
    id_cols, manifest, unresolved = [], [], []
    for col in df.columns:
        tier = resolve_tier(col, crosswalk, prefixes=prefixes)
        if tier is None:
            unresolved.append(col)
            manifest.append({'source': source, 'column': col, 'tier': 'drop'})
            continue
        manifest.append({'source': source, 'column': col, 'tier': tier})
        if tier == 'both':
            id_cols.append(col)
        if tier in ('public', 'both'):
            public_cols.append(col)
        if tier in ('dua', 'both'):
            dua_cols.append(col)
        if tier == 'managed':
            managed_cols.append(col)

    if strict and unresolved:
        raise UnclassifiedColumnError(
            f"{source}: {len(unresolved)} unclassified column(s): {unresolved}"
        )

    # Managed frame keeps the join keys so a fulfilled request links back to the deposit.
    managed_out = id_cols + managed_cols if managed_cols else []
    return (df[public_cols].copy(), df[dua_cols].copy(),
            df[managed_out].copy(), manifest)
