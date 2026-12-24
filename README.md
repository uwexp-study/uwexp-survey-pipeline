# UWEXP survey data pipeline

Code that cleans, processes, and tiers the survey data from the UW Experience
Project (UWEXP), a six-cohort longitudinal study of university-student wellbeing (one cohort per year, 2018-2023: demographic intake, pre- and post-quarter surveys, and a quarter of daily EMA prompts).

It is published for transparency alongside the released dataset. It documents
exactly how the raw survey exports became the three access levels of the ICPSR deposit: open (public-use), restricted (download under ICPSR's Restricted Data Use Agreement) and Virtual Data Enclave (VDE; analysed only inside ICPSR's enclave, and called `managed` in the code). The raw Qualtrics exports, the participant ID linkage table and the participant-specific cleaning rules (which name original study IDs) are not included here, so the notebooks are a record of the transformations rather than something that runs end to end from raw input. The final stage, `release_split`, runs on its own from the processed tree.

## Layout

```
prepost/         demographic / pre / post survey processing
  config-generator_prepostprep.ipynb   build per-phase prep configs
  config-generator_config-merge.ipynb  build per-phase merge configs
  PrePostprep.ipynb                     clean + score demo/pre/post
  PrePostmerge.ipynb                    merge demo+pre+post to one row/person
ema/             EMA (daily prompt) processing
  EMA_config_generator.ipynb
  EMAaggregation_config_generator.ipynb
  EMAprep.ipynb                         clean + score each daypart
  EMAaggregation.ipynb                  aggregate EMA to person-level
release_split/   split processed files into public/DUA tiers (Python package)
validation/      completeness, descriptives, scale reliability, and EMA item display
                 status (ema_item_status.py: which EMA questions were asked of all,
                 shown conditionally, or not shown, for the missingness figure)
requirements.txt
```

## Pipeline

```
raw survey exports
  -> config generators           (prepost/ema *config*generator*.ipynb)
  -> clean + score               PrePostprep.ipynb, EMAprep.ipynb
  -> merge + aggregate           PrePostmerge.ipynb, EMAaggregation.ipynb
  -> processed tree (results/)
  -> split into tiers            release_split/  -> public/ + dua/ + manifests
```

## release_split

A standalone package that partitions every processed CSV into an open tier and
a restricted (DUA) tier from one reviewed crosswalk, writes the VDE columns
(`managed` in the code) to a separate tree, and writes the de-identification reports. Within each tier the columns are
split by data type into `composite/` (scores) and `item-level/` (raw items): every
validated scale that has a composite ships its **composite/subscale score only** (its
item-level responses are withheld), and the EMA aggregation is split the same way.

Tiering is by **identifiability, not sensitivity**. Two dispositions are not
deposited: `drop` (free-text / PII / undocumented / removed) and `duplicate`. The
VDE layer (`managed` in the code) is deposited for the ICPSR Virtual Data Enclave only and holds
the quasi-identifying or regulated data (no direct identifiers) — **demographics, GPA, and the
cross-cohort PID linkage**. The sensitive validated scales (discrimination, trauma, substance-use,
life-event, ACE) are released as **composite/summary scores only**; the measures with
no composite (food security, and the sensitive EMA blocks) are the only sensitive
self-report data released at item level, under the DUA, because those coded responses
are not quasi-identifiers. Narrative free-text is dropped from every tier (it is the
one item type that could carry a direct identifier).

- `tiers.py` resolves a column to public / dua / both / managed / drop: identifier,
  then a sensitive-EMA rule (item-level `dua`, free-text `drop`), then a global
  free-text drop (except a reviewed public allowlist of clock-time fields), then
  exact crosswalk hit, then derived-suffix stripping, then a measure-prefix fallback.
- `crosswalk.py`, `generate_crosswalk.py`, `build_variable_tier.py` build the
  reviewed `variable_tier.csv` from the codebook plus documented overrides in
  `tier_overrides.csv` and `measure_prefix_tier.csv`; demographics are forced to
  `managed`, sensitive-scale items to `dua`, and the Public composites kept by exact
  entry.
- `splitter.py`, `run_split.py` split each file and record every column in a
  manifest. public / dua / both columns are deposited under `release/`; `managed`
  columns are written to a separate `managed_access/` tree (with GPA and the PID
  linkage), deposited for Virtual Data Enclave access; drop/duplicate are logged, never written.
- `composition.py` writes an aggregate demographic composition table;
  `kanon.py` writes a k-anonymity report (open tier and VDE demographic layer);
  `gpa.py` cleans registrar GPA for the VDE layer.
- Tests assert the safety invariants: no DUA, free-text, or PII column reaches a
  public file; no demographic, GPA, or linkage column reaches the open or DUA tier;
  narrative free-text is dropped everywhere; the scale composites are present; and the
  open tier clears k >= 11.

Run the split and the tests:

```bash
pip install -r requirements.txt
python -m pytest release_split/tests -v
UWEXP_RESULTS=/path/to/results python -m release_split.run_split
```

The notebooks read their project root from `UWEXP_ROOT` (they have no
machine-specific paths); `release_split` reads the processed tree from
`UWEXP_RESULTS`.

## License

The code is released under the MIT License (see `LICENSE`). The data are distributed by
ICPSR under its own terms of use; see the data deposit.
