# Gold-answer audit

A two-annotator audit of the gold answers in VersionQA-Software (`../software`) and
VersionQA-Legal (`../legal`), reported in the paper's appendix (Gold-Answer Audit).

## Design

- **Sample:** 120 items, 10 per category per domain (6 categories × 2 domains), drawn with a fixed
  seed from the released `evaluation/evaluation_set.csv` files. `evaluation_set_row` is the item's
  0-based data row in that file.
- **Annotators:** two, following [`CODEBOOK.md`](CODEBOOK.md), without access to each other's labels.
- **Overlap:** the 40 Change Retrieval (i) and Version Listing & Inquiry items, the two categories
  that turn on version order, were labelled by both annotators. The remaining 80 were split 40/40,
  stratified by domain and category.
- **Final labels:** the agreed label on doubly labelled items, the adjudicated label where the
  annotators differed (one item, resolved by discussion), otherwise the single annotator's label.
  Single-annotator labels other than `correct` were reviewed by the second annotator.

## Results

| | n | wrong | ambiguous (partly correct) | wrong rate, 95% Wilson |
|---|---:|---:|---:|---|
| Software | 60 | 2 | 1 | 3.3% [0.9, 11.4] |
| Legal | 60 | 0 | 1 | 0.0% [0.0, 6.0] |
| **Both** | 120 | 2 | 2 | **1.7% [0.5, 5.9]** |

Verdict agreement on the 40 doubly labelled items: 39/40 (Cohen's κ 0.79, Gwet's AC1 0.97).
Both wrong golds are Change Retrieval (i) items whose gold follows a wrong version order. The
results reported in the paper use the original golds.

Of the 20 sampled Change Retrieval (i) items, the transition is stated in the corpus for 1 of 10
software items and 9 of 10 legal items (amendment annotations such as "inserted (1.10.2012)" in an
earlier point-in-time file).

## Files

| File | Contents |
|---|---|
| `audit_sample.csv` | The 120 items: id, domain, category, evaluation-set row, question, gold |
| `labels_annotator_A.csv`, `labels_annotator_B.csv` | Each annotator's 80 labels: verdict, evidence location, note |
| `final_labels.csv` | One final label per item: verdict, stated-in-corpus (Change Retrieval (i) only), source of the label (`agreed`, `adjudicated`, `single:A`, `single:B`), evidence, note |
| `CODEBOOK.md` | The annotation instructions |

Evidence locations are relative to the domain's `corpus/` directory.


The audit covers both datasets (60 software and 60 legal items) and is shipped identically with each. `evaluation_set_row` is the 0-based row in that item's own dataset's `evaluation/evaluation_set.csv`.
