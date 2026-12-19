# Gold-audit codebook

**Question.** For each sampled question–gold pair, is the *gold answer* correct with respect to the
released corpus? Annotators judge the gold, not any system's output.

## Ground rules

- Work alone; do not discuss items with the other annotator until both have finished.
- Judge against the **corpus as released**, not upstream reality. If a corpus file itself looks
  fabricated, label `unverifiable` and say so.
- A list gold that omits or invents items is `wrong`: these items are scored against the full list.
- Wording, units and citation style never make a gold wrong.
- If an item takes more than about five minutes, label it `ambiguous` and note what could not be
  settled.

## Labels

| Label | Use when |
|---|---|
| `correct` | The corpus supports the gold. Minor paraphrase, rounding or extra detail is fine. |
| `wrong` | The corpus contradicts the gold, or the gold names the wrong version, date or value, or a list gold omits or invents items. |
| `ambiguous` | The question admits more than one defensible answer, or the gold is only partly right (one of several claims fails). |
| `unverifiable` | The fact is not in the corpus at all. Not the same as `wrong`. |

Every label records an **evidence** location: `path:line` relative to the domain's `corpus/`
directory; a lineage directory ending in `/` for version-listing items; or a whole file (no line)
when the evidence is that something is absent. Every label other than `correct` also needs a
one-line **note**.

## Stated in the corpus (`not_implicit`)

For Change Retrieval (i) items only: `yes` when some file in the corpus states the transition in
words ("added in 1.23", "inserted (1.10.2012)", a changelog entry for it), otherwise `no`. The gold
can be `correct` and the item still stated; the two are independent. Legal amendment annotations
count as stating the transition.

## How to check, by category

- **Change Retrieval (e):** open the changelog of the version named in the question and find the
  change the gold describes.
- **Change Retrieval (i):** the gold names the version where something first appears or disappears.
  Search the term across every version of the lineage and compare the first version containing it,
  in **release order**, with the gold. Release candidates precede the release of the same number
  (1.1.0rc4 → 1.1.0rc5 → 1.1.0).
- **Content Retrieval:** find the asserted fact in the file the question is about.
- **Content Retrieval Complex:** every claim must trace to the same file; if one of several claims
  fails, the label is `ambiguous`.
- **Version Listing & Inquiry:** the lineage's file list is the ground truth. Version identifiers are
  filename suffixes and may be compact (`java_jdk_17010.md` = 17.0.10); a count or latest/oldest gold
  must match exactly, and a list gold must name every version.
- **Version-Specific Content Retrieval:** check only the named version. A gold of
  "No information available." is correct when the feature is absent from that version.

## Annotation tool

Annotators worked in a web interface that showed each item with the corpus, listed each lineage's
versions in release order (compact tokens decoded per project), counted a search term in every
version, and diffed consecutive versions. Neither annotator could see the other's labels.
