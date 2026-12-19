# v2 annotation guide

1. Select a source with verified provenance and redistribution permission, or a
   consented private record kept outside the public release. Record rights status
   and source SHA-256; do not assign an invented license to existing publications.
2. Write a realistic question tied to a crop, region, date/field scope and task.
   Keep a translation/paraphrase `group_id` across related variants. Assign the
   whole group to exactly one split before tuning. Preserve the original language.
3. Record required facts and exact supporting source IDs/spans. Check that quoted
   evidence exists in the stated snapshot. A relevant passage may still be
   insufficient; explicitly label `answerable` and missing-input expectations.
4. Numeric cases need separate inputs, units, period, deterministic oracle and
   tolerance. Lexical number matching or an LLM verdict is not that oracle.
5. Label pooled retrieval results 0/1/2: irrelevant, useful/incomplete, sufficient
   supporting evidence. Unjudged passages stay unjudged. Do not count grade 0 as
   relevant or reuse chunk IDs after changing segmentation without mapping spans.
6. A fluent language reviewer checks Arabic/Darija independently of automatic
   translation. An agronomist reviews numeric/safety-critical domain assertions.
   Double-annotate the judge-calibration subset and adjudicate disagreements.
7. Set `review_status=approved` only after recording reviewer IDs and an
   `adjudication_id`/review decision. Store identifying contact details privately;
   public IDs can be pseudonymous. Synthetic origin remains recorded after review.
8. Freeze release tests. Report actual counts/slices and unreviewed cases. Small
   language samples do not establish broad multilingual quality.

Required record fields:

- `id`, `group_id`, `language`, `question`, `task`, `answerable`.
- `review_status`: `draft`, `needs_review` or `approved`.
- `origin`: `human`, `synthetic` or `legacy`.
- `references`: list of `{source_id, sha256, start, end}` spans in the versioned
  extracted text (character offsets, start inclusive and end exclusive).
- `reference_facts`: list of required facts. For unanswerable cases, record
  `expected_behavior` as `clarify`, `abstain` or `escalate`.
- For approved records: nonempty `reviewer_ids` and `adjudication_id`.

Approval metadata is auditable process evidence, not an automatic guarantee of
agronomic correctness. The schema validator cannot substitute for expert review.
