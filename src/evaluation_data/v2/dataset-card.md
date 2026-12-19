# Agriculture evaluation v2 — draft, not a benchmark result

Status: annotation infrastructure only. No expert-reviewed v2 examples, calibrated
judge, or new performance claims exist yet. The frozen v1 test set is unchanged.

Target: public/consented irrigation, agronomy retrieval and field-evidence tasks
in English, French, Arabic and Latin/Arabic-script Darija. The roadmap targets
400 cases, but expansion depends on source rights and human review. Begin with a
reviewed development core instead of treating synthetic drafts as ground truth.

Proposed split files are `dev.jsonl`, `judge-calibration.jsonl` and
`release-test.jsonl`. Release questions/references must not enter tuning, judge
calibration, demonstration prompts or synthetic training. Translations and
paraphrases share one group and cannot cross splits. The source corpus may be
retrieved legitimately; benchmark reference answers may not be leaked as context.

Source metadata must include stable ID, source content hash, rights/attribution,
authority and jurisdiction/effective date when relevant. Existing repository PDFs
and KB Markdown are candidates, not automatically redistributable publications.
Use `python src/ingest.py --dry-run` for full source hashes without indexing.
Use `python -m eval.source_inventory > source-rights-draft.json` to prepare a
review inventory with explicit unknown license/authority fields and public
release disabled for every unreviewed source. A generated inventory is a review
aid; it does not resolve redistribution rights.
Only sources with confirmed redistribution permission may be included in a public
benchmark corpus; private field data requires recorded consent and access control.

Run `python -m src.evaluation_data.validate_v2 PATH --require-reviewed` to validate
a release candidate. The validator checks structure, split isolation and approval
metadata; it cannot independently prove a source's rights, truth or reviewer identity.
Its default mode allows draft records and reports them as drafts. Empty datasets
cannot pass the release-review mode.
