# Legacy (v1)

The original public demo of the document scanner, kept for reference. The code is unchanged; the dependency list was trimmed to what the app imports and updated to secure versions (December 2026):

- `app_v1/`: Flask app (upload → corner detection → NER predictions) with its trained spaCy model
- `business_card_/`: notebooks for OCR, data preparation, BIO labelling and training, plus the labelled dataset
- `flow/`, `intro/`: planning and architecture diagrams

v1 was built following the course *"Intelligently Extract Text & Data from Document with OCR NER"*. See the main README for the v2 rebuild and the label-scheme fix.
