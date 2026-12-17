# SLDC Cleaner (prototype)

Reviews and repairs scraped `.sldc` documents. **Originals in `data/library` are only read.**
Cleaned copies, decisions and the quarantine list are kept in `data/processed/lantra/cleaner/`.

Run from the SLAI folder, with the scraper stopped or running (its database is opened read-only):

```
python -m applications.sldc_cleaner scan --limit 100     # next 100 unscanned documents, oldest first
python -m applications.sldc_cleaner                      # review page (opens in the browser)
python -m applications.sldc_cleaner apply                # write cleaned copies (also a button on the page)
python -m unittest applications.sldc_cleaner.tests.test_cleaner
```

## How it works

* **Scan** records each problem once, with how often it occurs and a few example sentences.
* **Automatic** (still listed, still reversible): markup, ligatures, invisible characters, Gutenberg italics and
  illustration notes, and words broken by a hyphen where one half is not a word.
* **Waits for you**: spelling, other broken words and stray symbols. A decision is remembered for every
  document and every later run. It can also be limited to one document or one sentence.
* **Apply** rebuilds the cleaned copies from the originals, so undoing a decision is just applying again.
  A document with more than `--max-unknown` percent unknown words (default 5) is not copied; see `quarantine.csv`.

## Not covered

* Grammar is deliberately left as the author wrote it.
* A wrong word that is still a real word ("arid" for "and") is mostly not detected.
* Page headers inside the text, and text already lost by the scraper (PMC citation numbers), are not repaired.
* LANTRA training does not read the cleaned copies yet; it still reads `data/library`.
