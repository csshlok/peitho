# Peitho

Peitho is a local creator vetting tool. This first prototype imports posts with prepared captions and transcripts, then returns the original text, post link, and timestamp for each search hit.

## Run the demo

Use Python 3.11 or newer with SQLite FTS5. The prototype uses the Python standard library and runs offline.

```powershell
python -m peitho import examples/demo-creator.json
python -m peitho search Valeora
```

The search returns an English paid-partnership caption and a Portuguese transcript at `00:12.400`. The sample creator, posts, and links are fictional. The example illustrates the difference between an explicit disclosure and a spoken mention.

## Import your own sample

Copy [the example manifest](examples/demo-creator.json) and fill it with posts you have permission to use. Each post has a stable `id`, a `published_on` date in `YYYY-MM-DD` format, and an HTTPS `permalink`. Include a `caption` or a `transcript` with `start_ms` and `text` for each segment. Reimporting the same creator and post ID updates that post and replaces its searchable passages.

By default the archive lives at `.peitho/archive.sqlite3`. Use `--db <path>` before the subcommand to choose another archive. Search matches keywords within individual captions or transcript segments. It supports accent-insensitive matches and an optional `--creator` filter.
