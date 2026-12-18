# third_party

Code vendored unchanged from other projects, one directory per project, each with its own license
and a `NOTICE` naming the source commit. Nothing here is edited: OpView adapts it from outside
(`opview/eval/compass.py`, `opview/data/compass_datasets.py`), by putting the directory on
`sys.path`, registering a plugin and patching functions at call time.

| Directory | Source | Used for |
|---|---|---|
| `compass/` | EEG-FM-Benchmark (EEG-FM-Compass), commit 680b12b, MIT | the frozen probe loop of every evaluation score, and the generators behind seven evaluation caches ([compass/README.md](compass/README.md)) |
