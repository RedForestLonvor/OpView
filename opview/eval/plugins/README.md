# opview/eval/plugins

Compass model loaders that live outside `third_party/compass`. `opview/eval/compass.py` appends this
directory to `models.DL.__path__`, and Compass's `import_model(name, data, **kwargs)` imports
`models.DL.<name>.Loader_<name>` and calls `Loader_<name>(data, **kwargs)`. Directory and file names
therefore follow Compass's convention, and the subdirectories have no `__init__.py` (they import as
namespace packages). There are two loaders.

| Directory | What it holds (one line) |
|---|---|
| `OpViewFrozen/` | identity encoder plus the Compass task head, for fixed features `[N, D, 1]` ([README](OpViewFrozen/README.md)) |
| `OpViewFinetune/` | one view's trainable encoder (eval mode), its fixed count sketch and the Compass task head, for raw windows `[N, C, T]` ([README](OpViewFinetune/README.md)) |
