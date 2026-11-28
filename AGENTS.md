# tinygguf — agent notes

Tool: make a tiny random-weight GGUF that mirrors any GGUF's arch and per-tensor
quant types. Used to test inference engines (the owner's RDNA2 work: Strata,
basalt, maya-project, run under the PantheonSim emulator). Not a model.

- Python, run with uv. `uv sync`, then `.venv/bin/tinygguf ...`. Only dependency: numpy.
- `src/tinygguf/`
  - `gguf_io.py`: header reader/writer.
  - `source.py`: spec resolution and HTTP-range header fetch.
  - `shrink.py`: hparam plan and dim solver.
  - `referee.py`: llama.cpp loader as the shape oracle.
  - `quants.py`: block layouts and random valid blocks.
  - `build.py`: writes the file.
  - `cli.py`: the command.
- No per-arch code. When an arch fails, fix the generic rule (key regex, solver expression, namespace preference) rather than special-casing the arch.
- The referee needs a recent llama.cpp (`~/Repos/llama.cpp/build-cpu`). Rebuild it when new archs appear.
- Generated models go in `models/` (gitignored). Never commit `.gguf` files.
- Commit as John Stamagal <jstamagal@gmail.com>.
