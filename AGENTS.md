# Agent instructions

Project conventions and rules live in **`.cursor/rules/`**:

- **core.mdc** — Always applied: principles, workflow, tooling, CI, git safety, communication.
- **graphify.mdc** — Always applied: consult `graphify-out/` knowledge graph before grepping the codebase.
- **python-and-scripts.mdc** — When working with `**/*.py`: code style, file size, script refactoring.
- **project-tracking.mdc** — When relevant: daily diary and improvements backlog locations.
- **experiment-plots.mdc** — Always applied: link the loss plot when a training run has started.

## Codebase graph (graphify)

Interactive map at `graphify-out/graph.html`. Architecture report: `graphify-out/GRAPH_REPORT.md`.

Before exploring code with Read/Grep/Glob, prefer:

```bash
poetry run graphify query "<question>"
poetry run graphify path "<symbol A>" "<symbol B>"
poetry run graphify explain "<concept>"
```

After code changes: `poetry run graphify update .` (AST-only, no API key).

Code quality beats speed. If rules conflict or something is unclear, stop and ask.
