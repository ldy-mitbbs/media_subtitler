# Agent Notes

## Python Environment

- Use the repository virtual environment at `.venv` (gitignored; it may not exist yet).
- Supported Python: 3.10–3.12, the versions CI tests. Prefer 3.12. Newer versions
  (e.g. 3.15) cannot install `faster-whisper`'s dependencies.
- Create it if missing:

  ```bash
  python3.12 -m venv .venv
  .venv/bin/pip install -e ".[dev,webapp]"
  ```

  `scripts/setup-macos.sh` and `scripts/setup-windows.ps1` do the same for end users.
- Prefer `.venv/bin/python` over `python` and `.venv/bin/pytest` over `pytest`.
- If a command fails because dependencies are missing, retry it through `.venv` before
  assuming the project is broken.
- Optional ASR backends are extras, not installed by default: `.[qwen-asr]`,
  `.[mlx-qwen-asr]` (Apple Silicon only), `.[reazon]`. Desktop packaging uses
  `.[desktop]` / `requirements-desktop.txt` in a separate `.venv-desktop`.

## Validation

- For focused pipeline work, run:

  ```bash
  .venv/bin/pytest tests/test_subtitle_pipeline.py -q
  ```

- Before shipping broader changes, run the same suite CI's unit job runs:

  ```bash
  .venv/bin/pytest -q -m "not integration"
  ```

- Tests marked `integration` (also `ollama`, `openrouter`, `deepseek`, `slow`) call real
  services or load models; run them only when the needed daemon or API key is available.
- CI (`.github/workflows/ci.yml`) runs unit tests on Python 3.10–3.12 for pushes and PRs
  to `main`, plus an Ollama integration job and a weekly scheduled run. Check it with
  `gh run list` after pushing.
