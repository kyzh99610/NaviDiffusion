# Contributing

## Tell us how your card does

This is the most useful thing you can send, above all for cards the README doesn't mark as tested:

1. Run `ImageGenApp\report.bat`. It collects your GPU, driver and package versions, runs the GPU self-test, and saves `ImageGenApp\logs\report.txt`. Nothing is sent.
2. Read the text, then paste it into a [card report](https://github.com/kyzh99610/NaviDiffusion/issues/new?template=card_report.yml).

## Report a bug

Use the [bug form](https://github.com/kyzh99610/NaviDiffusion/issues/new?template=bug_report.yml) with the same report. English and 中文 are both fine.

## Change the code

- Read [AGENTS.md](AGENTS.md) first. It has the layout, the conventions and the version traps, for people and for AI assistants.
- Search the [engineering log](docs/ENGINEERING-LOG.md) before you change a workaround, a recipe or a package version. Most of them are there because something measurable broke.
- Run the tests. They need no GPU and take about 90 seconds:
  ```bat
  python-3.12\python.exe ImageGenApp\run_tests_parallel.py
  ```
  On native ROCm, use `python-rocm\Scripts\python.exe`.
- For code that runs on the GPU, also run `selftest_zluda.py` or `smoke_gpu.py` on a real card and say which one.
- A new control on the page needs its Chinese name too (`backend/ui_zh.py`); a test checks this.
- Leave API keys, your user name in paths and explicit images out of commits and issues.
