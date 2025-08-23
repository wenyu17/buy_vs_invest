# Repository Guidelines

## Project Structure & Module Organization
- `bay_area_buy_vs_invest.py`: Main comparison logic and CLI entry (runs a quick example when executed).
- `parameters.py`: Dataclasses for input parameters (current home, buy, invest, horizon).
- `utils.py`: Financial helpers (monthly rate, amortization, tax deduction helpers).
- `buy_vs_invest.ipynb`: Notebook for exploratory analysis.
- Suggested tests live under `tests/` (not present yet).

## Build, Test, and Development Commands
- Run example: `python bay_area_buy_vs_invest.py`
- Create venv: `python -m venv .venv && source .venv/bin/activate`
- Install deps: `pip install numpy scipy` (add `jupyter` if using the notebook).
- Format (optional): `pip install black isort ruff && black . && isort . && ruff .`

## Coding Style & Naming Conventions
- Python style: PEP 8 with type hints; prefer explicit names (`years`, `invest_return_annual`).
- Indentation: 4 spaces; 100–120 col soft limit.
- Modules: keep simulation in `bay_area_buy_vs_invest.py`, inputs in `parameters.py`, utilities in `utils.py`.
- Names: functions `lower_snake_case`, classes `CapWords`, constants `UPPER_SNAKE_CASE`.

## Testing Guidelines
- Framework: `pytest` (recommended). Install with `pip install pytest`.
- Layout: `tests/test_*.py` mirroring module names (e.g., `tests/test_utils.py`).
- Focus: deterministic math helpers (`monthly_rate`, `amortization_schedule`) and key scenario outputs.
- Quick run: `pytest -q`; optional coverage with `pytest --maxfail=1 -q`.

## Commit & Pull Request Guidelines
- Commits: concise, imperative mood (e.g., "Add amortization tests"), one logical change per commit.
- Conventional Commits welcome (e.g., `feat:`, `fix:`, `refactor:`) but not required; current history is minimal.
- PRs: include purpose, summary of changes, any assumptions, and before/after numbers or screenshots (for notebook output).
- Link related issues; request review when CI (if added) is green.

## Security & Configuration Tips
- Do not commit secrets or local data; ignore virtual envs (`.venv/`, `venv/`) and notebooks with large outputs.
- Set random seeds in notebooks (`np.random.seed(...)`) for reproducibility.
- If adding dependencies, consider pinning in `requirements.txt` and documenting setup.

