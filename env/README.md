# Environment

| File | Use |
|---|---|
| `../requirements.txt` | minimum versions: `pip install -r requirements.txt` (from the repository root) |
| `requirements-lock.txt` | exact versions of the published runs (Python 3.13.14): `pip install -r env/requirements-lock.txt` |
| `environment.yml` | conda: `conda env create -f env/environment.yml && conda activate microgrids` |

Simulations need [Gurobi](https://www.gurobi.com) with a full licence (free for academic use, `grbgetkey <key>`).
The pip licence is limited to 2000 variables: enough for the tests and the stored-results scripts, not for simulations.
`python bench.py check` reports what is available.
