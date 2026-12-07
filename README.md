# eTheremin analyses

Start with the **[movement-bout notebook index](movement_bouts/README.md)** for
the analysis map, notebook purposes, prerequisites, saved results and planned work.

## Repository map

- `movement_bouts/01-quantifying-movement-bouts/`: detect and describe movements.
- `movement_bouts/02-session-wise-analyses/`: session-specific neural analyses,
  comparisons of their scores, and neuron-type composition.
- `movement_bouts/03-pooled-bouts-analyses/`: population PSTHs, bout-matching
  exploration, saved matching indices, reusable neural extraction and
  neural pseudopopulation assembly and descriptive PSTHs.
- `movement_bouts/04-left-right-pseudopopulation/`: left/right latent-space
  analyses, PC time courses and future follow-ups.
- `movement_bouts/05-early-speed-pseudopopulation/`: early-speed latent-space
  analyses, PC time courses and held-out all-neuron ridge decoding.
- `movement_bouts/00-utils/`: shared analysis helpers and tests.
- `notebooks/`: earlier data loading and exploratory analyses
  ([explore_data.ipynb](notebooks/explore_data.ipynb),
  [load_all_ac.ipynb](notebooks/load_all_ac.ipynb)).
- `felicie/`: original loading notebook and helper code.
- [AGENTS.md](AGENTS.md): detailed project conventions and analysis decisions.

## Environment and data

Use the shared `.venv` at this repository's root. In VS Code, select
`.venv/Scripts/python.exe` as the notebook kernel. Dependencies are managed with
`uv` using `pyproject.toml` and `uv.lock`.

Original recordings and derived results live in the workspace's `data/` folder,
alongside `etheremin_project/`. The movement-bout notebooks locate that folder
from the workspace, repository or notebook directory; moving a notebook does not
move its results.

Run the movement-bout checks from the repository root:

```powershell
.venv/Scripts/python.exe -m unittest discover -s movement_bouts/00-utils
```
