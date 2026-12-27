# Hand-marked crack cells

One `<photo>.cells.json` per photo in `../photos/`, made by the repository owner with
`tools/label_cells.html` on 2026-12-27, without looking at the model's output.

The photo is divided into 128 × 128 px cells (edge cells are smaller). A cell is marked **cracked** if a visible
crack passes through it; joints, formwork lines, edges and stains are not cracks, and unsure cells were left
unmarked. One person, one pass: these are approximate labels for a 5-photo sanity check, not a benchmark.

| Photo | Cracked cells |
|---|---|
| 1_bridge_close | 74 / 192 |
| 2_bridge_wide | 35 / 192 |
| 3_wall | 17 / 192 |
| 4_pavement | 17 / 176 |
| 5_texture | 156 / 256 |

Used by `scripts/eval_cells.py` and notebook 08.
