# P1a seed spread (E00-fixed, clean val)

**PROVISIONAL** — 3 seeds, pycocotools clean val AP.

| seed | val AP |
|---|---:|
| s0 | 0.582928 |
| s1 | 0.591290 |
| s2 | 0.590227 |

- mean **0.588148**, sd **0.004552** (0.455 pp)
- range 0.836 pp
- threshold scale ×1.14
- single-seed decisive threshold **0.910 pp**
- MDE at 5 seeds **0.57 pp**

Rule: `sd > 0.4 pp` multiplies every pp threshold by `sd/0.4`; a single-seed
contrast is decisive only if `|Δ| ≥ 0.8 pp` scaled; otherwise it is “not alive
at pilot scale”.
