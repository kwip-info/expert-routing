[![KWIP · Expert routing · Sparse model training by Trevor Ewert](docs/expert-routing.png)](https://kwip.info/work/expert-routing/)

# Expert Routing

**A router can pick the wrong expert, incur a loss of 4, and receive zero gradient from that loss.**

This small PyTorch experiment shows how one normalization step can disconnect a task loss from a mixture-of-experts router. You can reproduce the result on a CPU with three numbers standing in for the experts. There are no model downloads, datasets, or training runs.

[Project notes on kwip.info](https://kwip.info/work/expert-routing/) · [Trevor Ewert on LinkedIn](https://www.linkedin.com/in/trevor-ewert/) · [MIT license](LICENSE)

## Run the experiment

Use Python 3.11–3.13 in a fresh environment. The example was tested with Python 3.13 and PyTorch 2.8 and 2.16 on CPU.

```bash
git clone https://github.com/kwip-info/expert-routing.git
cd expert-routing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python routing.py
python -m unittest -v
```

On Windows, use `py -3.13 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell.

## Read the result

One token has router logits `[2, 1, 0]`. The three experts would return `[3, 1, -1]`. The target is **1**, so the second expert would be exactly right. The router gives the first expert the highest probability.

| Routing rule | Prediction | Squared error | Router gradient norm |
| --- | ---: | ---: | ---: |
| All three experts | 2.15042 | 1.32347 | 1.592635 |
| Top 1, keep its softmax probability | 1.99572 | 0.99146 | 1.686470 |
| **Top 1, normalize after selection** | **3.00000** | **4.00000** | **0.000000** |
| Top 2, normalize after selection | 2.46212 | 2.13779 | 1.626174 |

The last column measures the L2 norm of the gradient of the squared error with respect to the three router logits. Compare the two top-1 rows. Both select the same expert. Only one keeps a differentiable path through the selected weight.

## Where the gradient goes

In [routing.py](routing.py), the important operation is just one line.

```python
weights, indices = probabilities.topk(k)
if normalize:
    weights = weights / weights.sum()
```

For this token the winning probability is about 0.66524. Keeping that probability gives a prediction of roughly `0.66524 × 3 = 1.99572`. A small change to the logits can change the probability and the prediction.

With a single selected expert, normalization divides that probability by itself. The weight becomes `p / p = 1`. As long as the same expert wins, the prediction stays at 3. The loss is `(3 − 1)² = 4`, yet its derivative with respect to every router logit is zero.

The winning **expert** can still learn. Treating the three outputs as variables gives a gradient of `[4, 0, 0]` with respect to those outputs. The [tests](test_routing.py) check both sides of this distinction.

With two selected experts, the first weight is `p₁ / (p₁ + p₂)`. Moving probability between the selected experts can change their relative contributions. That restores a gradient in this example.

## Try a counterexample

In `routing.py`, change `LOGITS` to `(0.0, 1.0, 2.0)` and run the script again. The normalized top-1 prediction jumps from 3 to −1. Its local router gradient is still zero. A different winner changes the output, even though tiny perturbations within either region leave it constant. Restore the original values before running the tests.

## Scope and checks

The five tests cover the dense weighted sum, router and expert gradients, nonzero controls, a change of winner, and finite differences for all four losses. The logits are deliberately separated so the numerical check stays away from selection boundaries.

This is a single-token, float64 example with fixed expert outputs. It isolates the task-loss path through mixture weights. Auxiliary losses, straight-through estimators, other routing mechanisms, and shared parameters can provide other training signals. The result makes no claim about end-to-end accuracy or which routing rule performs best.

## More from KWIP

I built this example to make a routing behavior easy to inspect. My [Hydra v2 research](https://kwip.info/work/hydra/) explores a related question about how language models combine operations for each token. This repository is a standalone demonstration, separate from Hydra’s training code and weights.

[Explore the portfolio](https://kwip.info/) · [Connect on LinkedIn](https://www.linkedin.com/in/trevor-ewert/)

Copyright © 2026 KWIP LLC. Released under the [MIT License](LICENSE).
