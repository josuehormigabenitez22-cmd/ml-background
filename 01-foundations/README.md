# 01 · Foundations

Four small building blocks that appear in almost every neural network,
written from scratch in Python and NumPy. Each file starts with a docstring
that explains the problem, the formulas and some examples.

| File | What it does |
| --- | --- |
| `gradient_descent.py` | Finds the minimum of `f(x) = x²` by repeatedly stepping against the derivative |
| `sigmoid_relu.py` | Activation functions: sigmoid squashes values into (0, 1), ReLU turns negatives into 0 |
| `softmax.py` | Turns a vector of raw scores (logits) into probabilities |
| `cross_entropy_loss.py` | Measures how wrong those probabilities are (binary and categorical) |

## How to run

From the root of the repository:

```bash
pixi run pytest 01-foundations              # all the tests in this folder
pixi run pytest 01-foundations -k softmax   # only one exercise
```

To try a solution by hand, run Python from inside this folder:

```bash
cd 01-foundations
pixi run python -c "from softmax import Solution; print(Solution().softmax([1, 2, 3]))"
# [0.09   0.2447 0.6652]
```

## Good to know

- **Same class name:** every file defines a class called `Solution`, the
  format NeetCode expects. To use several at once, rename them:
  `from softmax import Solution as Softmax`.
- **Rounded results:** most outputs are rounded to 4 or 5 decimals, so
  softmax may not add up to exactly 1.
- **Numerical stability:** softmax subtracts `max(z)` before the exponential
  to avoid overflow, and cross-entropy clips the probabilities to avoid
  `log(0)`.
- **No loops over the data:** except for gradient descent, everything uses
  NumPy operations on whole arrays.

## How it all fits together

These are not four separate topics. Together they are the core of how a
classifier learns:

```
inputs → scores → softmax → probabilities → cross-entropy → loss
            ↑                                                 │
            └──────── gradient descent updates weights ───────┘
```

Sigmoid and ReLU go between layers, so the network can learn more than
straight lines. Sigmoid also replaces softmax when there are only two classes.

Softmax and cross-entropy are used together for a good reason: the gradient
of the loss with respect to the scores is simply

```
gradient = predicted probabilities - true labels
```

The bigger the mistake, the bigger the correction. The rest of this
repository builds on this idea.
