"""
Gradient Descent (Easy)
=======================

Context
-------
Every neural network, from a linear model to GPT-4, learns through gradient
descent. Before training any model, we implement this optimization algorithm
from scratch.

Problem
-------
Minimize the function f(x) = x^2 using gradient descent. The minimum is
clearly x = 0, but it must be reached iteratively, just like a neural network
adjusts millions of parameters during training.

The derivative of f(x) = x^2 is:

    f'(x) = 2x

At each step, x is updated with the gradient descent rule:

    x_new = x_old - α · f'(x_old)

where α is the learning rate, a small constant that controls the size of
each step.

Input
-----
- iterations:    number of steps to run. If 0, the initial value is returned
                 unchanged. iterations >= 0.
- learning_rate: the multiplier α that scales each update.
                 Strictly between 0 and 1.
- init:          the starting point. Can be any number, including 0.

Output
------
The final value of x after applying the update rule `iterations` times
starting from `init`, rounded to 5 decimal places with round().

Examples
--------
    Input:  iterations = 0, learning_rate = 0.01, init = 5
    Output: 5

    Input:  iterations = 10, learning_rate = 0.01, init = 5
    Output: 4.08536

Steps
-----
1. Compute the gradient of f(x) = x^2, which is f'(x) = 2x. The gradient
   gives the direction and steepness of the slope at the current point.
2. Start at the value init. It is the first estimate of the minimum.
3. On each iteration, move x towards the minimum with
   x_new = x_old - α · f'(x_old). The learning rate α sets how far each step
   goes.
4. Repeat the update for the given number of iterations. With each step,
   x gets closer to the point where the gradient vanishes (f'(x) = 0), which
   is the minimum of the function.

Worked example
--------------
With init = 5 and learning_rate = 0.01, the first step gives:

    x_1 = 5 - 0.01 · 2(5) = 5 - 0.1 = 4.9

Repeating the process for 10 steps in total gives x_10 = 4.08536.

Notes
-----
- x = init: x is the current position and init the starting point. In a
  neural network, x would be the weights and init their initialization.
- Why the minus sign? The gradient points to where the function goes up.
  To move down towards the minimum, we go in the opposite direction.
- for _ in range(iterations): the _ means the loop variable is not used.
- round(x, 5): floating-point numbers carry small inaccuracies, so the result
  is rounded to make it comparable.
- The learning rate matters a lot (with init = 5):
    0.01 -> converges slowly towards 0
    0.1  -> converges much faster
    0.5  -> reaches 0 in a single step
    1.0  -> oscillates between 5 and -5 without progressing
    1.1  -> diverges: it moves further away each step

Further reading
---------------
- 3Blue1Brown: "Gradient descent, how neural networks learn"
- Andrej Karpathy: "micrograd" (the training part)
- https://en.wikipedia.org/wiki/Gradient_descent
"""


class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        x = init
        for _ in range(iterations):  # El _ significa que la variable no importa
            f_prima = 2 * x
            x -= learning_rate * f_prima
        return round(x, 5)
