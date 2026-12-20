"""
Linear Regression (Training)
============================

Context
-------
The forward pass makes predictions. Training makes them good. The training
loop ties together everything from this series: forward pass, loss and
gradient descent.

Problem
-------
Implement train_model(). At each iteration, update every weight by
subtracting its gradient scaled by the learning rate:

    W <- W - alpha * grad_W(L)

where grad_W(L) is the gradient of the MSE loss with respect to each weight
(provided by get_derivative()), and alpha = 0.01 is self.learning_rate.

For weight j, the gradient is:

    dL/dw_j = -2/N * sum_i (y_i - y_hat_i) * x_ij

Input
-----
- X: feature matrix with n rows and 3 features per row.
- Y: the n target values.
- num_iterations: number of gradient descent steps (always > 0).
- initial_weights: the 3 starting weights (w1, w2, w3).

Output
------
A NumPy array with the 3 trained weights, rounded to 5 decimal places.

Examples
--------
    Input:  X = [[1, 2, 3], [1, 1, 1]]
            Y = [6, 3]
            num_iterations = 10
            initial_weights = [0.2, 0.1, 0.6]
    Output: [0.50678, 0.59057, 1.27435]

    Explanation: the first predictions are [2.2, 0.9], far below [6, 3].
    The gradients are negative, so every weight grows, and the predictions
    move closer to the targets at each step.

Steps
-----
For each iteration:
1. Forward pass: compute the predictions with the current weights.
2. Gradients: for each weight j, call get_derivative().
3. Update: weights[j] -= learning_rate * gradient.
Finally, round the weights to 5 decimal places.

Notes
-----
- This is the same gradient descent as the first exercise. The only
  difference is that there are 3 weights instead of a single x.
- Predictions are computed once per iteration, before updating any weight,
  so all gradients use the same predictions.
- Copy initial_weights into a float array before updating it. A list of ints
  would truncate the updates, and changing it in place would modify the
  caller's data.
- A negative gradient means the loss goes down when the weight goes up, so
  subtracting it makes the weight grow.
- In practice nobody derives gradients by hand: PyTorch's autograd does it
  automatically, as later exercises will show.

Further reading
---------------
- https://en.wikipedia.org/wiki/Gradient_descent
- https://en.wikipedia.org/wiki/Linear_regression
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_derivative(
        self,
        model_prediction: NDArray[np.float64],
        ground_truth: NDArray[np.float64],
        N: int,
        X: NDArray[np.float64],
        desired_weight: int,
    ) -> float:
        # note that N is just len(X)
        return -2 * np.dot(ground_truth - model_prediction, X[:, desired_weight]) / N

    def get_model_prediction(
        self, X: NDArray[np.float64], weights: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return np.squeeze(np.matmul(X, weights))

    learning_rate = 0.01

    def train_model(
        self,
        X: NDArray[np.float64],
        Y: NDArray[np.float64],
        num_iterations: int,
        initial_weights: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        # For each iteration:
        #   1. Compute predictions with get_model_prediction(X, weights)
        #   2. For each weight index j, compute gradient with get_derivative()
        #   3. Update: weights[j] -= learning_rate * gradient
        # Return np.round(final_weights, 5)
        X = np.array(X, dtype=float)
        Y = np.array(Y, dtype=float)
        weights = np.array(initial_weights, dtype=float)
        for _ in range(num_iterations):
            prediction = self.get_model_prediction(X, weights)
            for j in range(len(weights)):
                gradient = self.get_derivative(prediction, Y, len(X), X, j)
                weights[j] -= self.learning_rate * gradient
        return np.round(weights, 5)
