"""
Linear Regression (Forward)
===========================

Context
-------
Linear regression is the "Hello World" of machine learning. It is a single
neuron without an activation function: it multiplies every feature by a
weight and adds the results. A neural network is many of these stacked
together.

This exercise covers the forward pass (making predictions) and the error
(measuring how good they are). Training the weights comes next.

Problem
-------
Implement two functions:

- get_model_prediction: the forward pass, a matrix-vector product.

      Y_hat = X · W

- get_error: the Mean Squared Error between predictions and ground truth.

      MSE = (1/n) * sum_i (y_hat_i - y_i)^2

Input
-----
get_model_prediction:
- X: feature matrix of shape (n, m). Each row is one data point with m
  attributes.
- weights: the m learnable parameters, one per column of X.

get_error:
- model_prediction: the n predicted values from the forward pass.
- ground_truth: the n actual target values.

Output
------
- get_model_prediction: an array of n predictions, rounded to 5 decimals.
- get_error: the MSE as a float, rounded to 5 decimals.

Examples
--------
get_model_prediction:
    Input:  X = [[1, 2], [3, 4]]
            weights = [0.5, 1.0]
    Output: [2.5, 5.5]

    Explanation: each prediction is the dot product of a row and the weights.
    1 * 0.5 + 2 * 1.0 = 2.5
    3 * 0.5 + 4 * 1.0 = 5.5

get_error:
    Input:  model_prediction = [1.0, 2.0, 3.0]
            ground_truth = [1.5, 2.5, 2.0]
    Output: 0.5

    Explanation: ((1.0 - 1.5)^2 + (2.0 - 2.5)^2 + (3.0 - 2.0)^2) / 3
                 = (0.25 + 0.25 + 1.0) / 3 = 0.5

Steps
-----
1. Prediction: multiply X by the weights with np.matmul (or the @ operator).
2. Error: subtract the ground truth, square, and take the mean.
3. Round both results to 5 decimal places.

Notes
-----
- Shapes: (n, m) @ (m,) gives (n,), one prediction per row. The number of
  columns of X must match the number of weights.
- Why square the error? It makes every error positive, so they cannot cancel
  out, and it punishes big errors much more than small ones.
- There is no bias term here. It is usually added as an extra column of ones
  in X, with its own weight.

Further reading
---------------
- https://en.wikipedia.org/wiki/Linear_regression
- https://en.wikipedia.org/wiki/Mean_squared_error
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_model_prediction(
        self, X: NDArray[np.float64], weights: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        # X is (n, m), weights is (m,) -> return (n,) predictions
        # Round to 5 decimal places
        prediction = np.matmul(X, weights)
        return np.round(prediction, 5)

    def get_error(
        self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]
    ) -> float:
        # Compute mean squared error between predictions and ground truth
        # Round to 5 decimal places
        errors = np.array(model_prediction) - np.array(ground_truth)
        return round(float(np.mean(errors**2)), 5)
