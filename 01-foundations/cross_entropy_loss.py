"""
Cross-Entropy Loss
==================

Context
-------
Softmax gives the probability the model assigns to each class. Cross-entropy
measures how wrong those probabilities are: it compares them with the actual
answer and produces a single number, high when the model is confidently wrong
and low when it is right. A perfect prediction gives a loss of 0.

This is the loss function behind almost every classifier and every token
prediction in GPT.

Problem
-------
Implement two versions of the loss.

Binary cross-entropy (two classes):

    L = -(1/n) * sum_i [y_i * ln(p_i) + (1 - y_i) * ln(1 - p_i)]

Categorical cross-entropy (multiple classes):

    L = -(1/n) * sum_i sum_c y_ic * ln(p_ic)

where y is the true label, p is the predicted probability, n is the number
of samples and c goes over the classes.

Input
-----
Binary:
- y_true: 1D array of true labels (0 or 1).
- y_pred: 1D array of predicted probabilities.

Categorical:
- y_true: one-hot encoded labels, shape (n_samples, n_classes).
- y_pred: predicted probabilities, shape (n_samples, n_classes).

Output
------
The average loss as a float, rounded to 4 decimal places.

Examples
--------
Binary:
    Input:  y_true = [1, 0, 1]
            y_pred = [0.9, 0.1, 0.8]
    Output: 0.1446

    Explanation: the true label picks which term applies.
    -(1/3) * [ln(0.9) + ln(1 - 0.1) + ln(0.8)] = 0.1446

Categorical:
    Input:  y_true = [[1, 0, 0], [0, 1, 0]]
            y_pred = [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]]
    Output: 0.1643

    Explanation: only the probability of the correct class counts.
    -(1/2) * [ln(0.9) + ln(0.8)] = 0.1643

Steps
-----
1. Clip: keep y_pred inside [1e-7, 1 - 1e-7] to avoid ln(0).
2. Compute the loss of each sample with the formula.
3. Average over the samples and change the sign.
4. Round to 4 decimal places.

Notes
-----
- np.log is the natural logarithm (ln).
- Why clip? np.log(0) gives -inf, and 0 * -inf gives nan, so a single
  probability of exactly 0 or 1 would break the whole result.
- Why the minus sign? The logarithm of a number between 0 and 1 is negative,
  so the sign turns the loss into a positive number.
- In the categorical version, divide by the number of samples, not by the
  total number of elements in the matrix.

Further reading
---------------
- https://en.wikipedia.org/wiki/Cross-entropy
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def binary_cross_entropy(
        self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]
    ) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        p = np.clip(y_pred, 1e-7, 1 - 1e-7)
        log_likelihoods = y_true * np.log(p) + (1 - y_true) * np.log(1 - p)
        return round(-np.mean(log_likelihoods), 4)

    def categorical_cross_entropy(
        self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]
    ) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        p = np.clip(y_pred, 1e-7, 1 - 1e-7)
        log_likelihoods = np.sum(y_true * np.log(p), axis=1)
        return round(-np.mean(log_likelihoods), 4)
