"""
Softmax
==============

Context
-------
Softmax turns a vector of raw scores (called logits) into a probability
distribution: every output value is positive and they all add up to 1, so
they can be read as probabilities.

This is how models like GPT choose the next token. The last layer produces a
score for every possible token, and softmax converts those scores into
probabilities.

Problem
-------
Implement softmax for a 1D NumPy array. For the i-th element:

    softmax(z)_i = e^(z_i) / sum_j e^(z_j)

Important: for numerical stability, subtract the maximum value from every
element before computing the exponentials:

    softmax(z)_i = e^(z_i - max(z)) / sum_j e^(z_j - max(z))

This prevents overflow when the inputs are large.

Input
-----
- z: a 1D NumPy array of logits.

Output
------
A 1D NumPy array of the same shape as z with the probabilities, rounded to
4 decimal places.

Examples
--------
    Input:  z = [1, 2, 3]
    Output: [0.09, 0.2447, 0.6652]

    Explanation: e^1 = 2.718, e^2 = 7.389, e^3 = 20.086. Sum = 30.193.
    softmax = [2.718 / 30.193, 7.389 / 30.193, 20.086 / 30.193]

    Input:  z = [1, 1, 1]
    Output: [0.3333, 0.3333, 0.3333]

    Explanation: equal inputs give a uniform distribution.

Steps
-----
1. Exponential: e^z makes every value positive and amplifies the
   differences between scores.
2. Normalize: dividing each value by the sum of all of them makes the
   result add up to 1.

Notes
-----
- Why subtract the max? e^x overflows a float for x above roughly 709:
  np.exp(1000) gives inf, and inf / inf gives nan.
- Subtracting a constant does not change the result, because it cancels out
  between numerator and denominator:
    e^(z_i - c) / sum_j e^(z_j - c) = e^(z_i) / sum_j e^(z_j)
- With c = max(z), the largest exponent is 0 (e^0 = 1) and the rest are
  negative, so overflow is impossible. Example: [1000, 1001, 1002] becomes
  [-2, -1, 0], with the same result as [1, 2, 3].
- Here np.max(z) is the right function: we want a single number, the
  largest value in the array (not np.maximum, which compares element-wise).
- Because of the rounding to 4 decimals, the output may not add up to
  exactly 1.

Further reading
---------------
- https://en.wikipedia.org/wiki/Softmax_function
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        exponential_z = np.exp(z - np.max(z))
        sum_exponential_z = np.sum(exponential_z)
        div = exponential_z / sum_exponential_z
        return np.round(div, 4)
