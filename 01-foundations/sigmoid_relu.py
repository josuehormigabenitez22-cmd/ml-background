"""
Sigmoid & ReLU (Easy)
=====================

Context
-------
Activation functions are what allow neural networks to learn complex
patterns. Without them, a neural network is just a chain of linear
transformations: no matter how many layers you stack, the output is still a
linear function of the input.

Problem
-------
Implement two of the most common activation functions from scratch with
NumPy. Both must work element-wise on 1D NumPy arrays.

1. Sigmoid: squashes any input into a value between 0 and 1. Used for
   probabilities and binary classification.

       σ(z) = 1 / (1 + e^(-z))

2. ReLU (Rectified Linear Unit): returns 0 for negative inputs and the input
   itself for positive ones.

       ReLU(z) = max(0, z)

Input
-----
- z: a 1D NumPy array.

Output
------
A 1D NumPy array of the same shape as z, with the function applied to each
element.

Examples
--------
    Sigmoid
    Input:  z = [0]
    Output: [0.5]

    Explanation: σ(0) = 1 / (1 + e^0) = 1 / 2 = 0.5

    ReLU
    Input:  z = [-1, 0, 1]
    Output: [0.0, 0.0, 1.0]

Background
----------
Activation functions act as the decision-makers of a neural network. Each
neuron computes a weighted sum of its inputs, but without an activation
function it can only model linear relationships. Activation functions add
non-linearity, which is what lets neural networks handle tasks like image
recognition or language understanding.

- Sigmoid was historically popular because its (0, 1) output is easy to read
  as a probability. However, it suffers from the vanishing gradient problem:
  for very large or very small inputs its gradient is almost zero, which
  slows learning down.
- ReLU largely solved this problem. It is cheap to compute and does not
  saturate for positive values, so it became the default activation in most
  modern neural networks.

Notes
-----
- Vectorization: NumPy applies arithmetic element-wise to whole arrays
  (z * 2, 1 + z, -z), so no for loop is needed. This is much faster and is
  how PyTorch and neural networks work in general.
- e^x in NumPy is np.exp(x), which also works element-wise. In Python, ^ is
  bitwise XOR, not a power; the power operator is **.
- max vs np.max vs np.maximum (with z = [-1, 0, 1]):
    max(0, z)        -> error: compares 0 with the whole array
    np.max(z)        -> 1: the largest value in the array
    np.maximum(0, z) -> [0, 0, 1]: compares 0 with each element
- Sigmoid is symmetric: σ(-z) = 1 - σ(z), and σ(0) = 0.5.

Further reading
---------------
- 3Blue1Brown: "But what is a neural network?" (sigmoid section and
  "ReLU vs Sigmoid" at 17:03)
- https://en.wikipedia.org/wiki/Sigmoid_function
"""
import numpy as np
from numpy.typing import NDArray

class Solution:
    
    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        formula = 1 / (1 + np.exp(-z))
        return np.round(formula, 5)

    def relu(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        formula = np.maximum(0, z) 
        return formula