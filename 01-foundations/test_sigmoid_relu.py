import numpy as np

from sigmoid_relu import Solution


def test_sigmoid_of_zero_is_half():
    result = Solution().sigmoid(np.array([0.0]))
    np.testing.assert_allclose(result, [0.5], atol=1e-4)


def test_sigmoid_known_values():
    result = Solution().sigmoid(np.array([-2.0, 2.0]))
    np.testing.assert_allclose(result, [0.1192, 0.8808], atol=1e-4)


def test_sigmoid_is_symmetric():
    z = np.array([-3.0, -1.0, 0.5, 4.0])
    s = Solution()
    np.testing.assert_allclose(s.sigmoid(-z), 1 - s.sigmoid(z), atol=1e-4)


def test_relu_example():
    result = Solution().relu(np.array([-1.0, 0.0, 1.0]))
    np.testing.assert_allclose(result, [0.0, 0.0, 1.0])


def test_relu_keeps_positive_decimals():
    result = Solution().relu(np.array([-3.5, 2.5]))
    np.testing.assert_allclose(result, [0.0, 2.5])


def test_both_return_numpy_arrays():
    z = np.array([-1.0, 1.0])
    s = Solution()
    assert isinstance(s.sigmoid(z), np.ndarray)
    assert isinstance(s.relu(z), np.ndarray)