import numpy as np
from softmax import Solution


def test_known_values():
    result = Solution().softmax(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(result, [0.0900, 0.2447, 0.6652], atol=1e-4)


def test_output_sums_to_one():
    result = Solution().softmax(np.array([-2.0, 0.5, 3.0, 7.0]))
    np.testing.assert_allclose(np.sum(result), 1.0, atol=1e-3)


def test_equal_inputs_give_uniform_distribution():
    result = Solution().softmax(np.array([5.0, 5.0, 5.0, 5.0]))
    np.testing.assert_allclose(result, [0.25, 0.25, 0.25, 0.25], atol=1e-4)


def test_adding_a_constant_does_not_change_result():
    z = np.array([1.0, 2.0, 3.0])
    s = Solution()
    np.testing.assert_allclose(s.softmax(z + 100), s.softmax(z), atol=1e-4)


def test_large_values_do_not_overflow():
    result = Solution().softmax(np.array([1000.0, 1001.0, 1002.0]))
    assert not np.any(np.isnan(result))
    np.testing.assert_allclose(result, [0.0900, 0.2447, 0.6652], atol=1e-4)


def test_returns_numpy_array():
    assert isinstance(Solution().softmax(np.array([1.0, 2.0])), np.ndarray)
