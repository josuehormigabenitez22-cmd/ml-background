import numpy as np
from linear_regression_forward import Solution


def test_prediction_known_values():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    weights = np.array([0.5, 1.0])
    result = Solution().get_model_prediction(X, weights)
    np.testing.assert_allclose(result, [2.5, 5.5])


def test_prediction_shape_is_one_value_per_row():
    X = np.ones((4, 3))
    weights = np.array([1.0, 2.0, 3.0])
    result = Solution().get_model_prediction(X, weights)
    assert result.shape == (4,)
    np.testing.assert_allclose(result, [6.0, 6.0, 6.0, 6.0])


def test_prediction_with_zero_weights_is_zero():
    X = np.array([[3.0, -1.0, 2.0], [5.0, 0.5, 7.0]])
    result = Solution().get_model_prediction(X, np.zeros(3))
    np.testing.assert_allclose(result, [0.0, 0.0])


def test_prediction_is_rounded_to_5_decimals():
    X = np.array([[1.0]])
    result = Solution().get_model_prediction(X, np.array([1 / 3]))
    np.testing.assert_array_equal(result, [0.33333])


def test_error_known_values():
    result = Solution().get_error(np.array([1.0, 2.0, 3.0]), np.array([1.5, 2.5, 2.0]))
    assert result == 0.5


def test_error_is_zero_for_perfect_predictions():
    y = np.array([1.0, -2.0, 3.5])
    assert Solution().get_error(y, y) == 0.0


def test_error_does_not_depend_on_sign():
    s = Solution()
    truth = np.array([0.0, 0.0])
    assert s.get_error(np.array([1.0, 2.0]), truth) == s.get_error(
        np.array([-1.0, -2.0]), truth
    )


def test_error_is_rounded_float():
    result = Solution().get_error(np.array([0.0, 0.0, 1.0]), np.zeros(3))
    assert isinstance(result, float)
    assert result == 0.33333
