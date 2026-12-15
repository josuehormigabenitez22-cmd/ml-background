import numpy as np
from cross_entropy_loss import Solution


def test_binary_known_values():
    y_true = np.array([1.0, 0.0, 1.0])
    y_pred = np.array([0.9, 0.1, 0.8])
    result = Solution().binary_cross_entropy(y_true, y_pred)
    np.testing.assert_allclose(result, 0.1446, atol=1e-4)


def test_binary_perfect_prediction_is_zero():
    y = np.array([1.0, 0.0, 1.0])
    result = Solution().binary_cross_entropy(y, y)
    np.testing.assert_allclose(result, 0.0, atol=1e-4)


def test_binary_undecided_prediction_is_ln_2():
    y_true = np.array([1.0, 0.0])
    y_pred = np.array([0.5, 0.5])
    result = Solution().binary_cross_entropy(y_true, y_pred)
    np.testing.assert_allclose(result, 0.6931, atol=1e-4)


def test_binary_confidently_wrong_is_high_but_finite():
    y_true = np.array([1.0, 0.0])
    y_pred = np.array([0.0, 1.0])
    result = Solution().binary_cross_entropy(y_true, y_pred)
    np.testing.assert_allclose(result, 16.1181, atol=1e-3)


def test_categorical_known_values():
    y_true = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    y_pred = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])
    result = Solution().categorical_cross_entropy(y_true, y_pred)
    np.testing.assert_allclose(result, 0.1643, atol=1e-4)


def test_categorical_perfect_prediction_is_zero():
    y = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    result = Solution().categorical_cross_entropy(y, y)
    np.testing.assert_allclose(result, 0.0, atol=1e-4)


def test_categorical_confidently_wrong_is_high_but_finite():
    y_true = np.array([[1.0, 0.0, 0.0]])
    y_pred = np.array([[0.0, 1.0, 0.0]])
    result = Solution().categorical_cross_entropy(y_true, y_pred)
    np.testing.assert_allclose(result, 16.1181, atol=1e-3)


def test_both_return_a_float():
    s = Solution()
    binary = s.binary_cross_entropy(np.array([1.0]), np.array([0.7]))
    categorical = s.categorical_cross_entropy(
        np.array([[1.0, 0.0]]), np.array([[0.7, 0.3]])
    )
    assert isinstance(binary, float)
    assert isinstance(categorical, float)
