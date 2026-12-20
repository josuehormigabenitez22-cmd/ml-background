import numpy as np
from linear_regression_training import Solution


def test_known_values():
    X = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    Y = np.array([6.0, 3.0])
    result = Solution().train_model(X, Y, 10, np.array([0.2, 0.1, 0.6]))
    np.testing.assert_allclose(result, [0.50678, 0.59057, 1.27435], atol=1e-5)


def test_returns_three_weights_as_array():
    X = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    result = Solution().train_model(X, np.array([6.0, 3.0]), 1, np.zeros(3))
    assert isinstance(result, np.ndarray)
    assert result.shape == (3,)


def test_perfect_weights_do_not_change():
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]])
    true_weights = np.array([1.0, -2.0, 0.5])
    Y = X @ true_weights
    result = Solution().train_model(X, Y, 50, true_weights)
    np.testing.assert_allclose(result, true_weights, atol=1e-5)


def test_learns_the_true_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    true_weights = np.array([2.0, -1.0, 0.5])
    Y = X @ true_weights
    result = Solution().train_model(X, Y, 2000, np.zeros(3))
    np.testing.assert_allclose(result, true_weights, atol=1e-3)


def test_training_reduces_the_error():
    X = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    Y = np.array([6.0, 3.0])
    initial = np.array([0.2, 0.1, 0.6])
    trained = Solution().train_model(X, Y, 10, initial)
    error_before = np.mean((X @ initial - Y) ** 2)
    error_after = np.mean((X @ trained - Y) ** 2)
    assert error_after < error_before


def test_accepts_lists_and_does_not_modify_input():
    initial = [0, 0, 0]
    result = Solution().train_model([[1, 2, 3], [1, 1, 1]], [6, 3], 10, initial)
    assert initial == [0, 0, 0]
    assert np.all(result > 0)
