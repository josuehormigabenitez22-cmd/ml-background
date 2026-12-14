from gradient_descent import Solution


def test_zero_iterations_returns_init():
    assert Solution().get_minimizer(0, 0.01, 5) == 5


def test_ten_iterations():
    assert Solution().get_minimizer(10, 0.01, 5) == 4.08536


def test_init_at_minimum_stays_there():
    assert Solution().get_minimizer(10, 0.01, 0) == 0


def test_negative_init():
    assert Solution().get_minimizer(10, 0.01, -5) == -4.08536
