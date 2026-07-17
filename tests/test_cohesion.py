import numpy as np

from dsmhqa.cohesion import cohesion


def test_identical():
    assert abs(cohesion(np.tile([1.0, 0.0, 0.0], (3, 1))) - 1.0) < 1e-9


def test_orthogonal():
    assert abs(cohesion(np.eye(3))) < 1e-9


def test_single():
    assert cohesion(np.array([[1.0, 2.0]])) == 0.0


def test_clustered_above_diffuse():
    clustered = np.array([[1, 0.9, 0.0], [1, 1.0, 0.1], [0.9, 1.0, 0.0]])
    assert cohesion(clustered) > cohesion(np.eye(3))
