import numpy as np

from squlearn.kernel.lowlevel_kernel.regularization import thresholding_regularization


def test_thresholding_asymmetric_gram_matrix():
    """Project the symmetric part, using both triangles of the noisy estimate."""
    gram = np.array([[1.0, 0.9, 0.0], [0.7, 1.0, 0.9], [0.0, 0.7, 1.0]])
    symmetric = np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.8], [0.0, 0.8, 1.0]])

    # The only negative eigenvalue is 1 - 0.8 * sqrt(2), with unit eigenvector v.
    v = np.array([1.0, -np.sqrt(2), 1.0]) / 2
    expected = symmetric - (1 - 0.8 * np.sqrt(2)) * np.outer(v, v)

    result = thresholding_regularization(gram)

    np.testing.assert_allclose(result, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result, result.T, atol=1e-12, rtol=0)
    assert np.linalg.eigvalsh(result).min() >= -1e-12
    np.testing.assert_allclose(thresholding_regularization(result), result, atol=1e-12, rtol=0)


def test_thresholding_symmetric_indefinite_matrix():
    gram = np.array([[1.0, 2.0], [2.0, 1.0]])
    np.testing.assert_allclose(thresholding_regularization(gram), np.full((2, 2), 1.5))


def test_thresholding_preserves_psd_matrix_with_repeated_eigenvalue():
    # Eigenvalues 0.5, 0.5 and 2.
    gram = np.full((3, 3), 0.5) + 0.5 * np.eye(3)
    np.testing.assert_allclose(thresholding_regularization(gram.copy()), gram, atol=1e-12, rtol=0)
