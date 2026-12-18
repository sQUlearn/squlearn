import numpy as np
import scipy


def thresholding_regularization(gram_matrix):
    r"""
    Return the symmetric positive semidefinite matrix closest to a real Gram
    matrix estimate in Frobenius norm.

    Average the estimate with its transpose to account for asymmetric noise.
    Then apply thresholding as in equations (48)-(50) of the
    `paper <https://arxiv.org/abs/2105.02276>`_: set negative eigenvalues
    of the symmetric part to zero and reconstruct in its orthonormal eigenbasis.

    For an input matrix :math:`A` and an orthonormal eigenbasis :math:`V`
    of its symmetric part :math:`S`:

    .. math::

        \begin{aligned}
        S &= \frac{A + A^T}{2}, \\
        D &= V^T S V, \\
        D'_{ij} &= \max\{D_{ij}, 0\}, \\
        \mathrm{R\text{-}THR}(A) &= V D' V^T.
        \end{aligned}

    Args:
        gram_matrix (np.ndarray): Real, square estimate of a Gram matrix.

    Returns:
        np.ndarray: The regularized Gram matrix.
    """
    symmetric = (gram_matrix + gram_matrix.T) / 2
    evals, evecs = scipy.linalg.eigh(symmetric)
    return evecs @ np.diag(evals.clip(min=0)) @ evecs.T


# deprecated regularization technique
def tikhonov_regularization(gram_matrix):
    """
    Tikhonov regularization method to recover positive semi-definiteness of a Gram matrix.
    In this method the spectrum of the matrix is displaced by its smallest eigenvalue
    :math:`\sigma_{min}` if it is negative, by subtracting it from all eigenvalues or
    equivalently from the diagonal.

    Args:
        gram_matrix (np.ndarray) :
            Gram matrix.
    """
    evals = scipy.linalg.eigvals(gram_matrix)
    shift = np.min(np.real(evals))
    if shift < 0:
        gram_matrix -= (shift - 1e-14) * np.identity(gram_matrix.shape[0])
    return gram_matrix


def regularize_full_kernel(K_train, K_testtrain, K_test):
    """
    Built full Gram matrix from training-, test-train- and test-test kernel matrices
    and the regularize full Gram matrix using the `regularize_kernel()` method.

    Args:
        K_train (np.ndarray) :
            Training kernel matrix of shape (n_train, n_train)
        K_testtrain (np.ndarray) :
            Test-Train kernel matrix of shape (n_test, n_train)
        K_test (np.ndarray) :
            Test kernel matrix of shape (n_test, n_test)
    """
    gram_matrix_total = np.block([[K_train, K_testtrain.T], [K_testtrain, K_test]])
    reconstruction = thresholding_regularization(gram_matrix_total)

    K_train = reconstruction[: K_train.shape[0], : K_train.shape[1]]
    K_testtrain = reconstruction[K_train.shape[0] :, : K_testtrain.shape[1]]
    K_test = reconstruction[-K_test.shape[0] :, -K_test.shape[1] :]

    return K_train, K_testtrain, K_test
