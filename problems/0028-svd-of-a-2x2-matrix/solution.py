import numpy as np

def svd_2x2(A: np.ndarray) -> tuple:
    """
    Compute SVD of a 2x2 matrix.
    
    Args:
        A: 2x2 numpy array
    
    Returns:
        U: 2x2 orthogonal matrix (left singular vectors)
        s: 1D array of singular values
        V: 2x2 matrix (right singular vectors)
    """
    # Your code here
    evalues, evectors=np.linalg.eigh(A.T@A)
    idx=np.argsort(evalues)[::-1]
    evalues=np.sqrt(evalues[idx])
    evectors=evectors[:,idx]
    u=(A @ evectors)/evalues
    return u,evalues,evectors.T