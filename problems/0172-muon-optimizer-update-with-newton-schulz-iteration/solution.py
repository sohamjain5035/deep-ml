import numpy as np

def newtonschulz5(G: np.ndarray, steps=5, eps=1e-7) -> np.ndarray:
    """
    Apply the Newton-Schulz (quintic) iteration for 5 steps to matrix G.
    Args:
        G: 2D NumPy array
        steps: Number of iteration steps (default 5)
        eps: Small constant for stability
    Returns:
        Matrix after Newton-Schulz iteration
    """
    # Your code here
    G_1=G
    if((G.shape[0]<G.shape[1])):
        G_1=G.T
    X=G_1/(np.linalg.norm(G_1,ord='fro')+eps)
    i=0
    a = 3.4445
    b = -4.7750
    c = 2.0315
    for i in range(steps):
        A=X@X.T
        X=a*X+(b*A+c*(A@A))@X
    if G_1 is not G:
        return X.T
    return X

    


def muon_update(theta: np.ndarray, grad: np.ndarray, B_prev: np.ndarray, mu: float, lr: float) -> tuple:
    """
    Performs one Muon optimizer update. Returns the updated parameter, new B, and the preconditioned update.
    Args:
        theta: Parameter matrix (2D NumPy array)
        grad: Gradient matrix (same shape)
        B_prev: Previous B matrix (momentum)
        mu: Momentum factor (0 <= mu < 1)
        lr: Learning rate (step size)
    Returns:
        theta_new: Updated parameter matrix
        B_new: Updated B matrix
        O: Preconditioned update
    """
    # Step 1: Compute B_t
    # Step 2: Precondition with Newton-Schulz5
    # Step 3: Update theta
    # Your code here
    B_new=mu*B_prev+ grad
    O=newtonschulz5(B_new)
    theta_new=theta-lr*O 
    return theta_new,B_new, O 

