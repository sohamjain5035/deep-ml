import numpy as np


def bn_backward(X, gamma, dY, eps=1e-5):
    """Return (dX, dgamma, dbeta) for a batch-norm layer with input X (m, d) and upstream gradient dY."""
    mean=np.mean(X,axis=0)
    var=np.var(X,axis=0)
    x_hat=(X-mean)/np.sqrt(var+eps)
    
    #Y=gamma*x_hat
    inv_std=1/(np.sqrt(var+eps))
    dbetta=np.sum(dY,axis=0)
    dgamma=np.sum(dY*x_hat,axis=0)
    dX=((gamma*inv_std)/(X.shape[0]))*(X.shape[0]*dY-np.sum(dY,axis=0)-x_hat*(np.sum(dY*x_hat,axis=0)))
    return dX,dgamma,dbetta

