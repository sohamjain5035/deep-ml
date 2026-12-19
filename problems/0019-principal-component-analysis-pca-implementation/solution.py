import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.
    
    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return
    
    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """
    # Your code here
    mean=np.mean(data, axis=0)
    std=np.std(data,axis=0)
    data=(data-mean)/(std)
    c=np.cov(data,rowvar=False)
    evalues,evectors=np.linalg.eigh(c)
    idx=np.argsort(evalues)[::-1]
    evalues=evalues[idx]
    evectors=evectors[:,idx]
    pc=evectors[:,:k]
    for i in range(k):
        indices=np.where(np.abs(pc[:,i])>1e-10)[0]
        first_idx=indices[0]
        if pc[first_idx,i]<0:
            pc[:,i]*=-1
    return pc
        
