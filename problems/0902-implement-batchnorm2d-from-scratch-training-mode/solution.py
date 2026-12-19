import torch

def batchnorm2d(x, gamma, beta, eps=1e-5):
    # TODO: training-mode batchnorm2d
    mean=x.mean(dim=(0,2,3),keepdim=True)
    var=x.var(dim=(0,2,3),unbiased=False,keepdim=True)
    x=(x-mean)/torch.sqrt(var+eps)
    gamma=gamma.reshape(1,-1,1,1)
    beta=beta.reshape(1,-1,1,1)
    x= gamma*x+beta
    return x

