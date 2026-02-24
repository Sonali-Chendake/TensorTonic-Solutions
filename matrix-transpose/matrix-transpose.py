import numpy as np

def matrix_transpose(A):
    """
    Matrix Transpose: A[i,j] -> AT[j,i]
    Handles both NumPy arrays AND lists per TensorTonic tests
    """
    # Convert list to NumPy array if needed (fixes 'list' object has no attribute 'shape')
    if not hasattr(A, 'shape'):
        A = np.array(A)
    
    n, m = A.shape           # n rows, m cols
    AT = np.zeros((m, n))    # New array: m rows, n cols
    
    for i in range(n):
        for j in range(m):
            AT[j, i] = A[i, j]  # A[i,j] -> AT[j,i]
    
    return AT
