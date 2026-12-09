import numpy as np

def phase_diff(psi):
    """Phase discrete difference field from complex field"""
    R = psi.real
    I = psi.imag

    dVdx = np.arctan2(
        I[:,1:]*R[:,:-1] - R[:,1:]*I[:,:-1],
        R[:,1:]*R[:,:-1] + I[:,1:]*I[:,:-1]
    )

    dVdy = np.arctan2(
        I[1:,:]*R[:-1,:] - R[1:,:]*I[:-1,:],
        R[1:,:]*R[:-1,:] + I[1:,:]*I[:-1,:]
    )

    result = np.zeros((*psi.shape, 2))

    result[:,:-1,0] = dVdx
    result[:-1,:,1] = dVdy

    return result
