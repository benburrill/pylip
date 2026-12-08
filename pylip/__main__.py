import pylip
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

if __name__ == "__main__":
    from matplotlib import pyplot as plt
    size = 1025
    X,Y = np.meshgrid(np.linspace(-1,1, size), np.linspace(-1, 1, size))
    result = pylip.integrate(phase_diff(np.exp(1j*np.arctan2(Y,X))*((Y!=0)|(X!=0))))
    plt.imshow(result)
    plt.show()
