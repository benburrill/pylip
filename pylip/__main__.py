import pylip
import numpy as np


if __name__ == "__main__":
    from matplotlib import pyplot as plt
    size = 1025
    X,Y = np.meshgrid(np.linspace(-1,1, size), np.linspace(-1, 1, size))
    result = pylip.integrate(pylip.utils.phase_diff(np.exp(1j*np.arctan2(Y,X))*((Y!=0)|(X!=0))))
    plt.imshow(result)
    plt.show()
