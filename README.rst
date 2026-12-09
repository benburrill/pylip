pylip
=====

Python library for LIP integration algorithm implemented with moderngl.

For info see: https://github.com/benburrill/picoputt#lip-integration

Usage note: pylip expects a discrete difference field as opposed to a
gradient field, in the sense that the x components of the last column
and y components of last row should be 0, and the inverse is a first
order difference.

You'd expect based on that for trailing components to be ignored, but
due to a bug this currently isn't true for some grid sizes, so if you
want to use an arbitrary vector field, consider forcing the trailing
components to 0:

.. code:: python-console

    >>> d = np.ones((6, 6, 2))
    >>> pylip.integrate(d)
    array([[-6., -5., -4., -3., -2.,  0.],
           [-5., -4., -3., -2., -1.,  1.],
           [-4., -3., -2., -1.,  0.,  2.],
           [-3., -2., -1.,  0.,  1.,  3.],
           [-2., -1.,  0.,  1.,  2.,  4.],
           [ 0.,  1.,  2.,  3.,  4.,  6.]], dtype=float32)
    >>> # set trailing components to 0
    >>> d[:,-1,0] = 0
    >>> d[-1,:,1] = 0
    >>> pylip.integrate(d)
    array([[-5., -4., -3., -2., -1.,  0.],
           [-4., -3., -2., -1.,  0.,  1.],
           [-3., -2., -1.,  0.,  1.,  2.],
           [-2., -1.,  0.,  1.,  2.,  3.],
           [-1.,  0.,  1.,  2.,  3.,  4.],
           [ 0.,  1.,  2.,  3.,  4.,  5.]], dtype=float32)

For the purposes of phase unwrapping, ``pylip.utils.phase_diff``
(implemented in numpy, not on the GPU) is provided for convenience to
obtain a discrete phase difference field from a complex field, eg:

.. code:: python

    pylip.integrate(pylip.utils.phase_diff(np.exp(1j * phase)))
