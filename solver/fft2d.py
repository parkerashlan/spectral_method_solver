import cupy as cp
import numpy as np


def fft2d(
    f: np.ndarray,
    Nx: int,
    Ny: int,
    inverse: bool = False,
    dealias_mask: np.ndarray | None = None,
) -> np.ndarray:
    """FFT2D of a 2D or 3D array f in the direction specified by inverse.
    If inverse is False: real physical space --> complex frequency space
    If inverse is True: complex frequency space --> real physical space
    Note: For 3D arrays the time axis is assumed to be first.

    Args:
        f (xp.ndarray): 2D array to be Fourier transformed.
        inverse (bool, optional): If True, the inverse FFT is computed. Defaults to False.
        Nx (int): Number of grid points in the x direction.
        Ny (int): Number of grid points in the y direction.
        dealias_mask (xp.ndarray, optional): Mask to apply dealiasing. Defaults to None.

    Returns:
        g (np.ndarray): Real part of the Fourier transformed array.
    """
    # Returns either numpy or cupy module depending on type of f
    xp = cp.get_array_module(f)

    # Note: Able to use rfft2/irfft2 since all of my fields are real-valued
    # This saves on memory and computation time compared to fft2/ifft2.
    if not inverse:
        f = xp.asarray(f, dtype=xp.float64)
        g = xp.fft.rfft2(xp.real(f), axes=(-2, -1))  # , norm="forward")
        if dealias_mask is not None:
            g *= dealias_mask
    else:
        f = xp.asarray(f, dtype=xp.complex128)
        if dealias_mask is not None:
            h = f * dealias_mask
        else:
            h = f
        g = xp.fft.irfft2(h, s=(Ny, Nx), axes=(-2, -1))  # , norm="forward"))
    return g
