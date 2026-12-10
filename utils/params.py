from dataclasses import dataclass

import numpy as np

from solver.fft2d import fft2d


@dataclass
class Params:
    """
    Parameters for the FFT2DSolver class.

    Args:
        w0 (callable): Initial vorticity field.
        A0 (callable): Initial vector (magnetic) potential.
        Nx (int): Number of grid points in x direction.
        Ny (int): Number of grid points in y direction.
        Lx (float): Length of domain in x direction.
        Ly (float): Length of domain in y direction.
        dt (float): Time step.
        nt (int): Number of time steps.
        nt_save (int): Save a snapshot every nt_save time steps.
        save_steps (list[int], optional): Extra time step indices that are
            always saved, in addition to the regular nt_save snapshots.
        nu (float): Viscosity coefficient.
        eta (float): Magnetic resistivity coefficient.
        integrator (str): Time integrator: "ab2", "ab3" or "rk4" (ETD schemes),
            or "ab2-etd-approx" / "ab3-etd-approx" (integrating-factor approximation).
    """

    w0: callable
    A0: callable
    Nx: int
    Ny: int
    Lx: float
    Ly: float
    dt: float
    nt: int
    nt_save: int
    nu: float = 0.0001
    eta: float = 0.0001
    hyper: bool = False
    b0x: float = 0.0
    b0y: float = 0.0
    v0x: float = 0.0
    v0y: float = 0.0
    symm: bool = True
    integrator: str = "ab2"
    save_steps: list | None = None
    backend: str = "cpu"

    @staticmethod
    def get_xp(backend: str):
        if backend == "cpu":
            return np
        if backend == "gpu":
            import cupy as cp  # Only imported when a GPU run is requested

            return cp
        raise ValueError(f"Unknown backend {backend!r}; expected 'cpu' or 'gpu'")

    @property
    def xp(self):
        # Array module (numpy or cupy) for this run's backend.
        # A property, not an instance attribute, so it is not yielded by
        # __iter__ and never reaches make_metadata / _record_params.
        return self.get_xp(self.backend)

    def __post_init__(self):
        xp = self.xp  # Validates backend before any arrays are built

        if self.save_steps is not None:
            self.save_steps = np.unique(np.asarray(self.save_steps, dtype=int))
            if self.save_steps.size and (
                self.save_steps.min() < 0 or self.save_steps.max() >= self.nt
            ):
                raise ValueError(f"save_steps must be in [0, nt={self.nt})")

        # Create discrete grid
        if self.symm:
            self.x = xp.linspace(-0.5 * self.Lx, 0.5 * self.Lx, self.Nx, endpoint=False)
            self.y = xp.linspace(-0.5 * self.Ly, 0.5 * self.Ly, self.Ny, endpoint=False)
        else:
            self.x = xp.linspace(0, self.Lx, self.Nx, endpoint=False)
            self.y = xp.linspace(0, self.Ly, self.Ny, endpoint=False)
        self.x_grid, self.y_grid = xp.meshgrid(self.x, self.y)
        self.w = self.w0(self.x_grid, self.y_grid)
        self.A = self.A0(self.x_grid, self.y_grid)
        self.dx = self.Lx / self.Nx
        self.dy = self.Ly / self.Ny

        # Initialize wavenumbers
        # Note: Scaled by 2*pi to convert to angular wavenumbers of rad/length instead of cycles/length
        # This also means we don't need to use 1j * 2pi * kx when doing derivatives
        # Note: kx uses rfftfreq (not fftfreq) because fft2d uses rfft2/irfft2
        # under the hood, which only computes the non-redundant half of the
        # spectrum along the last transformed axis (Nx). All spectral-space
        # arrays (and therefore kx_grid/ky_grid) must match that (Ny, Nx//2+1)
        # shape or broadcasting will fail against the dealias mask, etc.
        self.kx = xp.fft.rfftfreq(self.Nx, self.Lx / self.Nx) * (2 * xp.pi)
        self.ky = xp.fft.fftfreq(self.Ny, self.Ly / self.Ny) * (2 * xp.pi)
        self.kx_grid, self.ky_grid = xp.meshgrid(self.kx, self.ky)
        self.k2 = self.kx_grid**2 + self.ky_grid**2
        self.k2_div = self.k2.copy()
        self.k2_div[0, 0] = 1.0e64  # Avoid division by zero
        # self.k2[0, 0] = 1.0e16  # Avoid division by zero

        # Implement 2/3 dealiasing rule
        self.kx_cut = (2 * xp.pi / self.Lx) * (self.Nx // 3)
        self.ky_cut = (2 * xp.pi / self.Ly) * (self.Ny // 3)
        self.dealias_mask = (xp.abs(self.kx_grid) < self.kx_cut) & (
            xp.abs(self.ky_grid) < self.ky_cut
        )

        self.Ahat = fft2d(
            self.A,
            Nx=self.Nx,
            Ny=self.Ny,
            inverse=False,
            dealias_mask=self.dealias_mask,
        )
        # Use k2 * Ahat since convention being used is -laplacian*A
        # TODO: Make shared Laplacian function that all code can use
        self.j = fft2d(
            self.k2 * self.Ahat,
            Nx=self.Nx,
            Ny=self.Ny,
            inverse=True,
            dealias_mask=self.dealias_mask,
        )

        self.cfl = None

        # Initialize viscosity
        # Del^2 or set it to the power, add setting for hyperviscosity
        if not self.hyper:
            self.res1 = xp.exp(-self.eta * self.k2 * self.dt)
            self.res2 = (1.0 - self.res1) / (self.eta * self.k2_div * self.dt)
            self.visc1 = xp.exp(-self.nu * self.k2 * self.dt)
            self.visc2 = (1.0 - self.visc1) / (self.nu * self.k2_div * self.dt)
        else:
            self.visc1 = xp.exp(-((self.k2 * (self.dx / xp.pi) ** 2) ** 4))
            self.visc2 = (1.0 + self.visc1) / 2.0

            self.res1 = xp.exp(-((self.k2 * (self.dx / xp.pi) ** 2) ** 4))
            self.res2 = (1.0 + self.res1) / 2.0

        # Exponential integrators (ab2, ab3, rk4) take z = L * dt for each field.
        # Hyperviscosity is applied as a spectral filter after each step instead.
        if not self.hyper:
            self.z_visc = -self.nu * self.k2 * self.dt
            self.z_res = -self.eta * self.k2 * self.dt
            self.visc_filter = None
            self.res_filter = None
        else:
            self.z_visc = xp.zeros_like(self.k2)
            self.z_res = xp.zeros_like(self.k2)
            self.visc_filter = xp.exp(-((self.k2 * (self.dx / xp.pi) ** 2) ** 4))
            self.res_filter = self.visc_filter.copy()

    def __iter__(self):
        return iter(vars(self).items())
