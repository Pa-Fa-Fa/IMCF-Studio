"""Typed configuration dataclasses with JSON serialization for IMCF Studio."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ShapeConfig:
    """2D domain or obstacle shape configuration."""

    kind: str = "disk"  # disk | ellipse | rectangle | polygon | smooth_polygon | parametric | vertices
    cx: float = 0.0
    cy: float = 0.0
    r: float = 2.0
    rx: float = 2.0
    ry: float = 1.4
    width: float = 4.0
    height: float = 4.0
    n_sides: int = 6
    theta_deg: float = 0.0
    q_smooth: float = 10.0
    x_expr: str = "1.6*cos(t) + 0.25*cos(3*t)"
    y_expr: str = "1.4*sin(t) - 0.15*sin(3*t)"
    vertices: list[list[float]] = field(
        default_factory=lambda: [
            [-1.8, -1.5],
            [1.9, -1.6],
            [2.1, 0.8],
            [0.2, 2.0],
            [-1.9, 1.2],
        ]
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShapeConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class AnisoConfig:
    """Anisotropy Phi(g1, g2) configuration."""

    kind: str = "isotropic"  # isotropic | elliptic | crystal_smooth | symbolic
    a: float = 1.6
    b: float = 0.7
    theta_deg: float = 30.0
    n_sides: int = 6
    q: int = 8
    sigma: float = 0.05
    expr: str = "sqrt((g1**4 + g2**4)**(1/2) + 0.05**2 * (g1**2 + g2**2))"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnisoConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class SolverConfig:
    """Continuation, Newton-Armijo, and adaptmesh parameters."""

    p_list: list[float] = field(default_factory=lambda: [2.0, 1.5, 1.25, 1.15, 1.10])
    eps: float = 5e-10
    tol: float = 1e-11
    max_iter: int = 40
    nbnd: int = 120
    n_inner: int = 80
    adapt_passes: int = 1
    adapt_err: float = 0.008
    adapt_hmin: float = 0.003
    adapt_hmax: float = 0.10
    adapt_nbvx: int = 25000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SolverConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class PlotConfig:
    """Visualization and export options."""

    colormap: str = "turbo"
    auto_levels: bool = True
    t_min: float = 0.1
    t_max: float = 2.2
    n_contours: int = 16
    slice_angle_deg: float = 0.0
    export_svg: bool = True
    export_pdf: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlotConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class RunConfig:
    """Complete simulation configuration."""

    name: str = "Ejemplo 1: Discos concentricos"
    omega: ShapeConfig = field(
        default_factory=lambda: ShapeConfig(kind="disk", cx=0.0, cy=0.0, r=2.0)
    )
    e0: ShapeConfig = field(
        default_factory=lambda: ShapeConfig(kind="disk", cx=0.0, cy=0.0, r=0.5)
    )
    aniso: AnisoConfig = field(default_factory=lambda: AnisoConfig(kind="isotropic"))
    solver: SolverConfig = field(default_factory=SolverConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "omega": self.omega.to_dict(),
            "e0": self.e0.to_dict(),
            "aniso": self.aniso.to_dict(),
            "solver": self.solver.to_dict(),
            "plot": self.plot.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        return cls(
            name=str(data.get("name", "Custom Run")),
            omega=ShapeConfig.from_dict(data.get("omega", {})),
            e0=ShapeConfig.from_dict(data.get("e0", {})),
            aniso=AnisoConfig.from_dict(data.get("aniso", {})),
            solver=SolverConfig.from_dict(data.get("solver", {})),
            plot=PlotConfig.from_dict(data.get("plot", {})),
        )
