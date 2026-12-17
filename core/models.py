"""Typed configuration dataclasses with JSON serialization for IMCF Studio."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

DEFAULT_P_LIST: list[float] = [2.0, 1.5, 1.25, 1.15, 1.10]


def normalize_p_list(raw_list: list[Any] | tuple[Any, ...]) -> list[float]:
    """Return a clean descending continuation list with finite values > 1.0."""
    vals: set[float] = set()
    for item in raw_list:
        try:
            p = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(p) and p > 1.0:
            vals.add(p)
    if not vals:
        return list(DEFAULT_P_LIST)
    return sorted(vals, reverse=True)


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
    backend: str = "freefem"
    formulation: str = "v_p"
    u_eps: float = 1e-4
    u_switch_p: float = 1.15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SolverConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def validate_and_normalize(self) -> SolverConfig:
        """Validate numeric ranges and return a normalized copy of SolverConfig."""
        p_norm = normalize_p_list(self.p_list)
        eps = float(self.eps)
        tol = float(self.tol)
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("La regularización ε debe ser finita y > 0.")
        if not math.isfinite(tol) or tol <= 0.0:
            raise ValueError("La tolerancia tol debe ser finita y > 0.")
        max_iter = max(1, int(self.max_iter))
        nbnd = max(12, int(self.nbnd))
        n_inner = max(12, int(self.n_inner))
        adapt_passes = max(0, min(5, int(self.adapt_passes)))
        adapt_err = float(self.adapt_err)
        adapt_hmin = float(self.adapt_hmin)
        adapt_hmax = float(self.adapt_hmax)
        adapt_nbvx = max(500, int(self.adapt_nbvx))
        if not math.isfinite(adapt_err) or adapt_err <= 0.0:
            raise ValueError("El error objetivo de adaptmesh debe ser > 0.")
        if not math.isfinite(adapt_hmin) or adapt_hmin <= 0.0:
            raise ValueError("adapt_hmin debe ser > 0.")
        if not math.isfinite(adapt_hmax) or adapt_hmax <= adapt_hmin:
            raise ValueError(f"adapt_hmax ({adapt_hmax}) debe ser estrictamente mayor que adapt_hmin ({adapt_hmin}).")
        backend = str(self.backend or "freefem").strip()
        if backend not in {"freefem", "cpp_double", "cpp_dd"}:
            raise ValueError(f"Motor numérico no reconocido: {backend}")
        formulation = str(self.formulation or "v_p").strip()
        if formulation not in {"v_p", "u_direct"}:
            raise ValueError(f"Formulación no reconocida: {formulation}")
        u_eps = float(self.u_eps)
        if not math.isfinite(u_eps) or u_eps <= 0.0:
            raise ValueError("La regularización ε_u en modo u_p debe ser finita y > 0.")
        u_switch_p = float(self.u_switch_p)
        if not math.isfinite(u_switch_p) or not (1.0 < u_switch_p <= 2.0):
            raise ValueError("p de conmutación u_switch_p debe estar en (1, 2].")
        return SolverConfig(
            p_list=p_norm,
            eps=eps,
            tol=tol,
            max_iter=max_iter,
            nbnd=nbnd,
            n_inner=n_inner,
            adapt_passes=adapt_passes,
            adapt_err=adapt_err,
            adapt_hmin=adapt_hmin,
            adapt_hmax=adapt_hmax,
            adapt_nbvx=adapt_nbvx,
            backend=backend,
            formulation=formulation,
            u_eps=u_eps,
            u_switch_p=u_switch_p,
        )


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
    e0_extra: list[ShapeConfig] = field(default_factory=list)
    aniso: AnisoConfig = field(default_factory=lambda: AnisoConfig(kind="isotropic"))
    solver: SolverConfig = field(default_factory=SolverConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)

    def all_e0(self) -> list[ShapeConfig]:
        """Return ordered list of all interior obstacle components [e0, *e0_extra]."""
        return [self.e0, *self.e0_extra]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "omega": self.omega.to_dict(),
            "e0": self.e0.to_dict(),
            "e0_extra": [s.to_dict() for s in self.e0_extra],
            "aniso": self.aniso.to_dict(),
            "solver": self.solver.to_dict(),
            "plot": self.plot.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        raw_extra = data.get("e0_extra") or []
        extra = [ShapeConfig.from_dict(item) for item in raw_extra if isinstance(item, dict)]
        return cls(
            name=str(data.get("name", "Custom Run")),
            omega=ShapeConfig.from_dict(data.get("omega", {})),
            e0=ShapeConfig.from_dict(data.get("e0", {})),
            e0_extra=extra,
            aniso=AnisoConfig.from_dict(data.get("aniso", {})),
            solver=SolverConfig.from_dict(data.get("solver", {})),
            plot=PlotConfig.from_dict(data.get("plot", {})),
        )
