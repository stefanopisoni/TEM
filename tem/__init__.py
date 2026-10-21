"""TEM -- tensor-network error mitigation.

Reproduces and extends Filippov et al., arXiv:2307.11740: the noise channel of
a known circuit is inverted classically as a tensor network and applied to
IC-POVM measurement data, giving unbiased ideal expectation values at sampling
overhead gamma ~ e^{eps L} rather than PEC's e^{2 eps L}.

Status: V0, under construction.  The package is being extracted from the two
production scripts at the repository root, which remain the reference
implementation until the extraction is complete.  Modules present so far:

    basis       PTM / Liouville conventions, and `Representation` -- the basis
                carried on the phys-4 legs, with every primitive that depends
                on it (states, gate superoperators, MPOs, the pairing)
    channels    sparse Pauli-Lindblad noise and its exact analytic inverse;
                general channels given as MPOs (MPOChannel)
    circuit     noise-bearing layers, TFIM and RY-CZ builders
    observable  Pauli-sum observables
    map         the mitigation map: middle-out recursion, three routes
    povm        IC-POVM frames, tunable and validated
    estimator   per-shot shadow sampling, and exact xi moments
    reference   the arms TEM is compared against: dense statevector, PEC
    diagnostics truncation and frame checks as data, plus the weight readout
    sweep       the figure producer: tidy records, caching, both error bars
    paper       the published Fig. 3 configuration and the 111-rate tables
    plot        Fig. 3b/3c, drawn from a sweep record or a cached .npz
    weights     Pauli-weight and shadow-norm readout for phys-4 MPS objects
    b3          the paper's Eq. (B.3) double-averaging error protocol
    compress    explicit truncation policy (see the module docstring)
    stabiliser  the Fig. 4 Clifford experiment: brickwork circuits, Pauli
                propagation, and the closed forms the tensor network is
                checked against

Everything here is pure numpy except where quimb objects are passed in; there
is no qibo dependency anywhere in the package.
"""

from . import (basis, channels, circuit, observable, map, povm,
               estimator, reference, diagnostics, sweep, paper, plot,
               weights, b3, compress, stabiliser)
from .basis import Representation, PTM, VEC
from .channels import SPLGenerator, SPLChannel, MPOChannel
from .circuit import Circuit, Layer
from .observable import Observable
from .map import MitigationMap
from .povm import Frame, PauliFrame, SICFrame, paper_frame, PAPER_FRAME
from .estimator import MemoryBudget
from .sweep import SweepConfig, SweepPoint, trotter_sweep
from .paper import PAPER, PaperConfig
from .compress import (
    CompressionPolicy,
    CompressionPlan,
    EXACT,
    legacy_core,
    paper_appendix_p,
    exact_plan,
    clifford_plan,
)
from .stabiliser import SignedPauli

__version__ = "0.0.0"

__all__ = [
    "basis", "channels", "circuit", "observable", "map", "povm",
    "estimator", "reference", "diagnostics", "sweep", "paper", "plot",
    "weights", "b3", "compress", "stabiliser",
    "Representation", "PTM", "VEC",
    "SPLGenerator", "SPLChannel", "MPOChannel", "Circuit", "Layer", "Observable",
    "MitigationMap", "Frame", "PauliFrame", "SICFrame", "paper_frame",
    "PAPER_FRAME", "MemoryBudget",
    "SweepConfig", "SweepPoint", "trotter_sweep", "PAPER", "PaperConfig",
    "CompressionPolicy", "CompressionPlan", "EXACT",
    "legacy_core", "paper_appendix_p", "exact_plan", "clifford_plan",
    "SignedPauli",
]
