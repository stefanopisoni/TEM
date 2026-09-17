"""The paper's own configuration for Fig. 3 of arXiv:2307.11740.

Everything an exact reproduction needs, as values rather than as edits to a
script header: the two published rate tables, the circuit parameters from the
Fig. 3(a) caption, the measurement protocol from the caption and Appendix B,
and the compression scheme from Appendix P.

The rate tables below are the paper's Tables I and II verbatim -- 111 rates
each, matching the "111 decoherence rates" the caption quotes for n = 10
(3n weight-1 plus 9(n-1) weight-2).  Qubits are indexed from 1 in the tables
and from 0 in the code; :func:`tem.channels.parse_rate_table` converts.

What cannot be reproduced bit for bit is the Monte-Carlo seed, which the paper
does not publish, so the finite-sample dots sit in different places.  The
circuit, the channels, the sampling distributions, the shot allocation and the
error formula are identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from . import channels as _ch
from . import circuit as _ci
from . import observable as _ob
from .compress import CompressionPlan, paper_appendix_p
from .povm import PAPER_FRAME, PauliFrame


#: Appendix O, Table I -- the SPL rates for the even-link cnot layers.
TABLE_I = """
X1 0.0007188384538
Y10 0.0010735326374
Z3Z4 0.0
X7X8 0.0006800975765
Y1 0.0026219497414
Z10 0.0009854359356
X4X5 0.0
X7Y8 0.0011992236472
Z1 0.0015496680743
X1X2 0.0004171448785
X4Y5 0.0004145140852
X7Z8 0.0010657734054
X2 0.0013697548210
X1Y2 0.0004000124513
X4Z5 0.0
Y7X8 0.0005693122825
Y2 0.0015972844218
X1Z2 0.0
Y4X5 0.0002399826614
Y7Y8 0.0000110333258
Z2 0.0026786081192
Y1X2 0.0013544305447
Y4Y5 0.0014391631248
Y7Z8 0.0005851477777
X3 0.0009840379484
Y1Y2 0.0006013215169
Y4Z5 0.0
Z7X8 0.0008180286985
Y3 0.0015345232914
Y1Z2 0.0001360847576
Z4X5 0.0
Z7Y8 0.0
Z3 0.0020274482252
Z1X2 0.0002374506778
Z4Y5 0.0
Z7Z8 0.0002920344835
X4 0.0010863884090
Z1Y2 0.0
Z4Z5 0.0011609124234
X8X9 0.0003609533666
Y4 0.0001065144408
Z1Z2 0.0
X5X6 0.0
X8Y9 0.0006946695859
Z4 0.0017631475265
X2X3 0.0
X5Y6 0.0020571240593
X8Z9 0.0011090370933
X5 0.0
X2Y3 0.0014591789675
X5Z6 0.0
Y8X9 0.0004346218145
Y5 0.0
X2Z3 0.0001143396436
Y5X6 0.0011758015780
Y8Y9 0.0
Z5 0.0015495526495
Y2X3 0.0003231157903
Y5Y6 0.0003494956822
Y8Z9 0.0001599411535
X6 0.0
Y2Y3 0.0003047123740
Y5Z6 0.0005244052712
Z8X9 0.0006980513828
Y6 0.0023902359479
Y2Z3 0.0009723767925
Z5X6 0.0003472416886
Z8Y9 0.0
Z6 0.0010958132238
Z2X3 0.0009163673808
Z5Y6 0.0002517186965
Z8Z9 0.0013271429858
X7 0.0020257855184
Z2Y3 0.0014617357731
Z5Z6 0.0008080793202
X9X10 0.0009791413973
Y7 0.0021400855405
Z2Z3 0.0001052694463
X6X7 0.0004431773843
X9Y10 0.0011589174283
Z7 0.0005788805915
X3X4 0.0007171705339
X6Y7 0.0000341754743
X9Z10 0.0001831596684
X8 0.0019446767565
X3Y4 0.0004325833089
X6Z7 0.0002432753686
Y9X10 0.0003006216905
Y8 0.0014794883469
X3Z4 0.0017211740069
Y6X7 0.0009004397971
Y9Y10 0.0004491016202
Z8 0.0004834382590
Y3X4 0.0010317935262
Y6Y7 0.0
Y9Z10 0.0010136247483
X9 0.0014522106481
Y3Y4 0.0007849610247
Y6Z7 0.0008233462545
Z9X10 0.0010611984571
Y9 0.0009070535380
Y3Z4 0.0009968302758
Z6X7 0.0007495748739
Z9Y10 0.0
Z9 0.0023264494057
Z3X4 0.0
Z6Y7 0.0007152515147
Z9Z10 0.0012903240539
X10 0.0006858528793
Z3Y4 0.0002774239964
Z6Z7 0.0012941373561
"""

#: Appendix O, Table II -- the SPL rates for the odd-link cnot layers.
TABLE_II = """
X1 0.0
Y10 0.0017389696194
Z3Z4 0.0017425011303
X7X8 0.0007253097676
Y1 0.0014693600715
Z10 0.0026542233490
X4X5 0.0007077367641
X7Y8 0.0
Z1 0.0026627276453
X1X2 0.0004237835913
X4Y5 0.0002408123508
X7Z8 0.0004465530507
X2 0.0009620591518
X1Y2 0.0003630373210
X4Z5 0.0006666894811
Y7X8 0.0006274975328
Y2 0.0010564395207
X1Z2 0.0002848231897
Y4X5 0.0000454529163
Y7Y8 0.0
Z2 0.0009723465495
Y1X2 0.0
Y4Y5 0.0004523831237
Y7Z8 0.0006127668507
X3 0.0013388355933
Y1Y2 0.0
Y4Z5 0.0003603372457
Z7X8 0.0012447982973
Y3 0.0010427760033
Y1Z2 0.0005966276473
Z4X5 0.0
Z7Y8 0.0006178629978
Z3 0.0
Z1X2 0.0
Z4Y5 0.0002380569629
Z7Z8 0.0006609217767
X4 0.0023105048745
Z1Y2 0.0007309942553
Z4Z5 0.0004160620513
X8X9 0.0002185124723
Y4 0.0014919297884
Z1Z2 0.0000015157442
X5X6 0.0
X8Y9 0.0005693242109
Z4 0.0002082390859
X2X3 0.0015575541386
X5Y6 0.0011914765728
X8Z9 0.0007241280299
X5 0.0009261012701
X2Y3 0.0
X5Z6 0.0008437638617
Y8X9 0.0007282630750
Y5 0.0007442025724
X2Z3 0.0005837913797
Y5X6 0.0001668267636
Y8Y9 0.0010641609267
Z5 0.0023443828473
Y2X3 0.0001372174639
Y5Y6 0.0009173528423
Y8Z9 0.0001106725915
X6 0.0
Y2Y3 0.0001625124553
Y5Z6 0.0
Z8X9 0.0
Y6 0.0007993187098
Y2Z3 0.0009019187150
Z5X6 0.0010055930809
Z8Y9 0.0020606323308
Z6 0.0017095711268
Z2X3 0.0
Z5Y6 0.0000652947879
Z8Z9 0.0003172806200
X7 0.0006089087327
Z2Y3 0.0002304339894
Z5Z6 0.0007740090482
X9X10 0.0002306927820
Y7 0.0003111400198
Z2Z3 0.0000869601531
X6X7 0.0003856405199
X9Y10 0.0008086945582
Z7 0.0
X3X4 0.0008090860326
X6Y7 0.0017265374157
X9Z10 0.0014672289588
X8 0.0021851855014
X3Y4 0.0009637438292
X6Z7 0.0011718305575
Y9X10 0.0
Y8 0.0006081573813
X3Z4 0.0008743308693
Y6X7 0.0003206445689
Y9Y10 0.0009904281035
Z8 0.0010763953485
Y3X4 0.0002868450783
Y6Y7 0.0003806542922
Y9Z10 0.0002488933528
X9 0.0006056925257
Y3Y4 0.0013018963990
Y6Z7 0.0009424159528
Z9X10 0.0003356747248
Y9 0.0008321612132
Y3Z4 0.0000797314206
Z6X7 0.0005749526574
Z9Y10 0.0
Z9 0.0010019294656
Z3X4 0.0002635981122
Z6Y7 0.0009080912917
Z9Z10 0.0003655776749
X10 0.0
Z3Y4 0.0001441857959
Z6Z7 0.0012534980664
"""


@dataclass(frozen=True)
class PaperConfig:
    """The Fig. 3 setup, exactly as the paper specifies it."""

    n_qubits: int = 10
    n_trotter: int = 20
    measure_every: int = 4
    h: float = 1.0
    J: float = 0.5236
    dt: float = 0.5
    q_configs: int = 300               # basis configurations, Fig. 3 caption
    shots_per_config: int = 10_000
    frame: Tuple[float, float, float] = PAPER_FRAME
    tem_max_bond: int = 400            # Appendix P
    state_max_bond: int = 400
    exact_layer_bond: int = 4          # the provable bond of a layer MPO

    @property
    def total_shots(self) -> int:
        return self.q_configs * self.shots_per_config

    @property
    def measure_steps(self) -> Tuple[int, ...]:
        return tuple(range(0, self.n_trotter + 1, self.measure_every))

    def channels(self):
        """The two published noise models, as :class:`SPLChannel` objects."""
        return (_ch.parse_rate_table(TABLE_I),
                _ch.parse_rate_table(TABLE_II))

    def circuit(self, n_trotter=None):
        """The TFIM Trotter circuit, four noise-bearing sub-layers per step."""
        even, odd = self.channels()
        return _ci.tfim_trotter(self.n_qubits, n_trotter or self.n_trotter,
                                self.h, self.J, self.dt, even, odd)

    def observable(self):
        return _ob.global_z(self.n_qubits)

    def povm_frame(self) -> PauliFrame:
        return PauliFrame(self.frame)

    def compression(self, chi=None) -> CompressionPlan:
        """Appendix P: randomized SVD, cutoff 0, layer MPOs at their exact bond.

        ``chi`` overrides the map cap for a convergence study without
        rewriting the rest of the published configuration.
        """
        return paper_appendix_p(chi or self.tem_max_bond,
                                exact_bond=self.exact_layer_bond,
                                state_chi=self.state_max_bond)

    def gamma_pec_per_step(self) -> float:
        """(g_even g_odd)^2 -- one Trotter step applies each channel twice.

        Fig. 3c overlays gamma_PEC^t for PEC and its square root for TEM.
        """
        even, odd = self.channels()
        return (even.gamma_pec() * odd.gamma_pec()) ** 2


PAPER = PaperConfig()
