TODO:

1. per layer noise;
2. try different circuits, like echo experiment? Or trotterized hamiltonian/stabilizers circuits like in tem paper?
3. Remove qibo dependence? Only needed to preint the circuit;
4. BD vs layers (vs direct/MPO method);
5. New report. What is still rough?
6. Ask to come up with a new version of the script, polished and reorganized as much as possible with respect to the previous implementation. Need to move to a library? Difference btw current script and tem_library_2?
7. PTM vs vectorized rho;
8. Double check how we are constructing the obs and state MPO. Like in the paper?
9. Is the light cone concept used somewhere? It should only enter for the exact simulation, not the TEM mitigation.
10. Integrate with cotengra to optimize the contraction order.
11. How many shots for good estimate?
12. BD compression in quimb via rsvd() in TEM paper, what about us?
13. When building M (either by r-l contractions or by the standalone MPO) do I invert each layer as an MPO and then contract ehem together, or I contract layers and then invert the final resulting MPO object (which already contains the MPO approximation)? In other words, which approximation comes first? Stacked layer compression or inversion? I believe I do the first. Is the inversion of each layer analytical (exact)? Explain in details.




--------------- beyond TEM paper -------------------

Think about Pauli-Liouville representation for the error channel as an MPO (photos).

------------------ tem_library_2 -------------------
Main comments:
1. It does not use quimb
2. It contract the TEM map M inner-put correctly (recursively). No state/obs evolution, but mitigation-operator-evolution.
3. However, no full-MPO structure, but 'compressed PTM' approach. (line 353, _compress_ptm). It treats the entire $4^n \times 4^n$ matrix as a single big block and performs an SVD across a single cut in the middle ($n/2$ qubits). Faster, but not scalable.
(CHECK THIS THIRD POINT)




18 June Meeting:

1. Non pauli noise --> non-clifford entangling gates?

2. Learn MPO for inverse noise channel: first task is to check that it is actually learnable in MPO form from 2 body MPOs in the following way. Initialize a random MPO, then make it positive definite, then construct from it the 2 body marginals (via contraction with isotropic tensor?)(Are they also automatically pos def? Should be). Then from the 2 body marginals try to build back the original positive MPO using DMRG optimization. This is just to check the learning is working from 2 body MPOs.

If this works, then move to a different task: From the same positive MPO, construct again the 2 body marginals (Are they also automatically pos def? Should be). Then invert them locally and try to learn the inverse of the MPO from the local inverses. Then contract with the original one and check how far from Id we are.
Then do it for an initial random MPO close to ID (so that the inversion is well conditioned because of the singular value).

Then also try to inject shot noise at the level of two body marginals to see if the learning is robust.


25 June talk with Ingo:

1. The full support-sector-preserving noise channel on N qubits features 10^N non-zero parameters (10^N = \sum_{k=0}^N \binom{N}{k}9^k). So the number of parameters is exp in N. In the corresponding block-diagonal PTM representation, there are N 3x3 blocks (one-body terms) + \binom{N}{2} 9x9 blocks (two-body terms).  These, together with the trivial 1x1 identity-block, are the ones probed from the 2 body marginals. Therefore, we only probe ~ N + N^2 parameters of the ~10^N total ones. This means that in order to 'learn' the full noise channel (or its inverse) we need some additional assumptions tu guess/fit the remaining exp(N) parameters. One way to do this is by using a low-rank MPO. We already assume to have an MPO core structures representing the exact block-diagonal PTM when contracted (something even stricter than BSTN - as BSTN are only particle-number/Pauli weight preserving, but we also have the sector preservation). But this is not enough in principle, as a learning routine would still be underparametrized with respect to the true channel. We then need to impose a low-rank structure (this might reflect some physical local property of the noise) so that the full noise channel becomes learnable via a DMRG/ALS-type routine from its 2-body marginalized MPOs.
2. Here I talked about the MPO for the noise channel but the same holds true for its inverse, which is what we are actually trying to learn. However, we won't have access to the full (true) noise channel (otherwise the problem would be already solved), so I need to test with some artificial (pos. def.) MPO to see if the inverse is also working, after we checked the interpolation itself works.
3. I need to read BSTN because this might be a case where we could just use that construction zeroing out aditional core entries. 