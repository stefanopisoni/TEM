# %%
from qibo.models import QFT

# Create a QFT circuit with 15 qubits
circuit = QFT(15)
circuit.draw()

# Simulate final state wavefunction default initial state is |00>
final_state = circuit()

print(final_state)

# %%
import numpy as np
from qibo import Circuit, gates

circuit = Circuit(2)
circuit.add(gates.X(0))

# Add a measurement register on both qubits
circuit.add(gates.M(0, 1))

# Execute the circuit with the default initial state |00>.
result = circuit(nshots=100)
print(result.frequencies())

# %%
import time
import numpy as np
# from scipy import stats

# import qibo
from qibo import Circuit, gates, hamiltonians
from qibo.backends import construct_backend
# %%
# construct qibotn backend
quimb_backend = construct_backend(backend="qibotn", platform="quimb")

# set number of qubits
nqubits = 4

# set numpy random seed
np.random.seed(42)

quimb_backend.setup_backend_specifics(quimb_backend="jax", contractions_optimizer='auto-hq')
# %%
import qibo
print(qibo.__version__)
# %%
import platform
import jax
print(f"Architecture: {platform.machine()}")
print(f"JAX Devices: {jax.devices()}")

# %%
