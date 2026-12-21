"""SNN-native one-shot associative memory and local learning rules.

Provides Hebbian associative memory, pair-based STDP, and three-factor
reward-modulated STDP (R-STDP) synapses updated from local spike timing
without backpropagation.
"""

from spikeforge.memory.hebbian_synapse import HebbianSynapse
from spikeforge.memory.rstdp_synapse import RSTDPSynapse
from spikeforge.memory.stdp_synapse import STDPSynapse

__all__ = ["HebbianSynapse", "RSTDPSynapse", "STDPSynapse"]
