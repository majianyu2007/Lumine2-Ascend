"""Device-phase MTP proposal temperatures, independent of target sampling.

Scale each proposal exactly once before drawing it, and retain those same logits
for acceptance/residual sampling. The phase is after its conditioning token.
The unit-temperature path returns the original tensor without allocation or
dtype conversion, preserving the established graph and sampling arithmetic.
"""
import torch

from sash.kernels.phase_temperature import temperature_from_env


def temperatures_from_env():
    return (temperature_from_env('MTP_REASONING_TEMPERATURE'),
            temperature_from_env('MTP_ACTION_TEMPERATURE'))


def scale_proposal(logits, reasoning_phase, reasoning_temperature,
                   action_temperature, *, preserve_zero_mass=False):
    """Return the actual q logits to use for both drawing and verification.

Configuration is static Python floats; reasoning_phase is a device bool scalar.
Full-vocabulary and compact-shortlist heads are supported. Hybrid dense heads
set preserve_zero_mass to retain their finite -1e30 off-shortlist sentinel even
if a large proposal temperature would otherwise give it nonzero probability.
"""
    if reasoning_temperature == action_temperature == 1.0:
        return logits
    if reasoning_temperature == action_temperature:
        temperature = reasoning_temperature
    else:
        temperature = torch.where(reasoning_phase, reasoning_temperature,
                                  action_temperature)
    scaled = logits.float() / temperature
    if preserve_zero_mass:
        scaled = scaled.masked_fill(logits == -1e30, -1e30)
    return scaled
