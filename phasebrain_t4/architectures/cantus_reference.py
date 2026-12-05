"""CANTUS control reference, not a trainable language model.

Assumptions: supplied voice probabilities already encode distinct evidence masks;
JS divergence is the tension scalar, without a trained tension-type classifier.
The callbacks own the recurrent backbone, bottleneck and candidate selection.
"""
import math


def js_divergence(voices):
    if len(voices) != 3 or not voices[0]:
        raise ValueError('three nonempty voice distributions required')
    width = len(voices[0])
    if any(len(p) != width or any(not math.isfinite(x) or x < 0 for x in p)
           or not math.isclose(sum(p), 1.0, abs_tol=1e-8) for p in voices):
        raise ValueError('invalid distributions')
    mean = [sum(p[i] for p in voices) / 3 for i in range(width)]
    return sum(x * math.log(x / mean[i]) for p in voices
               for i, x in enumerate(p) if x > 0) / 3


def decide(voices, recurrent, select, cadence, low, high, budget):
    """Callbacks: recurrent(voices)->voices, select(voices)->token, cadence()->act.

    Only a medium tension runs the recurrent callback; unresolved medium and high
    tension both use the cadence. Thresholds are externally calibrated.
    """
    if not 0 <= low < high <= math.log(3) or budget < 0:
        raise ValueError('invalid control parameters')
    loops = 0
    tension = js_divergence(voices)
    while low < tension < high and loops < budget:
        voices = recurrent(voices)
        loops += 1
        tension = js_divergence(voices)
    if tension <= low:
        return {'action': 'publish', 'value': select(voices), 'loops': loops, 'tension': tension}
    return {'action': 'cadence', 'value': cadence(), 'loops': loops, 'tension': tension}
