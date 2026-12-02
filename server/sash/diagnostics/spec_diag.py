"""Per-hop speculative-decode diagnostics; records nothing unless SPEC_DIAG=1.

The question this exists to answer: when a step's second or third draft is rejected,
is that the drafter's fault or the verifier's?

Those two have opposite fixes, and the acceptance number alone cannot tell them
apart.  For each step we keep the verifier's distribution p over the four positions,
the drafter's q over the three proposals, and three derived quantities:

  p_top1     max_x p(x) -- how much mass the verifier itself concentrates on one
             token.  A deterministic drafter cannot exceed this, and a sampled one
             cannot beat 1 - TV(p, q).
  q_top1     max_x q(x) -- how confident the drafter is.
  p_at_draft p(d) for the token the drafter actually proposed.  The single most
             direct number: if p(d) is low the drafter simply proposed an unlikely
             token; if p(d) is high but the step still failed, the issue is the
             rejection test or the q normalisation, not the drafter's ranking.
  argmax_agree  whether q's top-1 is p's top-1.  Cheap proxy for "the drafter would
             have been right if it were greedy".

If p_top1 at hops 2-3 sits near the measured acceptance, the verifier is the
ceiling and no drafter work can help -- the lever is the action temperature.  If
p_top1 is far above acceptance, the drafter is leaving that gap on the table.

Cost: four softmaxes over the vocabulary per step, plus one host transfer.  That
is milliseconds and it perturbs latency, so never quote timings from a run with
this enabled.  Acceptance is unaffected.
"""
from sash import config
import torch

ENABLED = config.get_bool("SPEC_DIAG")
STEPS = []


def enable():
    global ENABLED
    ENABLED = True


def reset():
    STEPS.clear()


def record(p_f, q_f, draft_ids, accepts, sampled):
    """Called from GraphExecutor.decode_step_spec4 after sampling."""
    if not ENABLED:
        return
    with torch.no_grad():
        p = p_f.float().softmax(-1)
        q = q_f.float().softmax(-1)
        slots = torch.arange(3, device=p.device)
        STEPS.append({
            "p_top1": p.max(-1).values.tolist(),
            "p_entropy": (-(p.clamp_min(1e-30).log() * p).sum(-1)).tolist(),
            "q_top1": q.max(-1).values.tolist(),
            "p_at_draft": p[slots, draft_ids.to(p.device)].tolist(),
            "argmax_agree": (p.argmax(-1)[:3] == q.argmax(-1)).tolist(),
            "drafts": [int(x) for x in draft_ids.tolist()],
            "p_argmax": p.argmax(-1)[:4].tolist(),
            "accepts": [int(x) for x in accepts],
            "sampled": [int(x) for x in sampled],
        })


def summary(steps=None):
    """Per-hop means, plus the ceiling each hop was measured against."""
    steps = STEPS if steps is None else steps
    if not steps:
        return {"steps": 0}
    out = {"steps": len(steps)}
    for hop in range(3):
        rows = [s for s in steps if len(s["accepts"]) > hop]
        # A hop is reached only if every earlier draft in the step was accepted.
        reached = [s for s in rows if all(s["accepts"][:hop])]
        if not reached:
            continue
        out[f"hop{hop + 1}"] = {
            "offered": len(reached),
            "accepted": sum(1 for s in reached if s["accepts"][hop]),
            "accept": sum(1 for s in reached if s["accepts"][hop]) / len(reached),
            "p_top1": _mean(r["p_top1"][hop] for r in reached),
            "p_entropy": _mean(r["p_entropy"][hop] for r in reached),
            "q_top1": _mean(r["q_top1"][hop] for r in reached),
            "p_at_draft": _mean(r["p_at_draft"][hop] for r in reached),
            "argmax_agree": _mean(float(r["argmax_agree"][hop]) for r in reached),
        }
    return out


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")
