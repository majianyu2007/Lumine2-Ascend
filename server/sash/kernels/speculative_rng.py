"""Request-local residual/bonus RNG, independent of cache and RoPE positions.

PyTorch owns the request seed stream, so torch.manual_seed controls these draws
alongside draft proposals and acceptance uniforms. CUDA graph replay reads the
live seed/counter tensors; samplers advance the counter on device after use.
"""
import triton
import triton.language as tl


def begin_request(seed, counter):
    """Draw a fresh 63-bit key without a device-to-host transfer."""
    seed.random_(0, 2**63 - 1)
    counter.zero_()


@triton.jit
def open_uniform_zero(uniform):
    """Keep positive tl.rand values bit-exact; repair its zero endpoint only.

    Local Triton uses uint32 Philox words even for 64-bit offsets. Its signed
    fold maps words 0 and 0xffffffff to zero; the next atom is float32 bits
    0x2fffffff (the uint_to_uniform_float scale rounded to float32). Mapping
    only zero to that atom makes Gumbel noise finite without a new RNG draw.
    """
    return tl.where(uniform == 0, 4.6566125955216364e-10, uniform)


@triton.jit
def slot_uniform(SEED, COUNTER, slot, token, V: tl.constexpr,
                 DYNAMIC_SEED: tl.constexpr, HAS_COUNTER: tl.constexpr):
    seed = tl.load(SEED) if DYNAMIC_SEED else SEED
    if HAS_COUNTER:
        # Each (step, slot, vocabulary index) has a distinct Philox counter.
        # Keep both key and offset wide: truncating either to uint32 would make
        # long sessions or seeds differing in their high word share draws.
        step = tl.load(COUNTER).to(tl.uint64)
        offset = (step * 4 + slot.to(tl.uint64)) * V + token.to(tl.uint64)
        return open_uniform_zero(tl.rand(seed.to(tl.uint64), offset))
    else:
        # Existing seed-only callers retain their per-slot stream convention.
        return open_uniform_zero(tl.rand((seed.to(tl.uint64) + slot), token.to(tl.uint32)))
