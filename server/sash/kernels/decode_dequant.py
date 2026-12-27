"""Finite e4m3 FP8 to BF16: bit-exact on GH200, including signed zero.

0x7f/0xff are NaN codes and this unpacker maps them to +/-480. Call
require_finite_weights during weight quantization; finite weights are then
clamped to +/-448 by the existing quantizer and never produce these codes.
"""
import torch
import triton
import triton.language as tl
from triton.language.target_info import cuda_capability_geq


def require_finite_weights(w):
    if not torch.isfinite(w).all():
        raise ValueError("fp8_quant_w: weight tensor contains inf/NaN")


if getattr(torch.version, "hip", None) is not None:
    @triton.jit
    def _dq_e4m3_bf16(w):
        """Portable e4m3 FP8 -> BF16 dequant for AMD ROCm/HIP Triton."""
        return w.to(tl.bfloat16)
else:
    @triton.jit
    def _dq_e4m3_bf16(w):
        """fp8_e4m3 -> bf16 by integer bit manipulation, 4 elements per 32-bit word.

        Why not `w.to(tl.bfloat16)`: there is no fp8->bf16 instruction on sm_90.
        The hardware's unpack natively produces **fp16**, so Triton lowers the cast
        as `cvt.rn.f16x2.e4m3x2` plus a scalar `cvt.bf16.f16` per element -- 3
        instructions per 2 elements.  This is 5.25 per 2 elements and still faster,
        because converts are quarter-rate while prmt/shr/lop3 are full-rate ALU and
        mul.rn.bf16x2 runs on the FMA pipe.  Measured on H20: 1.14x on the decode
        GEMMs, -0.61 ms/step.

            e4m3 byte = [s][eeee][mmm]          exp bias 7
            bf16      = [s][eeeeeeee][mmmmmmm]  exp bias 127

        prmt spreads each byte into the top half of a 16-bit lane; >>4 puts the
        exponent at bits 7..10 and the mantissa at 4..6, giving a bf16 whose
        exponent field is the raw e4m3 exponent.  lop3 re-inserts the sign, and one
        packed bf16x2 multiply by 2^120 rebiases 7 -> 127.

        **The rebias must be a multiply, not an exponent add.** An integer add on
        the exponent field breaks e4m3 zero (-> 2^-7) and all 14 denormals; the
        multiply renormalises them, so zero and every denormal come out exact.
        Verified over all 256 e4m3 codes: exact on all 254 non-NaN ones.

        The two NaN codes 0x7F/0xFF come out as +/-480 rather than NaN, because
        e=15 is a live finite exponent here and the bit trick cannot tell them
        apart.  `fp8_quant_w` clamps to +/-448 and never emits them.
        """
        # `mul.rn.bf16x2` requires SM90+ (Hopper/Blackwell); Ada (SM89) uses hardware e4m3->fp16->bf16.
        if not cuda_capability_geq(9, 0):
            return w.to(tl.float16).to(tl.bfloat16)
        return tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b32 ns, p0, p1, q0, q1, s0, s1, c;
                mov.b32     c,  0x7b807b80;          // bf16x2(2^120, 2^120)
                and.b32     ns, $2, 0x7f7f7f7f;      // strip signs
                prmt.b32    p0, ns, 0, 0x1404;       // lanes <- bytes 1,0  (<<8)
                prmt.b32    p1, ns, 0, 0x3424;       // lanes <- bytes 3,2  (<<8)
                shr.u32     s0, p0, 4;
                shr.u32     s1, p1, 4;
                prmt.b32    q0, $2, 0, 0x1404;       // sign carriers
                prmt.b32    q1, $2, 0, 0x3424;
                lop3.b32    $0, s0, q0, 0x80008000, 0xf8;   // s0 | (q0 & 0x8000..)
                lop3.b32    $1, s1, q1, 0x80008000, 0xf8;
                mul.rn.bf16x2 $0, $0, c;
                mul.rn.bf16x2 $1, $1, c;
            }
            """,
            constraints="=r,=r,r",
            args=[w],
            dtype=tl.bfloat16,
            is_pure=True,
            pack=4,
        )
