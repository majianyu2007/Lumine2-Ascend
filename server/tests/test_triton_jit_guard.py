"""CPU unit tests for runtime Triton specialization warmup & post-warmup JIT guard."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash.kernels import triton_jit_guard as guard


class _DummyCompilationOptions:
    def __init__(self, num_warps=4, num_stages=1, num_ctas=1):
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.num_ctas = num_ctas


class TritonJitGuardTests(unittest.TestCase):
    def setUp(self):
        self._saved_armed = guard._STATE.armed
        self._saved_strict = guard._STATE.strict
        guard.reset_guard(clear_seen=True)

    def tearDown(self):
        guard.reset_guard(clear_seen=True)
        guard._STATE.armed = self._saved_armed
        guard._STATE.strict = self._saved_strict

    def test_strict_guard_allows_seen_and_catches_new_even_on_disk_hit(self):
        # Warmup sees aligned drop_len (% 16 == 0)
        aligned_spec = "PTR:*fp8e4nv:16,n:i32:16,drop_len:i32:16,keep_len:i32:16|warps=8,stages=1,ctas=1,dev=0"
        guard.record_specialization("kernels.paged_kv._paged_slide_batch_kernel", aligned_spec, was_disk_hit=False)
        guard.record_specialization("kernels.paged_kv._paged_slide_batch_kernel", aligned_spec, was_disk_hit=True)

        arm_snap = guard.arm_guard(strict=True)
        self.assertEqual(arm_snap["warmup_specializations"], 1)
        self.assertEqual(arm_snap["warmup_jit_compiles"], 1)
        self.assertEqual(arm_snap["post_warmup_new_specializations"], 0)
        self.assertEqual(arm_snap["post_warmup_jit_compiles"], 0)

        # Re-encountering an already-warmed specialization key passes silently.
        guard.record_specialization("kernels.paged_kv._paged_slide_batch_kernel", aligned_spec, was_disk_hit=True)
        snap_ok = guard.snapshot()
        self.assertEqual(snap_ok["post_warmup_new_specializations"], 0)
        self.assertEqual(snap_ok["post_warmup_jit_compiles"], 0)

        # Newly introduced unaligned drop_len (drop_len % 16 != 0) MUST raise even on a warm disk cache hit.
        unaligned_spec = "PTR:*fp8e4nv:16,n:i32:16,drop_len:i32,keep_len:i32:16|warps=8,stages=1,ctas=1,dev=0"
        with self.assertRaises(RuntimeError) as ctx:
            guard.record_specialization(
                "kernels.paged_kv._paged_slide_batch_kernel", unaligned_spec, was_disk_hit=True
            )
        msg = str(ctx.exception)
        self.assertIn("Post-warmup Triton specialization triggered", msg)
        self.assertIn("_paged_slide_batch_kernel", msg)
        self.assertIn("drop_len:i32,", msg)
        self.assertIn("was_disk_hit=True", msg)

        health = guard.health_fields()
        self.assertEqual(health["post_warmup_new_specializations"], 1)
        self.assertEqual(health["post_warmup_jit_compiles"], 0)
        self.assertEqual(len(health["post_warmup_jit_events"]), 1)
        self.assertTrue(health["post_warmup_jit_events"][0]["was_disk_hit"])

    def test_nonstrict_counters_ringbuffer_cap_and_delta_fields(self):
        guard.arm_guard(strict=False)
        prev = guard.snapshot()
        self.assertEqual(guard.delta_fields(prev), {})

        for i in range(70):
            guard.record_specialization(
                f"dummy.kernel_{i}", f"n:i32:{i % 2}", was_disk_hit=(i % 3 == 0)
            )
        snap = guard.snapshot()
        self.assertEqual(snap["post_warmup_new_specializations"], 70)
        self.assertEqual(snap["post_warmup_jit_compiles"], sum(1 for i in range(70) if i % 3 != 0))
        self.assertEqual(len(snap["post_warmup_jit_events"]), 64)

        delta = guard.delta_fields(prev)
        self.assertEqual(delta["post_warmup_new_specializations"], 70)
        self.assertEqual(len(delta["post_warmup_jit_events"]), 64)

    def test_triton_hook_formats_divisibility_and_detects_cache_hit(self):
        import triton
        import triton.runtime.jit as t_jit

        guard.install_hooks()
        fake_fn = SimpleNamespace(
            arg_names=["P", "n", "drop_len", "TILE_ROWS"],
            fn=SimpleNamespace(__module__="mock_mod", __qualname__="_mock_slide_kernel"),
        )
        sig = {"P": "*fp8e4nv", "n": "i32", "drop_len": "i32", "TILE_ROWS": "constexpr"}
        consts = {(3,): 128}
        opts = _DummyCompilationOptions(num_warps=8, num_stages=1, num_ctas=1)

        had_do_compile = hasattr(t_jit.JITFunction, "_do_compile")
        real_orig = guard._STATE.orig_do_compile or getattr(t_jit.JITFunction, "_do_compile", None)
        try:
            def fake_underlying(fn_obj, key, signature, device, constexprs, options, attrs, warmup):
                triton.knobs.compilation.listener(src=None, metadata={}, metadata_group={}, times=None, cache_hit=bool(warmup))
                return "FAKE_COMPILED"

            t_jit.JITFunction._do_compile = fake_underlying
            guard._STATE.orig_do_compile = None
            guard._STATE.hooks_installed = False
            guard.install_hooks()
            wrapped_do_compile = t_jit.JITFunction._do_compile

            # Warmup aligned drop_len (% 16 == 0), cold compile (warmup=False => cache_hit=False)
            key_aligned = (1, [("*fp8e4nv", "D"), ("i32", "D"), ("i32", "D"), ("constexpr", 128)])
            attrs_aligned = {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]], (2,): [["tt.divisibility", 16]]}
            wrapped_do_compile(fake_fn, key_aligned, sig, 0, consts, opts, attrs_aligned, warmup=False)

            guard.arm_guard(strict=True)
            # Re-run aligned -> passes cleanly without raising
            wrapped_do_compile(fake_fn, key_aligned, sig, 0, consts, opts, attrs_aligned, warmup=True)

            # Unaligned drop_len (% 16 != 0), even with disk cache_hit=True -> caught!
            key_unaligned = (1, [("*fp8e4nv", "D"), ("i32", "D"), ("i32", ""), ("constexpr", 128)])
            attrs_unaligned = {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]], (2,): []}
            with self.assertRaises(RuntimeError) as ctx:
                wrapped_do_compile(fake_fn, key_unaligned, sig, 0, consts, opts, attrs_unaligned, warmup=True)
            self.assertIn("_mock_slide_kernel", str(ctx.exception))
            self.assertIn("drop_len:i32,", str(ctx.exception))
        finally:
            if had_do_compile:
                t_jit.JITFunction._do_compile = real_orig
            elif hasattr(t_jit.JITFunction, "_do_compile"):
                delattr(t_jit.JITFunction, "_do_compile")
            guard._STATE.orig_do_compile = real_orig
            guard._STATE.hooks_installed = False
            guard.install_hooks()


if __name__ == "__main__":
    unittest.main()
