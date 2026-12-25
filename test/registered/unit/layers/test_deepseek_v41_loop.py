"""Exercise the experimental V4.1 loop without weights or GPU kernels."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.layer_boundary.residual import batch
from sglang.srt.layers.utils.deepseek_v41_loop import validate_execution
from sglang.srt.layers.utils.looped_layers import with_loop_windows
from sglang.srt.layers.utils.training_free_loop import (
    LoopConfig,
    parse_loop_config,
    stack_loop_for_model,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4_mhc import HcState
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _hf(**kwargs):
    return SimpleNamespace(
        **(
            dict(
                model_type="deepseek_v41",
                architectures=["DeepseekV4ForCausalLM"],
                num_hidden_layers=4,
                hc_pre_from_prev_sublayer=True,
                engram_layer_ids=[0],
                compress_ratios=[2, 2, 2, 0],
                kv_source_layer_ids=[0],
                index_source_layer_ids=[1],
                candidate_source_layer_id=1,
            )
            | kwargs
        )
    )


class _Layer(torch.nn.Module):
    def forward(
        self, positions, hidden_states, input_ids, forward_batch, input_ids_global
    ):
        state = hidden_states
        batch.stream_of(forward_batch).check(state)
        rows, pre = state.residual, state.pre
        state.release()
        forward_batch.calls.append(self.idx)
        forward_batch.cache[self.idx] = rows.clone()
        out = rows * 2 + pre.unsqueeze(-1)
        return batch.set_written(HcState(out, rows.mean(-1)), forward_batch)


class TestMhcLoop(unittest.TestCase):
    def test_requires_explicit_valid_window(self):
        config = parse_loop_config('{"start":2,"end":4,"experimental_mhc":true}')
        stack_loop_for_model(config, _hf())
        with self.assertRaises(NotImplementedError):
            stack_loop_for_model(LoopConfig(start=2, end=4), _hf())
        for change in (
            dict(model_type="deepseek_v4"),
            dict(hc_pre_from_prev_sublayer=False),
            dict(engram_layer_ids=[2]),
            dict(index_source_layer_ids=[2]),
            dict(kv_source_layer_ids=[3]),
            dict(candidate_source_layer_id=2),
            dict(compress_ratios=[0, 0, 4, 0]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                stack_loop_for_model(config, _hf(**change))

    def test_execution_guards(self):
        graph = SimpleNamespace(backend="disabled")
        decode_graph = SimpleNamespace(backend="disabled")
        cfg = SimpleNamespace(
            device="cuda",
            tp_size=1,
            ep_size=1,
            moe_a2a_backend="none",
            enable_layernorm_sp=False,
            pp_size=1,
            attn_cp_size=1,
            dcp_size=1,
            enable_prefill_cp=False,
            enable_hisparse=False,
            enable_return_indexer_topk=False,
            enable_return_routed_experts=False,
            enable_return_hidden_states=False,
            enable_encoder_swa_bounded_replay=False,
            enable_decoder_swa_bounded_replay=False,
            cuda_graph_config=SimpleNamespace(prefill=graph, decode=decode_graph),
        )
        with patch(
            "sglang.srt.runtime_context.get_platform",
            return_value=SimpleNamespace(is_cuda=True),
        ):
            validate_execution(cfg)
            cfg.tp_size = cfg.ep_size = 4
            validate_execution(cfg)
            for name, value in (
                ("ep_size", 1),
                ("moe_a2a_backend", "deepep"),
                ("enable_layernorm_sp", True),
                ("device", "cpu"),
                ("tp_size", 2),
                ("pp_size", 2),
                ("enable_prefill_cp", True),
                ("enable_return_hidden_states", True),
                ("enable_return_routed_experts", True),
                ("enable_encoder_swa_bounded_replay", True),
                ("enable_decoder_swa_bounded_replay", True),
            ):
                with patch.object(cfg, name, value), self.assertRaises(ValueError):
                    validate_execution(cfg)
            with patch.object(graph, "backend", "full"), self.assertRaises(ValueError):
                validate_execution(cfg)
            with patch.object(decode_graph, "backend", "full"):
                validate_execution(cfg)

    def test_reduce_once_per_pass_before_interpolation(self):
        from sglang.srt.layers.utils.looped_layers import LoopWindow
        from sglang.srt.models.deepseek_common.moe_transport import MoeFinalize
        from sglang.srt.models.deepseek_v4_boundary import ReadState

        for strategy, passes in (("first", 3), ("last", 3), ("last_iteration", 2)):
            fb = SimpleNamespace()
            cfg = LoopConfig(
                start=2, end=3, experimental_mhc=True, cache_strategy=strategy
            )
            rule = stack_loop_for_model(cfg, _hf()).rule
            update = SimpleNamespace(
                bind=None,
                is_plain_add=False,
                post=lambda out, state, **kw: HcState(
                    state.streams + out, state.streams.mean(-1)
                ),
            )

            def run_pass(live):
                rows = live.residual
                live.release()
                stream = batch.stream_of(fb)
                stream.write(ReadState(rows))
                return stream.record(MoeFinalize(partial=rows), update)

            x = torch.ones(2, 4, 3)
            # Four experts contribute x, 2x, 3x, 4x. Each Euler step takes
            # the midpoint of x and 11x. Never all-reduce the replicated x.
            with patch(
                "sglang.srt.layers.moe.utils.sum_post_experts_output",
                side_effect=lambda rows: rows * 10,
            ) as reduce:
                result = rule.run_window(
                    window=LoopWindow(start=2, end=3),
                    forward_batch=fb,
                    hidden_states=batch.set_written(HcState(x), fb),
                    run_pass=run_pass,
                )
            torch.testing.assert_close(result.residual, x * 36)
            self.assertEqual(reduce.call_count, passes)

    def test_streams_cache_and_exit_pre(self):
        for mode in ("block", "layer"):
            for strategy in ("first", "last", "last_iteration"):
                for beta in (0.0, 0.35, 1.0):
                    with self.subTest(mode=mode, strategy=strategy, beta=beta):
                        self._check(mode, strategy, beta)

    def _check(self, mode, strategy, beta):
        cfg = LoopConfig(
            start=2,
            end=4,
            mode=mode,
            cache_strategy=strategy,
            anchor_beta=beta,
            experimental_mhc=True,
        )
        modules = torch.nn.ModuleList([_Layer() for _ in range(4)])
        for i, layer in enumerate(modules):
            layer.idx = i
        stack = with_loop_windows(
            modules,
            stack_loop_for_model(cfg, _hf()),
            num_hidden_layers=4,
            start_layer=0,
            end_layer=4,
        )
        fb = SimpleNamespace(cache={})
        for step, n in enumerate((3, 1, 1, 1)):
            fb.forward_mode = ForwardMode.DECODE if step else ForwardMode.EXTEND
            fb.calls = []
            x = torch.arange(n * 6, dtype=torch.float32).reshape(n, 2, 3) + step
            pre = torch.full((n, 2), 0.5)
            live = batch.set_written(HcState(x, pre), fb)
            for i in (2, 3):
                live = stack[i](
                    positions=None,
                    hidden_states=live,
                    input_ids=None,
                    forward_batch=fb,
                    input_ids_global=None,
                )
            # Independent k=2 reference. Each pass uses the window's entry pre.
            for window in (((2, 3),) if mode == "block" else ((2,), (3,))):

                def run(rows):
                    weights = pre
                    cache = {}
                    for index in window:
                        cache[index] = rows
                        weights, rows = rows.mean(-1), 2 * rows + weights[..., None]
                    return rows, weights, cache

                first, p1, c1 = run(x)
                mid = (first + x) / 2
                second, p2, c2 = run(mid)
                result = torch.lerp((mid + second) / 2, first, beta)
                expected = {"first": c1, "last": run(result)[2], "last_iteration": c2}[
                    strategy
                ]
                for index in window:
                    torch.testing.assert_close(fb.cache[index], expected[index])
                    self.assertEqual(
                        fb.calls.count(index), 2 if strategy == "last_iteration" else 3
                    )
                pre = torch.lerp(p2, p1, beta)
                x = result
            torch.testing.assert_close(live.residual, x)
            torch.testing.assert_close(live.pre, pre)
            self.assertIsNone(batch.stream_of(fb).pending)
