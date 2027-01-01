"""Experimental TFL for DeepSeek V4.1 layers with only ordinary SWA writes."""

from sglang.srt.layers.utils.looped_layers import LayerCallContract, StackLoop
from sglang.srt.layers.utils.training_free_loop import (
    TrainingFreeLoop,
    anchored_euler,
    pinned_routing,
)


def validate_execution(cfg):
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_platform

    graphs = cfg.cuda_graph_config
    if cfg.device != "cuda" or not get_platform().is_cuda:
        raise ValueError("experimental_mhc requires CUDA")
    if (
        (cfg.tp_size, cfg.ep_size) not in ((1, 1), (4, 4))
        or cfg.moe_a2a_backend != "none"
        or cfg.enable_layernorm_sp
        or cfg.pp_size != 1
        or cfg.attn_cp_size != 1
        or cfg.dcp_size != 1
        or cfg.enable_prefill_cp
    ):
        raise ValueError(
            "experimental_mhc requires TP=EP=1 or TP=EP=4, PP=1, no MoE A2A, "
            "context parallelism or layernorm SP"
        )
    # Decode graphs capture the replays as ordinary layer calls. Prefill graphs
    # are not validated with the snapshot path yet.
    if graphs.prefill.backend != Backend.DISABLED:
        raise ValueError("experimental_mhc requires disabled prefill graphs")
    if (
        cfg.enable_hisparse
        or cfg.enable_return_routed_experts
        or cfg.enable_return_indexer_topk
        or cfg.enable_return_hidden_states
    ):
        raise ValueError("experimental_mhc does not support HiSparse or output capture")
    if cfg.enable_encoder_swa_bounded_replay or cfg.enable_decoder_swa_bounded_replay:
        raise ValueError("experimental_mhc requires disabling SWA bounded replay")


def make_mhc_loop(config, hf):
    # V4 and V4.1 share the runtime architecture. Never opt V4 in by name.
    if (
        getattr(hf, "model_type", None) != "deepseek_v41"
        or hf.architectures != ["DeepseekV4ForCausalLM"]
        or not hf.hc_pre_from_prev_sublayer
    ):
        raise ValueError("experimental_mhc requires DeepSeek V4.1 with lagged pre")
    if config.end > hf.num_hidden_layers:
        raise ValueError("experimental_mhc window past the last decoder layer")
    # Other layers read the existing sparse tables. Replaying a source could
    # overwrite compressor history or publish a different table to consumers.
    for i in range(config.start, config.end):
        if i in hf.engram_layer_ids:
            raise ValueError(f"experimental_mhc cannot replay Engram at layer {i}")
        if (
            hf.compress_ratios[i] not in (0, 1, 2)
            or i in hf.kv_source_layer_ids
            or i in hf.index_source_layer_ids
            or i == hf.candidate_source_layer_id
        ):
            raise ValueError(
                f"experimental_mhc cannot replay KV/index source layer {i}"
            )
    return StackLoop(rule=MhcLoop(config=config), contract=LayerCallContract())


class MhcLoop(TrainingFreeLoop, frozen=True, kw_only=True):
    def run_window(self, *, window, hidden_states, forward_batch, run_pass, layers=()):
        with pinned_routing(layers, self.config.pin_routing) as pin:
            return self._run_window(window, hidden_states, forward_batch, run_pass, pin)

    def _run_window(self, window, hidden_states, forward_batch, run_pass, pin):
        import torch

        from sglang.srt.layers.layer_boundary.residual import batch
        from sglang.srt.models.deepseek_v4_boundary import materialize
        from sglang.srt.models.deepseek_v4_mhc import HcState

        if window.hands_off_to_pp:
            raise NotImplementedError("mHC loop cannot hand off to PP")
        cfg = self.config
        # Materialize once, including any owed MoE sum. The first physical
        # read releases its HcState, so keep a private entry for replays.
        # The TP4/EP4 path replicates the streams. Complete the producer's
        # existing reduction before interpolation, with no sum on the streams.
        live = materialize(hidden_states, forward_batch)
        entry = batch.snapshot(live, forward_batch)
        first = materialize(run_pass(live), forward_batch)
        # Later passes reuse the routing this pass chose, when pinned.
        pin.check_recorded(entry.residual.shape[0])
        last_pre = first.pre

        def replay(rows):
            # Every iteration enters with the same upstream mixing weights:
            # the layers above the window, which produce them, do not rerun.
            state = batch.restore(entry.with_residual(rows), forward_batch)
            return materialize(run_pass(state), forward_batch)

        def evaluate(rows):
            nonlocal last_pre
            out = replay(rows)
            last_pre = out.pre
            return out.residual

        rows = anchored_euler(
            x0=entry.residual,
            first=first.residual,
            g=evaluate,
            k=cfg.k,
            anchor_beta=cfg.anchor_beta,
        )
        # No pass produced the blended rows, so blend the exit pre the same
        # way: beta 0 keeps the last pass's pre and beta 1 the first pass's.
        exit_pre = torch.lerp(last_pre, first.pre, cfg.anchor_beta)
        # A cache rewrite must not replace the selected iteration's pre.
        if cfg.cache_strategy != "last_iteration":
            replay(entry.residual if cfg.cache_strategy == "first" else rows)
        return batch.set_written(HcState(rows, exit_pre), forward_batch)
