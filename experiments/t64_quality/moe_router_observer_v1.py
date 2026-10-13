"""Read-only router observer for real T64CSHybrid training forwards.

Install only for sampled training forwards, never alter any checkpoint or the
pinned model module. All costly per-token CPU transfer happens after the
normal _route call. This captures actual trained router decisions when used
during a native WRX80 CUDA canary, not simulated router logit stress.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np
from experiments.t64_quality.moe_routing_diagnostics_v1 import allocation_stats,temporal_reuse

@dataclass
class RouterObserverV1:
    model: Any
    sequence_length: int
    n_sequences: int
    observed: list[dict[str,Any]] = field(default_factory=list)
    _original: Any = field(default=None,init=False,repr=False)
    _active: bool = field(default=False,init=False)

    def __enter__(self):
        if self._active or "_route" in self.model.__dict__:
            raise RuntimeError("router observer already installed or overwritten")
        if not self.model.cfg.use_moe or not self.model.training:
            raise RuntimeError("router observation requires active MoE training-mode forward")
        self._original=self.model._route
        def instrumented(router_id,hidden):
            idx,w,balance,z=self._original(router_id,hidden)
            if idx.ndim!=2 or idx.shape!=(self.sequence_length*self.n_sequences,self.model.cfg.top_k):
                raise RuntimeError("unexpected router token geometry")
            ids=idx.detach().cpu().numpy().copy()
            stats=allocation_stats(ids,self.model.cfg.num_experts,
                                   self.model.cfg.capacity_factor)
            reshaped=ids.reshape(self.n_sequences,self.sequence_length,self.model.cfg.top_k)
            # Adjacent decoding timesteps, never pretend concatenated independent
            # sequences share an expert cache. This is a proxy, not cart PI hits.
            preceding=reshaped[:,:-1,:].reshape(-1,self.model.cfg.top_k)
            following=reshaped[:,1:,:].reshape(-1,self.model.cfg.top_k)
            stats.update(router_id=int(router_id),
                next_position_selected_expert_reuse_proxy=round(temporal_reuse(preceding,following),6),
                balance_loss_this_router=round(float(balance.detach()),6),
                z_loss_this_router=round(float(z.detach()),6),
                unique_router_calls_observed_once=1)
            self.observed.append(stats)
            return idx,w,balance,z
        self.model._route=instrumented
        self._active=True
        return self

    def __exit__(self,ex_type,exc,tb):
        if self._active:
            del self.model._route
            self._active=False
        self._original=None

    def receipt(self)->dict[str,Any]:
        if self._active:
            raise RuntimeError("finish model forward and restore original route first")
        cfg=self.model.cfg
        observed=self.observed
        expected=cfg.n_steps if cfg.route_mode=="per_step" else cfg.n_groups*cfg.n_physical_layers
        if len(observed)!=expected or len(set(t["router_id"] for t in observed))!=expected:
            raise RuntimeError("router call count/identity does not match recurrence contract")
        total=len(observed)*cfg.top_k
        weighted_drops=sum(a["drop_count"] for a in observed)
        assigned=sum(a["total_assignments"] for a in observed)
        if assigned==0:raise RuntimeError("router captured zero decisions")
        actual=float(self.model.last_stats["expert_drop_frac"])
        predicted=weighted_drops/assigned
        # Tied routing for asymmetric loops may multiply each router's drops
        # by a different number of recurrent passes. In that case the simple
        # mean is *not* the actual training loss used by the model.
        per_step_drops=[]
        for g,loop_count in enumerate(cfg.group_loop_counts):
            for layer in range(cfg.n_physical_layers):
                router=g*cfg.n_physical_layers+layer
                r=next(v for v in observed if v["router_id"]==router)
                per_step_drops.extend([r["dropped_fraction"]]*loop_count)
        if cfg.route_mode=="per_layer":
            predicted_actual=sum(per_step_drops)/len(per_step_drops)
        else:
            predicted_actual=predicted
        if abs(predicted_actual-actual)>1e-5:
            raise RuntimeError("model expert-drop telemetry and observer disagree")
        return dict(schema="t64-actual-MoE-router-observer-v1",
            trained_router_decisions_observed=True,
            n_sequences=self.n_sequences,seq_len=self.sequence_length,
            model_training_mode=True,
            total_parameter_storage_not_effective_active_compute=True,
            route_mode=cfg.route_mode,route_calls=len(observed),
            route_calls_expected=expected,
            num_experts=cfg.num_experts,top_k=cfg.top_k,
            expert_capacity_factor=cfg.capacity_factor,
            observed_assignment_drop_fraction_weighted=round(predicted,7),
            model_reported_drop_fraction=round(actual,7),
            drop_derived_with_actual_recurrent_reuse=round(predicted_actual,7),
            average_expert_load_cv=round(float(np.mean([x["expert_load_cv"] for x in observed])),6),
            average_selected_entropy=round(float(np.mean([x["normalized_expert_selection_entropy"] for x in observed])),6),
            physical_PI_cache_hit_rate_measured=False,
            N64_real_model_decoder_measured=False,
            per_router=observed)
