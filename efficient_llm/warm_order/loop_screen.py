"""Loop screen: dense baselines, loop mechanisms, AttnRes and their combinations.

Design and pre-registered decision rules: docs/LOOP_SCREEN_20261123.md (round 1)
and docs/LOOP_SCREEN2_20261123.md (round 2). All arms reuse the EmbeddingAnchor
embedding, native dense Block and shared tokenwise head, so only the depth
computation differs. Middle "path" names stored block identities; for loop arms
path[0] is the prelude, path[1:3] the looped core and path[3] the coda.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from efficient_llm.dot_pool.model import Block, Config as BlockConfig
from .embedding_anchor import EmbeddingAnchor

# blocks: stored blocks; loop: None|serial|memory|gated; mix: residual|attnres; var: variable passes
SPECS = {
    'dense4': dict(blocks=4, loop=None, mix='residual', var=False, steps=12288),
    'dense4_2x': dict(blocks=4, loop=None, mix='residual', var=False, steps=24576),
    'dense8': dict(blocks=8, loop=None, mix='residual', var=False, steps=12288),
    'serial': dict(blocks=4, loop='serial', mix='residual', var=False, steps=12288),
    'memory': dict(blocks=4, loop='memory', mix='residual', var=False, steps=12288),
    'gated': dict(blocks=4, loop='gated', mix='residual', var=False, steps=12288),
    'gated_var': dict(blocks=4, loop='gated', mix='residual', var=True, steps=12288),
    'attnres': dict(blocks=4, loop=None, mix='attnres', var=False, steps=12288),
    # round 2
    'memory_var': dict(blocks=4, loop='memory', mix='residual', var=True, steps=12288),
    'memory_2x': dict(blocks=4, loop='memory', mix='residual', var=False, steps=24576),
    'loop_attnres': dict(blocks=4, loop='serial', mix='attnres', var=False, steps=12288),
    'loop_attnres_var': dict(blocks=4, loop='serial', mix='attnres', var=True, steps=12288),
    'attnres8': dict(blocks=8, loop=None, mix='attnres', var=False, steps=12288),
    'attnres_2x': dict(blocks=4, loop=None, mix='attnres', var=False, steps=24576),
    # round 4: per-token random depth during training (copy-through, docs/LOOP_SCREEN4_20261123.md)
    'loop_attnres_tokvar': dict(blocks=4, loop='serial', mix='attnres', var='token', steps=12288),
    'gated_tokvar': dict(blocks=4, loop='gated', mix='residual', var='token', steps=12288),
    'loop_attnres_2x': dict(blocks=4, loop='serial', mix='attnres', var=False, steps=24576),
    'dense8_2x': dict(blocks=8, loop=None, mix='residual', var=False, steps=24576),
    # scale round (docs/SCALE_ROUND_20261123.md): 4x data, rows extend into the other seed's array
    'loop_attnres_4x': dict(blocks=4, loop='serial', mix='attnres', var=False, steps=49152),
    'attnres_4x': dict(blocks=4, loop=None, mix='attnres', var=False, steps=49152),
    'attnres8_4x': dict(blocks=8, loop=None, mix='attnres', var=False, steps=49152),
    'dense8_4x': dict(blocks=8, loop=None, mix='residual', var=False, steps=49152),
    'dense4_4x': dict(blocks=4, loop=None, mix='residual', var=False, steps=49152),
    # dynamic AttnRes (docs/MOE_DYN_ROUND_20261123.md): token-dependent depth queries, zero-init delta
    'dynattn': dict(blocks=4, loop=None, mix='attnres', var=False, steps=12288, dyn=True),
    'dynattn8': dict(blocks=8, loop=None, mix='attnres', var=False, steps=12288, dyn=True),
    'loop_dynattn': dict(blocks=4, loop='serial', mix='attnres', var=False, steps=12288, dyn=True),
    # token-level MoE in the loop line (docs/MOE_LOOP_ROUND_20261123.md): the MLPs of the listed stored
    # blocks become 8 x FF/2 experts, Mixtral top-2, shared across loop passes; bounded dynamic AttnRes
    'attnres_moe': dict(blocks=4, loop=None, mix='attnres', var=False, steps=12288, moe=(1, 2)),
    'loop_attnres_moe': dict(blocks=4, loop='serial', mix='attnres', var=False, steps=12288, moe=(1, 2)),
    'dense4_moe': dict(blocks=4, loop=None, mix='residual', var=False, steps=12288, moe=(1, 2)),
    'attnres8_moe': dict(blocks=8, loop=None, mix='attnres', var=False, steps=12288, moe=(1, 2, 3, 4, 5, 6)),
    'dynattn_tanh': dict(blocks=4, loop=None, mix='attnres', var=False, steps=12288, dyn='tanh'),
    # MoE variants (docs/MOE_VARIANTS_20261123.md): per-pass routers in the loop core (experts shared),
    # finer experts (16 x FF/4, top-4) and a DeepSeek-style shared expert (FF/2 + 8 x FF/4 top-2)
    'loop_attnres_moe_pr': dict(blocks=4, loop='serial', mix='attnres', var=False, steps=12288, moe=(1, 2), moe_pass=3),
    'attnres_moe16': dict(blocks=4, loop=None, mix='attnres', var=False, steps=12288, moe=(1, 2),
                          moe_k=16, moe_top=4, moe_ffdiv=4),
    'attnres_moe_shared': dict(blocks=4, loop=None, mix='attnres', var=False, steps=12288, moe=(1, 2),
                               moe_ffdiv=4, moe_shared=True),
    # MoE at 4x data (docs/MOE_SCALE_20261123.md)
    'attnres_moe_4x': dict(blocks=4, loop=None, mix='attnres', var=False, steps=49152, moe=(1, 2)),
    'loop_attnres_moe_4x': dict(blocks=4, loop='serial', mix='attnres', var=False, steps=49152, moe=(1, 2)),
    'attnres8_moe_4x': dict(blocks=8, loop=None, mix='attnres', var=False, steps=49152, moe=(1, 2, 3, 4, 5, 6)),
    # token-level DOT (docs/DOT_TOKEN_20261123.md): library of the 4 stored blocks, T steps per token
    'dot_route_t8': dict(blocks=4, loop=None, mix='dot', var=False, steps=12288, dot=dict(steps=8, mode='route', residual='multi')),
    'dot_fixed_t8': dict(blocks=4, loop=None, mix='dot', var=False, steps=12288, dot=dict(steps=8, mode='fixed', residual='multi')),
    'dot_random_t8': dict(blocks=4, loop=None, mix='dot', var=False, steps=12288, dot=dict(steps=8, mode='random', residual='multi')),
    'dot_route_res_t8': dict(blocks=4, loop=None, mix='dot', var=False, steps=12288, dot=dict(steps=8, mode='route', residual='plain')),
    'dot_route_t4': dict(blocks=4, loop=None, mix='dot', var=False, steps=12288, dot=dict(steps=4, mode='route', residual='multi')),
    # DOT sandwich, token-level router, no warm-up (docs/DOT_SANDWICH_20261123.md): T=block 0, middles 1..3, depth 3
    'sw_route': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                     sandwich=dict(depth=3, mode='route', residual='plain', recipient=True)),
    'sw_fixed': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                     sandwich=dict(depth=3, mode='fixed', residual='plain', recipient=True)),
    'sw_random': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                      sandwich=dict(depth=3, mode='random', residual='plain', recipient=True)),
    'sw_route_noid': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                          sandwich=dict(depth=3, mode='route', residual='plain', recipient=False)),
    'sw_route_multi': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                           sandwich=dict(depth=3, mode='route', residual='multi', recipient=True)),
    # router-training variants (user, 23 Nov 22:20 SGT): RL with explore/exploit, and try-every-module labels
    'sw_rl': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                  sandwich=dict(depth=3, mode='rl', residual='plain', recipient=True)),
    'sw_cf': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                  sandwich=dict(depth=3, mode='cf', residual='plain', recipient=True)),
    # a04 (docs/DOT_SANDWICH_20261123.md): routing as deviations from the fixed order, a larger middle library,
    # and stabilised versions of the user's two router-training ideas
    'sw_prior': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                     sandwich=dict(depth=3, mode='route', residual='plain', recipient=True, prior=True)),
    'sw6_route': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                      sandwich=dict(depth=3, mode='route', residual='plain', recipient=True, middles=6)),
    'sw6_prior': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                      sandwich=dict(depth=3, mode='route', residual='plain', recipient=True, middles=6, prior=True)),
    'sw_cf_soft': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                       sandwich=dict(depth=3, mode='cf', residual='plain', recipient=True, soft=True, balance=.1)),
    'sw_rl2': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                   sandwich=dict(depth=3, mode='rl', residual='plain', recipient=True, v2=True)),
    # a05 multi-path router training (user, 24 Nov): final-loss credit, several paths per token, bounded cost
    'sw_mpg': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                   sandwich=dict(depth=3, mode='mpg', residual='plain', recipient=True)),
    'sw_branch': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                      sandwich=dict(depth=3, mode='branch', residual='plain', recipient=True)),
    'sw_mpg_prior': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                         sandwich=dict(depth=3, mode='mpg', residual='plain', recipient=True, prior=True)),
    'sw_branch_prior': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                            sandwich=dict(depth=3, mode='branch', residual='plain', recipient=True, prior=True)),
    # a06 joint path + STOP policy (docs/DOT_STOP_SANDWICH_20261124.md): depth up to 4 middles
    'swst_dot_l02': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                         sandwich=dict(depth=4, mode='stop', residual='plain', recipient=True, lam=.02)),
    'swst_dot_l05': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                         sandwich=dict(depth=4, mode='stop', residual='plain', recipient=True, lam=.05)),
    'swst_fixed_l02': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                           sandwich=dict(depth=4, mode='stop', residual='plain', recipient=True, lam=.02, fixed_path=True)),
    'swst_budget_l02': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                            sandwich=dict(depth=4, mode='stop', residual='plain', recipient=True, lam=.02, budget=True)),
    'swst_route_d4': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                          sandwich=dict(depth=4, mode='stop', residual='plain', recipient=True, lam=0., stop=False)),
    'swst_fixed_d4': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                          sandwich=dict(depth=4, mode='stop', residual='plain', recipient=True, lam=0., stop=False,
                                        fixed_path=True)),
}
# a07 (25 Nov): the synthetic-benchmark recipe on language modelling (docs/DOT_SANDWICH_RECIPE_LM_20261125.md):
# tied sandwich trained at a random depth per step, measured at several depths and with per-token confidence halting
_LM_SW = dict(mode='stop', residual='plain', recipient=True, lam=0., stop=False)
SPECS.update({
    'swst_fixed_d4r': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                           sandwich=dict(_LM_SW, depth=4, fixed_path=True, rand_depth=(2, 6))),
    'swst_fixed_d4r8': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                            sandwich=dict(_LM_SW, depth=4, fixed_path=True, rand_depth=(2, 8))),
    'swst_loop1_d4r': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                           sandwich=dict(_LM_SW, depth=4, fixed_path=True, fixed_middle=0, rand_depth=(2, 6))),
    'swst_prior_d4gr': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                            sandwich=dict(_LM_SW, depth=4, prior=True, body_greedy=True, rand_depth=(2, 6))),
})
# t01 (25 Nov): DOT's T layer vs looped stacks without T, all with 4 stored blocks and 7 block applications at the
# trained depth (docs/DOT_T_VS_LOOPS_20261125.md)
SPECS.update({
    'swst_fixed_d3': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                          sandwich=dict(_LM_SW, depth=3, fixed_path=True)),
    'swst_fixed_d3r': dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288,
                           sandwich=dict(_LM_SW, depth=3, fixed_path=True, rand_depth=(2, 6))),
    'loop_cycle_d3': dict(blocks=4, loop=None, mix='schedule', var=False, steps=12288, schedule='cycle', depth=3),
    'loop_cycle_d3r': dict(blocks=4, loop=None, mix='schedule', var=False, steps=12288, schedule='cycle', depth=3,
                           rand_depth=(2, 6)),
    'loop_prc_d3': dict(blocks=4, loop=None, mix='schedule', var=False, steps=12288, schedule='prc', depth=3),
})
# f01 (25 Nov): improving fixed-order DOT; T gets per-recipient capacity or is made light
# (docs/DOT_FIXED_IMPROVE_20261125.md)
_F01 = dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288)
SPECS.update({
    'swst_fixed_d3_film': dict(_F01, sandwich=dict(_LM_SW, depth=3, fixed_path=True, film=True)),
    'swst_fixed_d3_lora': dict(_F01, sandwich=dict(_LM_SW, depth=3, fixed_path=True, lora_rank=32)),
    'swst_fixed_d3_fl': dict(_F01, sandwich=dict(_LM_SW, depth=3, fixed_path=True, film=True, lora_rank=32)),
    'swst_fixed_d4_light': dict(_F01, sandwich=dict(_LM_SW, depth=4, fixed_path=True, t_ff_div=4)),
    'swst_fixed_d4_lightf': dict(_F01, sandwich=dict(_LM_SW, depth=4, fixed_path=True, t_ff_div=4, film=True)),
})
# f02 (25 Nov, user: shrink T's width or heads): compact T so compute moves to the middles
# (docs/DOT_COMPACT_T_20261125.md)
_NT384 = dict(t_width=384, t_heads=6, t_kv=2, t_ff=1024)
_NT256 = dict(t_width=256, t_heads=4, t_kv=2, t_ff=704)
SPECS.update({
    'swst_d3_nt384': dict(_F01, sandwich=dict(_LM_SW, depth=3, fixed_path=True, **_NT384)),
    'swst_m4d4_nt384': dict(_F01, sandwich=dict(_LM_SW, depth=4, fixed_path=True, middles=4, **_NT384)),
    'swst_m4d5_nt384': dict(_F01, sandwich=dict(_LM_SW, depth=5, fixed_path=True, middles=4, **_NT384)),
    'swst_d3_nt256': dict(_F01, sandwich=dict(_LM_SW, depth=3, fixed_path=True, **_NT256)),
    'swst_m4d5_nt256': dict(_F01, sandwich=dict(_LM_SW, depth=5, fixed_path=True, middles=4, **_NT256)),
    'swst_d3_h4': dict(_F01, sandwich=dict(_LM_SW, depth=3, fixed_path=True, t_heads=4, t_kv=2)),
})
# f03 (25 Nov, user: share attention heads across layers instead of a separate T; also T as a nonlinear MLP only)
# (docs/DOT_SHARED_HEADS_20261125.md)
_SH = dict(blocks=4, loop=None, mix='schedule', var=False, steps=12288)
SPECS.update({
    'dense4_shrep': dict(_SH, schedule='dense', shared=dict(mode='replace')),
    'loop_cycle_d3_shrep': dict(_SH, schedule='cycle', depth=3, shared=dict(mode='replace')),
    'loop_cycle_d3_shcat': dict(_SH, schedule='cycle', depth=3, shared=dict(mode='concat')),
    'loop_cycle_d3_shvadd': dict(_SH, schedule='cycle', depth=3, shared=dict(mode='vadd')),
    'loop_cycle_d3_shoadd': dict(_SH, schedule='cycle', depth=3, shared=dict(mode='oadd')),
    'swst_fixed_d3_tmlp': dict(_F01, sandwich=dict(_LM_SW, depth=3, fixed_path=True, t_mlp=True)),
})
# f04 (25 Nov): MLP-only T confirmed and given the saved compute (one more middle step), FiLM on the MLP-only T, and
# a looped baseline with 8 block applications (dense4 twice, 53.5M MAC) (docs/DOT_TMLP_20261125.md)
SPECS.update({
    'swst_d4_tmlp': dict(_F01, sandwich=dict(_LM_SW, depth=4, fixed_path=True, t_mlp=True)),
    'swst_d3_tmlp_film': dict(_F01, sandwich=dict(_LM_SW, depth=3, fixed_path=True, t_mlp=True, film=True)),
    'loop_cycle_a8': dict(_SH, schedule='cycle', apps=8),
})
# f05 (25 Nov): depth scaling at matched compute - MLP-only T at depth 5 vs a 9-application loop, 4-head T at depth 4
# vs the 8-application loops, and the prelude-recurrent-coda loop at 8 applications (docs/DOT_DEPTH_SCALE_20261125.md)
SPECS.update({
    'swst_d5_tmlp': dict(_F01, sandwich=dict(_LM_SW, depth=5, fixed_path=True, t_mlp=True)),
    'swst_d4_h4': dict(_F01, sandwich=dict(_LM_SW, depth=4, fixed_path=True, t_heads=4, t_kv=2)),
    'loop_cycle_a9': dict(_SH, schedule='cycle', apps=9),
    'loop_prc_a8': dict(_SH, schedule='prc', apps=8),
})
# f06 (25 Nov): the depth curve one step further at matched compute (docs/DOT_DEPTH_SCALE_20261125.md, f06 section)
SPECS.update({
    'swst_d6_tmlp': dict(_F01, sandwich=dict(_LM_SW, depth=6, fixed_path=True, t_mlp=True)),
    'swst_d5_h4': dict(_F01, sandwich=dict(_LM_SW, depth=5, fixed_path=True, t_heads=4, t_kv=2)),
    'loop_cycle_a10': dict(_SH, schedule='cycle', apps=10),
    'loop_cycle_a11': dict(_SH, schedule='cycle', apps=11),
})
# f07 (25 Nov): learning-rate fairness at the deepest points - lower peak lr for the deep loops and for DOT alike
# (docs/DOT_LR_FAIRNESS_20261125.md)
SPECS.update({
    'loop_cycle_a11_lr05': dict(SPECS['loop_cycle_a11'], lr_scale=.5),
    'loop_cycle_a11_lr07': dict(SPECS['loop_cycle_a11'], lr_scale=.7),
    'loop_cycle_a9_lr05': dict(SPECS['loop_cycle_a9'], lr_scale=.5),
    'swst_d6_tmlp_lr05': dict(SPECS['swst_d6_tmlp'], lr_scale=.5),
    'swst_d6_tmlp_lr07': dict(SPECS['swst_d6_tmlp'], lr_scale=.7),
    'swst_d5_tmlp_lr05': dict(SPECS['swst_d5_tmlp'], lr_scale=.5),
})
# f08 (25 Nov): higher peak lr for both sides (DOT's best lr in f07 was at the 1.0 edge) (docs/DOT_LR_FAIRNESS_20261125.md)
SPECS.update({
    'loop_cycle_a11_lr14': dict(SPECS['loop_cycle_a11'], lr_scale=1.4),
    'loop_cycle_a11_lr20': dict(SPECS['loop_cycle_a11'], lr_scale=2.),
    'swst_d6_tmlp_lr14': dict(SPECS['swst_d6_tmlp'], lr_scale=1.4),
    'swst_d6_tmlp_lr20': dict(SPECS['swst_d6_tmlp'], lr_scale=2.),
})
# f09 (25 Nov, user: why is d6 not cheaper than dense8?): a narrower MLP-only T, so T costs a fraction of a block; target
# dense8's compute with half its parameters (docs/DOT_NARROW_TMLP_20261125.md)
SPECS.update({
    'swst_d6_tmlp_ff1024': dict(_F01, sandwich=dict(_LM_SW, depth=6, fixed_path=True, t_mlp=True, t_ff=1024)),
    'swst_d7_tmlp_ff512': dict(_F01, sandwich=dict(_LM_SW, depth=7, fixed_path=True, t_mlp=True, t_ff=512)),
    'swst_d6_tmlp_ff512': dict(_F01, sandwich=dict(_LM_SW, depth=6, fixed_path=True, t_mlp=True, t_ff=512)),
    'swst_d8_tmlp_ff512': dict(_F01, sandwich=dict(_LM_SW, depth=8, fixed_path=True, t_mlp=True, t_ff=512)),
})
# f10 (25 Nov, user: train with optimized attention as deep2shallow did on B200): fused implicit-causal SDPA without
# deterministic mode, checked against the MATH runs at lr x1.4, plus dense8 at lr x1.4 (docs/DOT_FAST_ATTN_20261125.md)
SPECS.update({
    'swst_d6_tmlp_lr14_fa': dict(SPECS['swst_d6_tmlp_lr14'], fast_attn=True),
    'loop_cycle_a11_lr14_fa': dict(SPECS['loop_cycle_a11_lr14'], fast_attn=True),
    'dense8_lr14': dict(SPECS['dense8'], lr_scale=1.4),
    'dense8_lr14_fa': dict(SPECS['dense8'], lr_scale=1.4, fast_attn=True),
})
# f11 (26 Nov): fused attention from now on; best-lr comparison of the narrow-T DOT against dense8
# (docs/DOT_VS_DENSE8_20261126.md)
SPECS.update({
    'swst_d7_tmlp_ff512_fa': dict(SPECS['swst_d7_tmlp_ff512'], fast_attn=True),
    'swst_d7_tmlp_ff512_lr14_fa': dict(SPECS['swst_d7_tmlp_ff512'], lr_scale=1.4, fast_attn=True),
    'swst_d8_tmlp_ff512_lr14_fa': dict(SPECS['swst_d8_tmlp_ff512'], lr_scale=1.4, fast_attn=True),
    'dense8_lr07_fa': dict(SPECS['dense8'], lr_scale=.7, fast_attn=True),
})
# f12 (26 Nov): twice the training tokens (24,576 steps) for the narrow-T DOT vs dense8 at their best lrs, fused
# attention, policy-free static path (docs/DOT_VS_DENSE8_2X_20261126.md)
SPECS.update({
    'swst_d7_tmlp_ff512_lr14_fa_2x': dict(SPECS['swst_d7_tmlp_ff512_lr14_fa'], steps=24576),
    'swst_d8_tmlp_ff512_lr14_fa_2x': dict(SPECS['swst_d8_tmlp_ff512_lr14_fa'], steps=24576),
    'dense8_fa_2x': dict(SPECS['dense8'], fast_attn=True, steps=24576),
    'dense8_lr07_fa_2x': dict(SPECS['dense8'], lr_scale=.7, fast_attn=True, steps=24576),
})
# f13 (26 Nov): equal-parameter baselines at twice the tokens - looped stacks without T and dense4 (fused attention)
# (docs/DOT_VS_LOOPS_2X_20261126.md)
SPECS.update({
    'loop_cycle_a8_fa_2x': dict(SPECS['loop_cycle_a8'], fast_attn=True, steps=24576),
    'loop_cycle_a8_lr14_fa_2x': dict(SPECS['loop_cycle_a8'], lr_scale=1.4, fast_attn=True, steps=24576),
    'loop_prc_a8_fa_2x': dict(SPECS['loop_prc_a8'], fast_attn=True, steps=24576),
    'dense4_fa_2x': dict(SPECS['dense4'], fast_attn=True, steps=24576),
})
# f14 (26 Nov, user: is T needed, and how do other looped models connect their loops?): T ablations (no recipient id,
# unshared T) and stronger looped baselines (Huginn-style input injection, ITT-style step encoding), at about the
# narrow-T DOT d7's compute, fused attention (docs/DOT_T_ABLATION_20261126.md)
_D7 = SPECS['swst_d7_tmlp_ff512_lr14_fa']
SPECS.update({
    'swst_d7_tmlp_ff512_noid_lr14_fa': dict(_D7, sandwich=dict(_D7['sandwich'], recipient=False)),
    'swst_d7_tmlp_ff512_unshared_lr14_fa': dict(_D7, sandwich=dict(_D7['sandwich'], t_unshared=True)),
    'loop_cycle_a7_inj_lr14_fa': dict(_SH, schedule='cycle', apps=7, inject=True, lr_scale=1.4, fast_attn=True),
    'loop_cycle_a8_step_lr14_fa': dict(_SH, schedule='cycle', apps=8, step_scale=True, lr_scale=1.4, fast_attn=True),
    'loop_cycle_a8_lr14_fa': dict(SPECS['loop_cycle_a8'], lr_scale=1.4, fast_attn=True),
})
# f15 (26 Nov): stable additive input injection for the loop; the unshared narrow T confirmed and at 2x tokens; narrow
# shared T-MLPs interleaved into a non-looped 8-block transformer (docs/DOT_F15_20261126.md)
_U = SPECS['swst_d7_tmlp_ff512_unshared_lr14_fa']
_M8 = dict(_F01, fast_attn=True, sandwich=dict(_LM_SW, depth=8, middles=8, fixed_path=True, t_mlp=True, t_ff=512))
SPECS.update({
    'loop_cycle_a8_injadd_fa': dict(_SH, schedule='cycle', apps=8, inject_add=True, fast_attn=True),
    'swst_d7_tmlp_ff512_unshared_lr14_fa_2x': dict(_U, steps=24576),
    'swst_m8d8_tmlp_ff512_fa': _M8,
    'swst_m8d8_tmlp_ff512_lr14_fa': dict(_M8, lr_scale=1.4),
})
# f16 (26 Nov): equal-compute wider-FFN controls - is the gain from interleaving narrow MLPs, or just more FFN?
# (docs/DOT_FFN_CONTROL_20261126.md)
SPECS.update({
    'dense8_ff2624_fa': dict(SPECS['dense8'], ff=2624, fast_attn=True),
    'loop_cycle_a8_ff2176_fa': dict(_SH, schedule='cycle', apps=8, ff=2176, fast_attn=True),
    'loop_cycle_a7_ff2624_fa': dict(_SH, schedule='cycle', apps=7, ff=2624, fast_attn=True),
    'swst_m8d8_tmlp_ff512_fa_2x': dict(SPECS['swst_m8d8_tmlp_ff512_fa'], steps=24576),
})
# f17 (26 Nov, user: compare with the other looped methods too, incl. Inkling 2 Mini): the 23 Nov Inkling-style loop
# arms re-run with the current recipe (fused attention, both seeds) as baselines for DOT (docs/DOT_VS_INKLING_20261126.md)
SPECS.update({
    'gated_fa': dict(SPECS['gated'], fast_attn=True),
    'memory_fa': dict(SPECS['memory'], fast_attn=True),
    'loop_attnres_fa': dict(SPECS['loop_attnres'], fast_attn=True),
    'attnres8_fa': dict(SPECS['attnres8'], fast_attn=True),
})
# f18 (26 Nov): DOT's narrow T on top of the Inkling-like loop + AttnRes (a component test) vs more loop passes; and the
# recipient id under shuffled middle order (docs/DOT_F18_20261126.md)
SPECS.update({
    'loop_attnres_t512_fa': dict(SPECS['loop_attnres'], attnres_t=512, fast_attn=True),
    'loop_attnres_p4_fa': dict(SPECS['loop_attnres'], passes=4, fast_attn=True),
    'swst_d7_tmlp_ff512_rand_lr14_fa': dict(_D7, sandwich=dict(_D7['sandwich'], random_order=True)),
    'swst_d7_tmlp_ff512_rand_noid_lr14_fa': dict(_D7, sandwich=dict(_D7['sandwich'], random_order=True, recipient=False)),
})
# f19 (26 Nov): the FULL published looped methods, ported exactly and checked against the official code
# (docs/FULL_LOOPED_METHODS_20261126.md; parity docs/results/full_methods_parity_20261126.json). Each method uses its
# own block, loop, loss, optimizer and schedule shape; lr_scale multiplies our peak 6e-4 (published peaks are for
# 100-1000x larger batches). Compute-matched arms: about 8 layer applications at inference.
_FULL = dict(blocks=4, loop=None, mix='full', var=False, steps=12288, fast_attn=True)
_HUGINN = dict(kind='huginn', prelude=1, core=2, coda=1)
_OURO = dict(kind='ouro', layers=4)
_MOR = dict(kind='mor', recursions=3)
SPECS.update({
    'huginn_r3': dict(_FULL, full=dict(_HUGINN, mean_recurrence=3, backprop=3)),
    'huginn_r3_lr05': dict(_FULL, lr_scale=.5, full=dict(_HUGINN, mean_recurrence=3, backprop=3)),
    'huginn_r32': dict(_FULL, full=dict(_HUGINN, mean_recurrence=32, backprop=8)),  # published r=32, k=8
    'ouro_t2': dict(_FULL, full=dict(_OURO, steps=2)),
    'ouro_t2_lr05': dict(_FULL, lr_scale=.5, full=dict(_OURO, steps=2)),
    'ouro_t4': dict(_FULL, full=dict(_OURO, steps=4)),  # published T_max = 4
    'mor_mc3': dict(_FULL, full=dict(_MOR, base_depth=3)),  # Middle-Cycle 1+3+1, capacities 1, 2/3, 1/3
    'mor_mc3_lr20': dict(_FULL, lr_scale=2., full=dict(_MOR, base_depth=3)),
    'mor_mc2': dict(_FULL, full=dict(_MOR, base_depth=2)),  # parameter-matched 1+2+1 (about 6 applications)
})
# f20 (26 Nov): f19's best lr (x1.0) sat at a bracket edge for every method: extend the bracket, plus Huginn at
# r_bar = 2 (training compute matched to ~8 applications; evaluated at r = 2 and r = 3)
SPECS.update({
    'huginn_r3_lr14': dict(_FULL, lr_scale=1.4, full=dict(_HUGINN, mean_recurrence=3, backprop=3)),
    'huginn_r3_lr20': dict(_FULL, lr_scale=2., full=dict(_HUGINN, mean_recurrence=3, backprop=3)),
    'huginn_r2': dict(_FULL, full=dict(_HUGINN, mean_recurrence=2, backprop=2)),
    'ouro_t2_lr14': dict(_FULL, lr_scale=1.4, full=dict(_OURO, steps=2)),
    'ouro_t2_lr20': dict(_FULL, lr_scale=2., full=dict(_OURO, steps=2)),
    'mor_mc3_lr07': dict(_FULL, lr_scale=.7, full=dict(_MOR, base_depth=3)),
    'mor_mc3_lr05': dict(_FULL, lr_scale=.5, full=dict(_MOR, base_depth=3)),
})
# f21 (26 Nov): Huginn still improves at x2.0 (edge): x2.8 / x4.0 and the training-compute-matched r_bar = 2 at x2.0;
# DOT d7 unshared T at x2.0 (its best so far x1.4) so both sides get the higher-lr check; seed-1 confirmations
SPECS.update({
    'huginn_r3_lr28': dict(_FULL, lr_scale=2.8, full=dict(_HUGINN, mean_recurrence=3, backprop=3)),
    'huginn_r3_lr40': dict(_FULL, lr_scale=4., full=dict(_HUGINN, mean_recurrence=3, backprop=3)),
    'huginn_r2_lr20': dict(_FULL, lr_scale=2., full=dict(_HUGINN, mean_recurrence=2, backprop=2)),
    'swst_d7_tmlp_ff512_unshared_lr20_fa': dict(_U, lr_scale=2.),
})
# f23 (26 Nov, local A100s): Huginn's block (sandwich norms + sqrt(d) embedding scale) in DOT d7 unshared T and in
# dense8, to separate a better block from the loop / T mechanism (docs/FULL_LOOPED_METHODS_20261126.md)
SPECS.update({
    'dense8_lr10_fa': dict(SPECS['dense8'], fast_attn=True),
    **{f'dense8_hb_lr{t}_fa': dict(SPECS['dense8'], huginn_block=True, lr_scale=v, fast_attn=True)
       for t, v in (('10', 1.), ('14', 1.4), ('20', 2.), ('28', 2.8))},
    **{f'swst_d7_tmlp_ff512_unshared_hb_lr{t}_fa': dict(_U, huginn_block=True, lr_scale=v)
       for t, v in (('10', 1.), ('14', 1.4), ('20', 2.), ('28', 2.8))},
    # unshared but very narrow T (t_ff 128): about 26.0M params and 49M MACs, both below Huginn (26.4M, ~57M)
    **{f'swst_d7_tmlp_ff128_unshared_hb_lr{t}_fa': dict(_U, sandwich=dict(_U['sandwich'], t_ff=128), huginn_block=True,
                                                         lr_scale=v) for t, v in (('14', 1.4), ('20', 2.))},
    # T ablation under the Huginn block: the plain cyclic loop over the same 4 blocks (8 applications, no T)
    **{f'loop_cycle_a8_hb_lr{t}_fa': dict(SPECS['loop_cycle_a8'], huginn_block=True, lr_scale=v, fast_attn=True)
       for t, v in (('14', 1.4), ('20', 2.))},
    # L9 (DOT-native, no Huginn block): only T re-standardizes the state (RMSNorm on T's output), blocks stay pre-norm;
    # with / without the sqrt(d) embedding scale; plus a shared normalized T trained at random depth (depth extension)
    **{f'swst_d7_tmlp_ff{w}_unshared_tn_lr{t}_fa': dict(_U, sandwich=dict(_U['sandwich'], t_ff=w), dot_t_norm=True,
                                                         emb_sqrt_d=True, lr_scale=v)
       for w in (128, 512) for t, v in (('14', 1.4), ('20', 2.))},
    # equal params AND equal inference compute to Huginn r3: depth 8, narrow unshared T, T-output norm + sqrt(d)
    'swst_d8_tmlp_ff128_unshared_tn_lr14_fa': dict(_U, sandwich=dict(_U['sandwich'], depth=8, t_ff=128), dot_t_norm=True,
                                                   emb_sqrt_d=True, lr_scale=1.4),
    'swst_d7_tmlp_ff512_unshared_tn_lr14_fa_2x': dict(_U, dot_t_norm=True, emb_sqrt_d=True, lr_scale=1.4, steps=24576),
    'swst_d8_tmlp_ff128_unshared_tn_lr14_fa_2x': dict(_U, sandwich=dict(_U['sandwich'], depth=8, t_ff=128), dot_t_norm=True,
                                                      emb_sqrt_d=True, lr_scale=1.4, steps=24576),
    # L18: T-norm-only ablation (no T MLP) and dense8 + sqrt(d) (fair dense control)
    **{f'swst_d8_tnorm_only_lr{t}_fa': dict(_U, sandwich=dict(_U['sandwich'], depth=8, t_ff=128), dot_t_norm=True,
                                           t_norm_only=True, emb_sqrt_d=True, lr_scale=v)
       for t, v in (('14', 1.4), ('20', 2.0))},
    **{f'dense8_sq_lr{t}_fa': dict(SPECS['dense8'], emb_sqrt_d=True, lr_scale=v, fast_attn=True)
       for t, v in (('10', 1.0), ('14', 1.4))},
    **{f'dense8_sq_lr{t}_fa_2x': dict(SPECS['dense8'], emb_sqrt_d=True, lr_scale=v, fast_attn=True, steps=24576)
       for t, v in (('10', 1.0), ('14', 1.4))},
    **{f'dense4_sq_lr{t}_fa': dict(SPECS['dense4'], emb_sqrt_d=True, lr_scale=v, fast_attn=True)
       for t, v in (('10', 1.0), ('14', 1.4))},  # L20: equal-params dense control with sqrt(d)
    # L21: does the T-output norm lower the cost of a flexible module order (f18: +0.14 at the canonical order)?
    'swst_d7_tmlp_ff512_oe_lr14_fa': dict(_D7, order_eval=True),  # fixed order, old recipe, also scored on 3 random orders
    'swst_d7_tmlp_ff512_tn_oe_lr14_fa': dict(_D7, dot_t_norm=True, emb_sqrt_d=True, order_eval=True),
    'swst_d7_tmlp_ff512_rand_tn_lr14_fa': dict(_D7, sandwich=dict(_D7['sandwich'], random_order=True), dot_t_norm=True,
                                               emb_sqrt_d=True),
    'swst_d7_tmlp_ff512_rand_tn_noid_lr14_fa': dict(_D7, sandwich=dict(_D7['sandwich'], random_order=True, recipient=False),
                                                    dot_t_norm=True, emb_sqrt_d=True),
    # L22: translator capacity vs the cost of a flexible order: T as wide as a block MLP (t_ff 2048)
    'swst_d7_tmlp_ff2048_tn_oe_lr14_fa': dict(_D7, sandwich=dict(_D7['sandwich'], t_ff=2048), dot_t_norm=True,
                                              emb_sqrt_d=True, order_eval=True),
    'swst_d7_tmlp_ff2048_rand_tn_lr14_fa': dict(_D7, sandwich=dict(_D7['sandwich'], t_ff=2048, random_order=True),
                                                dot_t_norm=True, emb_sqrt_d=True),
    # L23: 4x tokens (49152 steps): does DOT's edge over the equal-compute dense8 + sqrt(d) survive longer training?
    'swst_d7_tmlp_ff512_unshared_tn_lr14_fa_4x': dict(_U, dot_t_norm=True, emb_sqrt_d=True, lr_scale=1.4, steps=49152),
    'swst_d8_tmlp_ff128_unshared_tn_lr14_fa_4x': dict(_U, sandwich=dict(_U['sandwich'], depth=8, t_ff=128), dot_t_norm=True,
                                                      emb_sqrt_d=True, lr_scale=1.4, steps=49152),
    'dense8_sq_lr10_fa_4x': dict(SPECS['dense8'], emb_sqrt_d=True, lr_scale=1.0, fast_attn=True, steps=49152),
    # L24: recurrent DOT with Huginn's depth sampler and truncation (A: T(s); B: T(s, e); C: norm-only control)
    **{f'dotrec_{name}_lr{t}': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                    lr_scale=v, dotrec=dict(mean_recurrence=3, backprop=3, **cfg))
       for name, cfg in (('t384', dict(t='mlp', t_ff=384)), ('inj_t224', dict(t='mlp', t_ff=224, inject=True)),
                         ('norm', dict(t='norm')), ('t384_fullbp', dict(t='mlp', t_ff=384, full_backprop=True)))
       for t, v in (('14', 1.4), ('20', 2.0))},
    # L25 diagnostic: B trained at a fixed r = 3 with full backprop (cost of the random-depth recipe for DOT-R)
    'dotrec_inj_t224_fixed_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                       lr_scale=1.4, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=224,
                                                                 inject=True, fixed_r=True)),
    # L26: the same sampled depth sequence with full backprop for both (equal training compute again)
    'dotrec_inj_t224_fullbp_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                        lr_scale=1.4, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=224,
                                                                  inject=True, full_backprop=True)),
    'huginn_r3_lr28_fullbp': dict(_FULL, lr_scale=2.8, full=dict(_HUGINN, mean_recurrence=3, backprop=3, ablate=('full_bp',))),
    # local control for the claim "random depth costs DOT more than Huginn": Huginn trained at a fixed r = 3
    'huginn_r3_lr28_fixedr': dict(_FULL, lr_scale=2.8, full=dict(_HUGINN, mean_recurrence=3, backprop=3, ablate=('fixed_r',))),
    # L27: the full DOT (3 cycling middles, T512 seeing the embedding, T-norm + sqrt(d)) at Huginn's sampled depth,
    # full backprop; r -> 2 r + 2 applications (r = 3 is DOT d8's 8)
    **{f'dotfull_rand_inj_t512_lr{t}': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                           lr_scale=v, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=512,
                                                                   inject=True, full_backprop=True, layout='cycle3'))
       for t, v in (('10', 1.0), ('14', 1.4), ('20', 2.0))},
    # L28: wider translators in the same full DOT (user request): t_ff 1024 / 2048 (more params and compute than Huginn)
    **{f'dotfull_rand_inj_t{w}_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                          lr_scale=1.4, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=w,
                                                                    inject=True, full_backprop=True, layout='cycle3'))
       for w in (1024, 2048)},
    # L29 diagnostics (analysis only): D1 the full DOT at a fixed depth (r = 3 -> 8 applications, full backprop);
    # D2 the full DOT at Huginn's random depth with Huginn's sandwich blocks
    'dotfull_fixed_inj_t512_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                        lr_scale=1.4, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=512,
                                                                  inject=True, layout='cycle3', fixed_r=True)),
    'dotfull_rand_inj_t512_sw_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                          lr_scale=1.4, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=512,
                                                                    inject=True, full_backprop=True, layout='cycle3',
                                                                    sandwich_blocks=True)),
    # L30 (user idea): one translator per 2-layer block (Huginn's layout with T for the adapter), random or fixed depth
    **{f'dotpair_{mode}_inj_t512_lr{t}': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                             lr_scale=v, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=512,
                                                                     inject=True, layout='pair', **extra))
       for mode, extra in (('rand', dict(full_backprop=True)), ('fixed', dict(fixed_r=True)))
       for t, v in (('14', 1.4), ('20', 2.0))},
    # L31: GPT-2 style scaled init of the blocks' residual output projections (Huginn's blocks start near identity)
    'dotpair_rand_inj_t512_si_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                          lr_scale=1.4, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=512,
                                                                    inject=True, layout='pair', full_backprop=True,
                                                                    scaled_init=True)),
    'dotfull_rand_inj_t512_si_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                          lr_scale=1.4, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=512,
                                                                    inject=True, layout='cycle3', full_backprop=True,
                                                                    scaled_init=True)),
    # L32 (user idea): the original shared DOT translator (one T for all recipients + recipient code, as d7) at
    # Huginn's random depth with the embedding anchor, sized to Huginn's parameters: a wide one-hidden-layer T
    # (t_ff 750) vs a deeper two-hidden-layer T (576 x 2) at equal parameters
    **{f'dotshared_rand_{name}_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                          lr_scale=1.4, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', inject=True,
                                                                    full_backprop=True, layout='cycle3', shared_t=True,
                                                                    **cfg))
       for name, cfg in (('t750', dict(t_ff=750)), ('t576x2', dict(t_ff=576, t_hidden=2)), ('t512', dict(t_ff=512)))},
    # L33 (T improvements on the best layout, pair + scaled init): idea 1 anchor gate, idea 3 T sees the last change
    **{f'dotpair_rand_inj_t512_si_{name}_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288,
                                                    fast_attn=True, lr_scale=1.4,
                                                    dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=512,
                                                                inject=True, layout='pair', full_backprop=True,
                                                                scaled_init=True, **cfg))
       for name, cfg in (('gate', dict(anchor_gate=True)), ('delta', dict(delta=True)))},
    # L35 (user): the DOT ending vs Huginn's: (a) an unshared attention coda after T_out in place of the head FFN,
    # (c) no final T (the core pair's output goes straight to the DOT head FFN); both on DOT #1 (pair + scaled init)
    **{f'dotpair_rand_inj_t512_si_{name}_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288,
                                                    fast_attn=True, lr_scale=1.4,
                                                    dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=512,
                                                                inject=True, layout='pair', full_backprop=True,
                                                                scaled_init=True, **cfg))
       for name, cfg in (('coda', dict(coda=True)), ('not', dict(final_t=False)))},
    # L34 (user): one shared d7-style T + scaled init, and the 4x-token B200 batch (train 4x directly; the calibration
    # curve gives the whole trajectory): Huginn, DOT #1 (pair + init), DOT #2 (full + init), one-T DOT (+ init)
    'dotshared_rand_t512_si_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                        lr_scale=1.4, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=512,
                                                                  inject=True, full_backprop=True, layout='cycle3',
                                                                  shared_t=True, scaled_init=True)),
    # L27 companion: the same full DOT with Huginn's truncated backprop (gradients through the last 3 recurrences)
    'dotfull_rand_inj_t512_trunc_lr14': dict(blocks=4, loop=None, mix='dotrec', var=False, steps=12288, fast_attn=True,
                                             lr_scale=1.4, dotrec=dict(mean_recurrence=3, backprop=3, t='mlp', t_ff=512,
                                                                       inject=True, layout='cycle3')),
    'swst_d8_tnorm_only_lr14_fa_2x': dict(_U, sandwich=dict(_U['sandwich'], depth=8, t_ff=128), dot_t_norm=True,
                                          t_norm_only=True, emb_sqrt_d=True, lr_scale=1.4, steps=24576),
    'swst_d7_tmlp_ff256_unshared_tn_lr14_fa': dict(_U, sandwich=dict(_U['sandwich'], t_ff=256), dot_t_norm=True,
                                                   emb_sqrt_d=True, lr_scale=1.4),
    'swst_d7_tmlp_ff128_unshared_tn_nosc_lr14_fa': dict(_U, sandwich=dict(_U['sandwich'], t_ff=128), dot_t_norm=True,
                                                        lr_scale=1.4),
    'swst_d7_tmlp_ff512_tn_rand_lr14_fa': dict(_D7, sandwich=dict(_D7['sandwich'], rand_depth=(4, 10)), dot_t_norm=True,
                                               emb_sqrt_d=True),
    # L7: twice the training tokens (24576 steps) for the best DOT + Huginn block arms and Huginn
    'swst_d7_tmlp_ff128_unshared_hb_lr20_fa_2x': dict(_U, sandwich=dict(_U['sandwich'], t_ff=128), huginn_block=True,
                                                      lr_scale=2., steps=24576),
    'swst_d7_tmlp_ff512_unshared_hb_lr14_fa_2x': dict(_U, huginn_block=True, lr_scale=1.4, steps=24576),
    # shared T (24.8M non-embedding params, fewer than Huginn's 26.4M) with the Huginn block
    **{f'swst_d7_tmlp_ff512_hb_lr{t}_fa': dict(_D7, huginn_block=True, lr_scale=v)
       for t, v in (('10', 1.), ('14', 1.4), ('20', 2.))},
})
# f22 (26 Nov): Huginn component analysis, one component removed at a time from huginn_r3 at lr x2.0 (s0 3.9917,
# s1 4.0024), plus the last lr points (huginn_r3 x2.8 s1, huginn_r2 x2.8 s0)
SPECS.update({
    'huginn_r2_lr28': dict(_FULL, lr_scale=2.8, full=dict(_HUGINN, mean_recurrence=2, backprop=2)),
    'huginn_r3_lr28_2x': dict(_FULL, lr_scale=2.8, steps=24576, full=dict(_HUGINN, mean_recurrence=3, backprop=3)),
    'huginn_r2_lr28_2x': dict(_FULL, lr_scale=2.8, steps=24576, full=dict(_HUGINN, mean_recurrence=2, backprop=2)),
    **{f'huginn_r3_lr20_{a}': dict(_FULL, lr_scale=2., full=dict(_HUGINN, mean_recurrence=3, backprop=3, ablate=(a,)))
       for a in ('prenorm', 'adamw', 'zero_state', 'fixed_r', 'add_inject', 'no_emb_scale')},
})
# Synthetic DOT benchmark arms (docs/DOT_SYNTH_20261124.md); steps are set by the synthetic study.
_SYN = dict(blocks=4, loop=None, mix='sandwich', var=False, steps=0)
_SYN_SW = dict(mode='stop', residual='plain', recipient=True, context_credit=True, roll_rows=64)
SPECS.update({
    'syn_fixed_d4': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=0., stop=False, fixed_path=True)),
    'syn_fixed_d8': dict(_SYN, sandwich=dict(_SYN_SW, depth=8, lam=0., stop=False, fixed_path=True)),
    'syn_route_d8': dict(_SYN, sandwich=dict(_SYN_SW, depth=8, lam=0., stop=False)),
    'syn_stop_d8': dict(_SYN, sandwich=dict(_SYN_SW, depth=8, lam=.01)),
    'syn_stopfix_d8': dict(_SYN, sandwich=dict(_SYN_SW, depth=8, lam=.01, fixed_path=True)),
    'syn_budget_d8': dict(_SYN, sandwich=dict(_SYN_SW, depth=8, lam=.01, budget=True)),
    # s02: compute penalty only after half of training (the body first learns to use depth)
    'syn_stop_d8w': dict(_SYN, sandwich=dict(_SYN_SW, depth=8, lam=.01, lam_start=.5)),
    'syn_stopfix_d8w': dict(_SYN, sandwich=dict(_SYN_SW, depth=8, lam=.01, lam_start=.5, fixed_path=True)),
    'syn_budget_d8w': dict(_SYN, sandwich=dict(_SYN_SW, depth=8, lam=.01, lam_start=.5, budget=True)),
    # s05: equal trained depth 4 for routing vs fixed order; STOP at depth 4 (extended at inference)
    'syn_route_d4': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=0., stop=False)),
    'syn_stop_d4w': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=.01, lam_start=.5)),
    'syn_stopfix_d4w': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=.01, lam_start=.5, fixed_path=True)),
    # s06: routing with a fixed-order prior (+PRIOR_BETA logit on the fixed middle), no STOP
    'syn_prior_d4': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=0., stop=False, prior=True)),
    'syn_prior_d8': dict(_SYN, sandwich=dict(_SYN_SW, depth=8, lam=0., stop=False, prior=True)),
    # s07: prior routing trained at a random depth in [3, 6] each step (router steps beyond 4 reuse step 4's router)
    'syn_prior_d4r': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=0., stop=False, prior=True, rand_depth=(3, 6))),
    # s08: body on the greedy path, policy from separate sampled rollouts
    'syn_prior_d4g': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=0., stop=False, prior=True, body_greedy=True)),
    'syn_route_d4g': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=0., stop=False, body_greedy=True)),
    # s09: pure loop control (always middle 0) and the greedy-body prior router at depth 8 (opseq)
    'syn_loop1_d4': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=0., stop=False, fixed_path=True, fixed_middle=0)),
    'syn_prior_d8g': dict(_SYN, sandwich=dict(_SYN_SW, depth=8, lam=0., stop=False, prior=True, body_greedy=True)),
    # s10: random training depth 2..8 at lr 1e-3 (s07 tried 3..6 at lr 5e-4, where nothing trained): deeper inference
    # should stay safe (a fixed point once the chain end is reached), so convergence halting becomes possible
    'syn_prior_d4gr': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=0., stop=False, prior=True, body_greedy=True,
                                               rand_depth=(2, 8))),
    'syn_loop1_d4r': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=0., stop=False, fixed_path=True, fixed_middle=0,
                                              rand_depth=(2, 8))),
    'syn_fixed_d4r': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=0., stop=False, fixed_path=True, rand_depth=(2, 8))),
    # s11: the greedy-body router WITHOUT the fixed-order prior, random training depth
    'syn_route_d4gr': dict(_SYN, sandwich=dict(_SYN_SW, depth=4, lam=0., stop=False, body_greedy=True, rand_depth=(2, 8))),
})
DYN_RANK = 32
DYN_BOUND = .05  # dyn='tanh': per-element query delta bounded to +-0.05 (trained AttnRes queries ~0.004-0.02)
MOE_EXPERTS, MOE_TOP, MOE_FF_DIV, MOE_BALANCE = 8, 2, 2, .01
ARMS = ('dense4', 'dense4_2x', 'dense8', 'serial', 'memory', 'gated', 'gated_var', 'attnres')  # round 1
# L36 (user): the full DOT and the one-T DOT (both + scaled init) with M3 and its T replaced by an unshared coda
SPECS.update({a.replace('_si_', '_si_coda_'): dict(SPECS[a], dotrec=dict(SPECS[a]['dotrec'], cycle_coda=True))
              for a in ('dotfull_rand_inj_t512_si_lr14', 'dotshared_rand_t512_si_lr14')})

# L37: on DOT #1 + coda (L35a): no final T (coda reads the core pair's state directly), and the T-isolating ablation
# with a linear translator (Huginn's linear concat adapter, W [n(s), n(e)], in place of T's MLP)
SPECS['dotpair_rand_inj_t512_si_coda_not_lr14'] = dict(
    SPECS['dotpair_rand_inj_t512_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_t512_si_coda_lr14']['dotrec'], final_t=False))
SPECS['dotpair_rand_inj_lin_si_coda_lr14'] = dict(
    SPECS['dotpair_rand_inj_t512_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_t512_si_coda_lr14']['dotrec'], t='linear'))  # t_ff unused

# L39: Huginn under DOT's training recipe (AdamW, wd 0, our warmup-stable-decay schedule; f22 'adamw' ablation), the
# cleanest architecture-only control; x1.4 is DOT's LR, x2.0 the f22 point (-0.018 vs ELLISAdam there)
SPECS.update({f'huginn_r3_lr{n}_adamw': dict(SPECS['huginn_r3_lr28'], lr_scale=lr,
                                            full=dict(SPECS['huginn_r3_lr28']['full'], ablate=('adamw',)))
              for n, lr in (('14', 1.4),)})

# L40: the full DOT (three middles, four Ts, scaled init; best at 4x in L34) with an added attention coda after T_out in
# place of the head FFN; the cycle runs 2 r + 1 applications so attention applications stay Huginn's 2 r + 2
SPECS['dotfull_rand_inj_t512_si_coda3_lr14'] = dict(
    SPECS['dotfull_rand_inj_t512_si_lr14'], dotrec=dict(SPECS['dotfull_rand_inj_t512_si_lr14']['dotrec'], coda=True))

# L41 (user: other kinds of T), on DOT #1 + coda: the minimal translator norm(s + g * n(e)) (re-standardize and
# re-inject the anchor only), and the linear translator (best in L37) plus a causal depthwise token mix (kernel 4,
# zero init); the MLP-T + conv variant stays registered for reference
SPECS['dotpair_rand_inj_gate_si_coda_lr14'] = dict(
    SPECS['dotpair_rand_inj_t512_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_t512_si_coda_lr14']['dotrec'], t='gate'))
SPECS['dotpair_rand_inj_t512_si_coda_conv_lr14'] = dict(
    SPECS['dotpair_rand_inj_t512_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_t512_si_coda_lr14']['dotrec'], t_conv=4))
SPECS['dotpair_rand_inj_lin_si_coda_conv_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14']['dotrec'], t_conv=4))

# L42: the full DOT + added coda (L40 arm) at 1x locally, with the MLP T and with linear Ts (best T in the pair layout)
SPECS['dotfull_rand_inj_lin_si_coda3_lr14'] = dict(
    SPECS['dotfull_rand_inj_t512_si_coda3_lr14'],
    dotrec=dict(SPECS['dotfull_rand_inj_t512_si_coda3_lr14']['dotrec'], t='linear'))

# L43: LR check for the best arm (linear T + coda, tuned only at x1.4 so far; Huginn had x1.4 / x2.0 / x2.8)
SPECS['dotpair_rand_inj_lin_si_coda_lr20'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14'], lr_scale=2.0)
SPECS['dotpair_rand_inj_lin_si_coda_lr28'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14'], lr_scale=2.8)  # L43b

# L44: the best arm (linear T + coda) at 2x tokens locally (Huginn / dense8 + sqrt(d) 2x already exist locally)
SPECS['dotpair_rand_inj_lin_si_coda_lr14_2x'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14'], steps=24576)
# L48: the 2x comparison at each side's better recipe: Huginn + AdamW x1.4 (best Huginn at 4x / d1024), DOT at x2.0
SPECS['huginn_r3_lr14_adamw_2x'] = dict(SPECS['huginn_r3_lr14_adamw'], steps=24576)
SPECS['dotpair_rand_inj_lin_si_coda_lr20_2x'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_lr20'], steps=24576)

# L45 (B200, scale check): the main comparison at d = 1024 (16 heads, 4 KV heads, head 64, ff 2752 = 8/3 d rounded to
# 64), 4x tokens: linear T + coda, Huginn (original recipe and AdamW x1.4), dense8 + sqrt(d)
D1024 = dict(d=1024, heads=16, kv_heads=4, head_dim=64, ff=2752)
SPECS.update({f'{a}_d1024': dict(SPECS[a], config=D1024) for a in (
    'dotpair_rand_inj_lin_si_coda_lr14', 'huginn_r3_lr28', 'huginn_r3_lr14_adamw', 'dense8_sq_lr10_fa')})

# L46: linear T + coda with a translator between B1 and B2 as well (T at every core layer)
SPECS['dotpair_rand_inj_lin_si_coda_tmid_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14']['dotrec'], t_mid=True))

# L47 (B200, second scale step): the same comparison at d = 1536 (24 heads, 8 KV heads, head 64, ff 4096 = 8/3 d)
D1536 = dict(d=1536, heads=24, kv_heads=8, head_dim=64, ff=4096)
SPECS.update({f'{a}_d1536': dict(SPECS[a], config=D1536) for a in (
    'dotpair_rand_inj_lin_si_coda_lr14', 'huginn_r3_lr28', 'huginn_r3_lr14_adamw', 'dense8_sq_lr10_fa')})

# L49 (analysis: why DOT beats Huginn): Huginn with DOT's readout translator before its coda (linear T on [n(s), n(e)],
# residual, output norm) in place of ln_f; original recipe and AdamW x1.4
SPECS.update({f'{a}_codat': dict(SPECS[a], full=dict(SPECS[a]['full'], coda_t=True))
              for a in ('huginn_r3_lr28', 'huginn_r3_lr14_adamw')})

# L50 (B200, LR check at d1536 before reading the size trend): DOT x1.0 / x2.0 and Huginn's original recipe x2.0 / x4.0
SPECS['dotpair_rand_inj_lin_si_coda_lr10'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14'], lr_scale=1.0)
SPECS.update({f'{a}_d1536': dict(SPECS[a], config=D1536) for a in (
    'dotpair_rand_inj_lin_si_coda_lr10', 'dotpair_rand_inj_lin_si_coda_lr20', 'huginn_r3_lr20', 'huginn_r3_lr40')})

# L51 (analysis): DOT #1 + coda with Huginn's adapter form W [s, e] (no norms, no residual) in place of the linear T
SPECS['dotpair_rand_inj_adapter_si_coda_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14']['dotrec'], t='adapter'))

# L52 (analysis): DOT #1 + coda with linear T, starting the recurrence from s0 = 0 instead of s0 = e
SPECS['dotpair_rand_inj_lin_si_coda_s0zero_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14']['dotrec'], s0='zero'))

# L53 (analysis): DOT #1 + coda with linear T and Huginn's sandwich blocks (instead of pre-norm)
SPECS['dotpair_rand_inj_lin_si_coda_sw_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14']['dotrec'], sandwich_blocks=True))

# L54 (training-compute efficiency): DOT #1 + coda with linear T trained at Huginn's sampler with mean 2 (6 attention
# applications at the mean) against Huginn at mean 3 (8)
SPECS['dotpair_rand_inj_lin_si_coda_r2_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14']['dotrec'], mean_recurrence=2, backprop=2))

# L55 (B200): LR sweep at d1024 and at d768 4x so every size in the summary compares each side at its best LR
SPECS.update({f'{a}_d1024': dict(SPECS[a], config=D1024) for a in (
    'dotpair_rand_inj_lin_si_coda_lr10', 'dotpair_rand_inj_lin_si_coda_lr20', 'huginn_r3_lr20', 'huginn_r3_lr40')})

# L56: DOT #1 + coda with ONE linear T shared by both recipients (core pair, coda) plus a recipient code
SPECS['dotpair_rand_inj_lin1_si_coda_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14']['dotrec'], pair_shared_t=True))

# L54b: Huginn at r-mean 2 under AdamW x1.4 (the best Huginn at equal training compute to DOT r-mean 2)
SPECS['huginn_r2_lr14_adamw'] = dict(SPECS['huginn_r2_lr28'], lr_scale=1.4,
                                     full=dict(SPECS['huginn_r2_lr28']['full'], ablate=('adamw',)))

# L57: the compact DOT recipe at its best LR: one shared linear T + coda (26.36M = Huginn), x2.0
SPECS['dotpair_rand_inj_lin1_si_coda_lr20'] = dict(SPECS['dotpair_rand_inj_lin1_si_coda_lr14'], lr_scale=2.0)

# L58: compact DOT (one shared linear T + coda, 26.36M) trained at r-mean 2 (about 25% less training compute)
SPECS['dotpair_rand_inj_lin1_si_coda_r2_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin1_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin1_si_coda_lr14']['dotrec'], mean_recurrence=2, backprop=2))

# L59: compact DOT (one shared linear T + coda, 26.36M = Huginn) at 2x tokens locally
SPECS['dotpair_rand_inj_lin1_si_coda_lr14_2x'] = dict(SPECS['dotpair_rand_inj_lin1_si_coda_lr14'], steps=24576)

# L60: compact DOT trained at r-mean 2 at 2x tokens (training-compute efficiency at a longer budget)
SPECS['dotpair_rand_inj_lin1_si_coda_r2_lr14_2x'] = dict(SPECS['dotpair_rand_inj_lin1_si_coda_r2_lr14'], steps=24576)

# L61 (B200): the compact DOT (one shared linear T + coda; Huginn-matched params) at 4x and at d1024 / d1536 at the
# best DOT LRs found (d768 x1.4 / x2.0 are equal at 1x; d1536 x1.0), plus its r-mean-2 version at d1536
SPECS['dotpair_rand_inj_lin1_si_coda_lr10'] = dict(SPECS['dotpair_rand_inj_lin1_si_coda_lr14'], lr_scale=1.0)
SPECS['dotpair_rand_inj_lin1_si_coda_r2_lr10'] = dict(SPECS['dotpair_rand_inj_lin1_si_coda_r2_lr14'], lr_scale=1.0)
SPECS.update({f'{a}_{n}': dict(SPECS[a], config=c) for a in (
    'dotpair_rand_inj_lin1_si_coda_lr10', 'dotpair_rand_inj_lin1_si_coda_r2_lr10') for n, c in (('d1024', D1024), ('d1536', D1536))})

# L62 (user): simpler forms of the linear T on DOT #1 + coda (two Ts), 1x, run on the B200 with a B200 baseline
SPECS.update({f'dotpair_rand_inj_lin_si_coda_{n}_lr14': dict(
    SPECS['dotpair_rand_inj_lin_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14']['dotrec'], t_form=n)) for n in ('nores', 'rawn', 'addn', 'normadd')})

# L63: two more T forms after L62: an explicit + e path on top of the full linear T, and W on n(e) only
SPECS.update({f'dotpair_rand_inj_lin_si_coda_{n}_lr14': dict(
    SPECS['dotpair_rand_inj_lin_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14']['dotrec'], t_form=n)) for n in ('plus_e', 'we')})

# L64: the we form (W on n(e) only, 26.36M = Huginn) at 2x tokens, and we without normalising e (weraw)
SPECS['dotpair_rand_inj_lin_si_coda_we_lr14_2x'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr14'], steps=24576)
SPECS['dotpair_rand_inj_lin_si_coda_weraw_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_lr14']['dotrec'], t_form='weraw'))

# L65: LR check for the we form at 1x (x2.0 vs x1.4)
SPECS['dotpair_rand_inj_lin_si_coda_we_lr20'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr14'], lr_scale=2.0)

# L66 (B200, 4x): the we form (two Ts, Huginn-matched params) at d768 / d1024 / d1536 at the compact DOT's LRs (L61), and
# the full DOT + coda with linear Ts at 4x (user question: does the coda still hurt the full DOT at 4x with the best T?)
SPECS['dotpair_rand_inj_lin_si_coda_we_lr10'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr14'], lr_scale=1.0)
SPECS.update({f'dotpair_rand_inj_lin_si_coda_we_lr10_{n}': dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr10'], config=c)
              for n, c in (('d1024', D1024), ('d1536', D1536))})

# L67 (local): the we form trained at r-mean 2 at 2x tokens (training-compute efficiency with the best T, cf. L60)
SPECS['dotpair_rand_inj_lin_si_coda_we_r2_lr14_2x'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_we_lr14_2x'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr14_2x']['dotrec'], mean_recurrence=2, backprop=2))

# L68 (local): the we T form in the full DOT + coda (cycle of M1 M2 M3, linear Ts, added coda after T_out)
SPECS['dotfull_rand_inj_lin_si_coda3_we_lr14'] = dict(
    SPECS['dotfull_rand_inj_lin_si_coda3_lr14'],
    dotrec=dict(SPECS['dotfull_rand_inj_lin_si_coda3_lr14']['dotrec'], t_form='we'))

# L69 (B200, third scale step): d = 2048 (32 heads, 8 KV heads, head 64, ff 5440 = 8/3 d rounded to 64), 4x tokens:
# the we T form at x1.0 / x0.7 vs Huginn's original recipe at x2.8 / x2.0 (an LR pair per side at the new size)
D2048 = dict(d=2048, heads=32, kv_heads=8, head_dim=64, ff=5440)
SPECS['dotpair_rand_inj_lin_si_coda_we_lr07'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr14'], lr_scale=.7)
SPECS.update({f'{a}_d2048': dict(SPECS[a], config=D2048) for a in (
    'dotpair_rand_inj_lin_si_coda_we_lr10', 'dotpair_rand_inj_lin_si_coda_we_lr07', 'huginn_r3_lr28', 'huginn_r3_lr20')})

# L70 (analysis, local 1x): Huginn (original recipe) with DOT's loop-boundary T in place of its adapter, we / full forms
SPECS.update({f'huginn_r3_lr28_loopt{n}': dict(SPECS['huginn_r3_lr28'], full=dict(SPECS['huginn_r3_lr28']['full'], loop_t=n))
              for n in ('we', 'full')})

# L71 (user, B200 4x): full-DOT variants whose ending is the same at every depth, all with the we T form:
#   coda3 we      the L68 layout (2 r + 1 cycle applications, so the last block before T_out is M3, M2 or M1 by r)
#   cyc_we_r2     whole cycles: r passes of T1 M1 T2 M2 T3 M3, then T_out -> coda; r-mean 2 (training compute ~ Huginn)
#   cyc_we        whole cycles at r-mean 3 (more compute: 3 r + 1 applications)
#   mcoda_we      M3's block taken out of the cycle as the coda (L36 cycle_coda): 2 r + 1 applications of M1 M2, which
#                 always end on M1, then T_out -> coda -> head FFN
_W = SPECS['dotfull_rand_inj_lin_si_coda3_we_lr14']
SPECS['dotfull_rand_inj_lin_si_cyc_we_lr14'] = dict(_W, dotrec=dict(_W['dotrec'], full_cycles=True))
SPECS['dotfull_rand_inj_lin_si_cyc_we_r2_lr14'] = dict(
    _W, dotrec=dict(_W['dotrec'], full_cycles=True, mean_recurrence=2, backprop=2))
SPECS['dotfull_rand_inj_lin_si_mcoda_we_lr14'] = dict(_W, dotrec=dict(_W['dotrec'], coda=False, cycle_coda=True))
# the same three consistent layouts with the full linear T norm_out(s + W [n(s), n(e)]) (user: try both T forms); its
# inconsistent coda3 counterpart at 4x is L66's dotfull_rand_inj_lin_si_coda3_lr14_4x
_L = SPECS['dotfull_rand_inj_lin_si_coda3_lr14']
SPECS['dotfull_rand_inj_lin_si_cyc_lr14'] = dict(_L, dotrec=dict(_L['dotrec'], full_cycles=True))
SPECS['dotfull_rand_inj_lin_si_cyc_r2_lr14'] = dict(
    _L, dotrec=dict(_L['dotrec'], full_cycles=True, mean_recurrence=2, backprop=2))
SPECS['dotfull_rand_inj_lin_si_mcoda_lr14'] = dict(_L, dotrec=dict(_L['dotrec'], coda=False, cycle_coda=True))

# L71 addition: the we form trained at r-mean 2 at 4x (L67 rechecked at the 4x default); L72 (local 4x): we at x1.0
SPECS['dotpair_rand_inj_lin_si_coda_we_r2_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr14']['dotrec'], mean_recurrence=2, backprop=2))

# L73 (local 4x, fairness): Huginn + AdamW at x1.0 (its best d768 4x LR so far, x1.4, is the lower edge of its sweep)
SPECS['huginn_r3_lr10_adamw'] = dict(SPECS['huginn_r3_lr14_adamw'], lr_scale=1.0)

# L74 (B200 4x): the we form with Huginn's truncated backprop (gradients through the last k = 3 recurrences only; the
# same training cost as Huginn, about 0.89x its step time) instead of full backprop
SPECS['dotpair_rand_inj_lin_si_coda_we_tbp_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr14']['dotrec'], full_backprop=False))
SPECS['dotpair_rand_inj_lin_si_coda_we_tbp_lr10_d1536'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_we_lr10_d1536'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr10_d1536']['dotrec'], full_backprop=False))

# L75 (user: compare with the same backprop on both sides): Huginn with full backprop through every recurrence at 4x
# (its f22 'full_bp' ablation, each recurrence checkpointed), at the best Huginn recipes of each size
SPECS['huginn_r3_lr14_adamw_fullbp'] = dict(
    SPECS['huginn_r3_lr14_adamw'], full=dict(SPECS['huginn_r3_lr14_adamw']['full'], ablate=('adamw', 'full_bp')))
SPECS.update({f'huginn_r3_{lr}_fullbp_d1536': dict(SPECS[f'huginn_r3_{lr}'], config=D1536,
                                                   full=dict(SPECS[f'huginn_r3_{lr}']['full'], ablate=('full_bp',)))
              for lr in ('lr20', 'lr28')})

# L76 (B200 4x): the d2048 LR check one step lower on both sides (L69's best LRs, we x0.7 and Huginn x2.0, were the
# lower edges): we x0.5 and Huginn's original recipe x1.4
SPECS['dotpair_rand_inj_lin_si_coda_we_lr05'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr14'], lr_scale=.5)
SPECS.update({f'{a}_d2048': dict(SPECS[a], config=D2048) for a in ('dotpair_rand_inj_lin_si_coda_we_lr05', 'huginn_r3_lr14')})
# and Huginn's original recipe one step above the d1024 sweep (its seed-0 best, x4.0, was the upper edge)
SPECS['huginn_r3_lr56'] = dict(SPECS['huginn_r3_lr40'], lr_scale=5.6)
SPECS['huginn_r3_lr56_d1024'] = dict(SPECS['huginn_r3_lr56'], config=D1024)

# L77 (user, B200 4x): the we DOT trained with Huginn's recipe (ELLISAdam + trapezoid) at Huginn's best d768 LR x2.8
# and at DOT's x1.4
SPECS.update({f'dotpair_rand_inj_lin_si_coda_we_ellis_lr{t}': dict(
    SPECS['dotpair_rand_inj_lin_si_coda_we_lr14'], lr_scale=v,
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr14']['dotrec'], optim='huginn')) for t, v in (('14', 1.4), ('28', 2.8))})

# L78 (user, B200 4x): the we anchor as a SwiGLU MLP of n(e) (computed once per forward), hidden 768 / 2048 and two
# hidden layers of 768; both translators (loop and coda) take the MLP anchor
_WE = SPECS['dotpair_rand_inj_lin_si_coda_we_lr14']
SPECS.update({f'dotpair_rand_inj_mlp{n}_si_coda_we_lr14': dict(
    _WE, dotrec=dict(_WE['dotrec'], t='mlp', t_ff=ff, t_hidden=h)) for n, ff, h in (('768', 768, 1), ('2048', 2048, 1),
                                                                                  ('768x2', 768, 2))})

# L79 (user, B200 4x): a 4-layer recurrent core as in Huginn's real (2, 4, 2) model, at d768: prelude 1, core 4, coda 1
# (6 blocks), trained at r-mean 1 (about 10 attention applications per training step, as the 2-layer core at r-mean 3)
#   DOT 4-core        we T at the loop boundary only, full backprop (DOT's protocol)
#   DOT 4-core tmid2  plus a we T before core layer 3 (T every 2 layers: the T-density question)
#   Huginn 4-core     original recipe x2.8, its truncated backprop (k = 1) and with full backprop
SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr14']['dotrec'], core_layers=4, mean_recurrence=1, backprop=1))
SPECS['dotpair_c4_r1_inj_lin_si_coda_we_tmid2_lr14'] = dict(
    SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14']['dotrec'], t_mid=True, t_mid_at=2))
SPECS['dotpair_c4_r1_inj_lin_si_coda_we_tmid123_lr14'] = dict(  # user: T before every core layer (T every layer)
    SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14']['dotrec'], t_mid=True, t_mid_at=(1, 2, 3)))
SPECS['huginn_c4_r1_lr28'] = dict(SPECS['huginn_r3_lr28'], full=dict(_HUGINN, core=4, mean_recurrence=1, backprop=1))
SPECS['huginn_c4_r1_lr28_fullbp'] = dict(SPECS['huginn_c4_r1_lr28'],
                                         full=dict(SPECS['huginn_c4_r1_lr28']['full'], ablate=('full_bp',)))

# L80 (local 4x): a wider once-per-forward MLP anchor (hidden 4096) after L78's hidden 2048 helped
SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr14'] = dict(_WE, dotrec=dict(_WE['dotrec'], t='mlp', t_ff=4096, t_hidden=1))

# L81 (local 4x): the two improvements together: the 4-layer core (L79) with the hidden-2048 MLP anchor (L78)
SPECS['dotpair_c4_r1_inj_mlp2048_si_coda_we_lr14'] = dict(
    SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14']['dotrec'], t='mlp', t_ff=2048, t_hidden=1))

# L82 (B200 4x): scale checks of today's two improvements at d1536, and an LR check of the 4-layer core at d768
#   MLP anchor at d1536: hidden 4096 (= 2.67 d, as hidden 2048 at d768), x1.0 (the d1536 DOT LR)
#   4-layer core at d1536: DOT x1.0 vs Huginn original x2.0 (r-mean 1)
#   4-layer core at d768, one LR step lower on both sides: DOT x1.0, Huginn x2.0
SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr10_d1536'] = dict(
    SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr14'], lr_scale=1.0, config=D1536)
SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr10'] = dict(SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14'], lr_scale=1.0)
SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr10_d1536'] = dict(SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr10'], config=D1536)
SPECS['huginn_c4_r1_lr20'] = dict(SPECS['huginn_c4_r1_lr28'], lr_scale=2.0)
SPECS['huginn_c4_r1_lr20_d1536'] = dict(SPECS['huginn_c4_r1_lr20'], config=D1536)

# L83 (local 4x): the 4-layer core with the hidden-4096 MLP anchor (L81's combination had the best downstream)
SPECS['dotpair_c4_r1_inj_mlp4096_si_coda_we_lr14'] = dict(
    SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14']['dotrec'], t='mlp', t_ff=4096, t_hidden=1))

# L84 (local 4x, analysis): the e-side control for L80: an MLP (hidden 8192, about the params of the two hidden-4096
# anchors) after the prelude, once per forward, with linear we translators
SPECS['dotpair_rand_inj_lin_si_coda_we_pre8192_lr14'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr14']['dotrec'], pre_mlp=8192))

# L85 (B200 4x): the open LR edges: the 4-layer core one step higher on both sides at d768 (DOT x2.0, Huginn x4.0),
# the d1536 MLP anchor one step lower (x0.7), and the d2048 we form one step lower (x0.35)
SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr20'] = dict(SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14'], lr_scale=2.0)
SPECS['huginn_c4_r1_lr40'] = dict(SPECS['huginn_c4_r1_lr28'], lr_scale=4.0)
SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr07_d1536'] = dict(SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr10_d1536'], lr_scale=.7)
SPECS['dotpair_rand_inj_lin_si_coda_we_lr035_d2048'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr05_d2048'], lr_scale=.35)

# L86 (local 4x): the best 2-layer-core DOT (we + hidden-4096 MLP anchor) at x1.0 (LR sensitivity of the MLP anchor,
# for L82's d1536 result) and trained at r-mean 2 (less compute than Huginn)
SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr10'] = dict(SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr14'], lr_scale=1.0)
SPECS['dotpair_rand_inj_mlp4096_si_coda_we_r2_lr14'] = dict(
    SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr14']['dotrec'], mean_recurrence=2, backprop=2))

# L87 (B200 4x): the 4-layer core at d2048 (the fourth scale step for the strongest design), two LRs per side:
# DOT x0.5 / x0.7 (the d2048 2-core optimum region), Huginn original x1.4 / x2.0 (its d2048 optimum region)
SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr05'] = dict(SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14'], lr_scale=.5)
SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr07'] = dict(SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14'], lr_scale=.7)
SPECS['huginn_c4_r1_lr14'] = dict(SPECS['huginn_c4_r1_lr28'], lr_scale=1.4)
SPECS.update({f'{a}_d2048': dict(SPECS[a], config=D2048) for a in (
    'dotpair_c4_r1_inj_lin_si_coda_we_lr05', 'dotpair_c4_r1_inj_lin_si_coda_we_lr07', 'huginn_c4_r1_lr14',
    'huginn_c4_r1_lr20')})

# L88 (user): deeper MLP anchors: two hidden layers of 2048 (TMLP2), and hidden widths 2048 -> 4096 -> 2048 (TMLPStack)
SPECS['dotpair_rand_inj_mlp2048x2_si_coda_we_lr14'] = dict(_WE, dotrec=dict(_WE['dotrec'], t='mlp', t_ff=2048, t_hidden=2))
SPECS['dotpair_rand_inj_mlp2k4k2k_si_coda_we_lr14'] = dict(
    _WE, dotrec=dict(_WE['dotrec'], t='mlp', t_ff=2048, t_widths=(2048, 4096, 2048)))

# L88b (user, B200): the same question at d1536 with hidden widths scaled with d (x2): one layer of 8192 (5.3 d, the
# d768 MLP-4096 ratio), two of 4096, and 4096 -> 8192 -> 4096; at x0.7 (the d1536 MLP optimum so far, an edge), plus the
# d1536 MLP-4096 at x0.5 to bracket it
_M1536 = SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr07_d1536']
SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr05_d1536'] = dict(_M1536, lr_scale=.5)
SPECS['dotpair_rand_inj_mlp8192_si_coda_we_lr07_d1536'] = dict(_M1536, dotrec=dict(_M1536['dotrec'], t_ff=8192))
SPECS['dotpair_rand_inj_lin_si_coda_we_lr07_d1536'] = dict(  # the linear we d1536 was only run at x1.0 at 4x
    SPECS['dotpair_rand_inj_lin_si_coda_we_lr10_d1536'], lr_scale=.7)
for _lr, _tag in ((.5, '05'), (1.0, '10')):  # (user, 30 Nov: the one-layer 8192 first, at three LRs)
    SPECS[f'dotpair_rand_inj_mlp8192_si_coda_we_lr{_tag}_d1536'] = dict(
        SPECS['dotpair_rand_inj_mlp8192_si_coda_we_lr07_d1536'], lr_scale=_lr)
SPECS['dotpair_rand_inj_mlp4096x2_si_coda_we_lr07_d1536'] = dict(_M1536, dotrec=dict(_M1536['dotrec'], t_hidden=2))
SPECS['dotpair_rand_inj_mlp4k8k4k_si_coda_we_lr07_d1536'] = dict(
    _M1536, dotrec=dict(_M1536['dotrec'], t_widths=(4096, 8192, 4096)))

# L89 (user, 30 Nov): does the MLP-4096 anchor help the truncated-backprop DOT (L74: equal NLL to full backprop at d768
# but -0.58 downstream, ARC-Easy-driven)? The same arm as dotpair_rand_inj_mlp4096_si_coda_we_lr14 with Huginn's truncation
SPECS['dotpair_rand_inj_mlp4096_si_coda_we_tbp_lr14'] = dict(
    SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_mlp4096_si_coda_we_lr14']['dotrec'], full_backprop=False))

# L90 (user, 30 Nov): the next scale step, d3072 (Llama-3.2-3B width: 24 heads of 128 there; here 48 of 64 with 8 KV
# heads, FFN 8192 = 2.67 d as D1536 / D2048). Two LRs per side from the measured trends: the DOT optimum falls about as
# 1/d (x1.4 at d768, x0.5 at d2048 -> about x0.33), Huginn's about as 1/sqrt(d) (x2.8 -> x1.4-2.0 -> about x1.4)
# L105 (1 Dec): L90b showed Huginn kept improving below its tested LRs at d3072, so bracket the d1536 / d2048
# main-line comparisons downward on both sides where the best sat at (or tied with) the lowest tested LR
SPECS['huginn_r3_lr10_d2048'] = dict(SPECS['huginn_r3_lr14_d2048'], lr_scale=1.0)
SPECS['huginn_r3_lr07_d2048'] = dict(SPECS['huginn_r3_lr14_d2048'], lr_scale=.7)
SPECS['huginn_r3_lr14_d1536'] = dict(SPECS['huginn_r3_lr20_d1536'], lr_scale=1.4)
SPECS['dotpair_rand_inj_lin_si_coda_we_lr05_d1536'] = dict(SPECS['dotpair_rand_inj_lin_si_coda_we_lr07_d1536'], lr_scale=.5)
D3072 = dict(d=3072, heads=48, kv_heads=8, head_dim=64, ff=8192)
for _lr, _tag in ((.25, '025'), (.35, '035')):
    SPECS[f'dotpair_rand_inj_lin_si_coda_we_lr{_tag}_d3072'] = dict(
        SPECS['dotpair_rand_inj_lin_si_coda_we_lr05_d2048'], lr_scale=_lr, config=D3072)
for _lr, _tag in ((1.0, '10'), (1.4, '14'), (.7, '07'), (.5, '05'), (.35, '035')):  # L90b: x0.7; L90c: x0.5, x0.35
    SPECS[f'huginn_r3_lr{_tag}_d3072'] = dict(SPECS['huginn_r3_lr14_d2048'], lr_scale=_lr, config=D3072)
# L90b: one DOT step down as well, only if DOT ends at x0.25
SPECS['dotpair_rand_inj_lin_si_coda_we_lr018_d3072'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_we_lr05_d2048'], lr_scale=.18, config=D3072)
# L90b (1 Dec): L90 ended with DOT best at x0.35 (its upper edge), so the DOT step goes up instead
SPECS['dotpair_rand_inj_lin_si_coda_we_lr05_d3072'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_we_lr05_d2048'], lr_scale=.5, config=D3072)
# L90c: seed 0's DOT best sat at x0.5 (by 0.0009), so one step above as well
SPECS['dotpair_rand_inj_lin_si_coda_we_lr07_d3072'] = dict(
    SPECS['dotpair_rand_inj_lin_si_coda_we_lr05_d2048'], lr_scale=.7, config=D3072)

# L93 (user, 30 Nov: does either method need full backprop?): at r-mean 3 / k 3 truncation removes only 35% of the
# recurrences (50% for the 4-core r-mean 1 / k 1), and neither method's NLL changed. Huginn's own recipe (r-mean 32,
# k 8) removes 76%. Here r-mean 8 / k 2 removes about 75%, truncated vs full for both methods at their d768 LRs.
_H3 = SPECS['huginn_r3_lr28']
SPECS['huginn_r8k2_lr28'] = dict(_H3, full=dict(_H3['full'], mean_recurrence=8, backprop=2))
SPECS['huginn_r8k2_lr28_fullbp'] = dict(_H3, full=dict(_H3['full'], mean_recurrence=8, backprop=2, ablate=('full_bp',)))
_W3 = SPECS['dotpair_rand_inj_lin_si_coda_we_lr14']
SPECS['dotpair_rand_inj_lin_si_coda_we_r8k2_lr14'] = dict(_W3, dotrec=dict(_W3['dotrec'], mean_recurrence=8, backprop=2))
SPECS['dotpair_rand_inj_lin_si_coda_we_r8k2_tbp_lr14'] = dict(
    _W3, dotrec=dict(_W3['dotrec'], mean_recurrence=8, backprop=2, full_backprop=False))

# L94 (user, 30 Nov): the previous state p (the state entering the previous loop boundary; e at the first) as the
# injected source, linear W, d768 4x at the we LR (x1.4): replace e (sprev), concatenate with e (cat_pre: norms before
# the concat; cat_post: one norm after), and the residual form norm(s + p + W n(p)) (sres)
for _form, _tag in (('sprev', 'sprev'), ('cat_pre', 'catpre'), ('cat_post', 'catpost'), ('sres', 'sres')):
    SPECS[f'dotpair_rand_inj_lin_si_coda_{_tag}_lr14'] = dict(_W3, dotrec=dict(_W3['dotrec'], t_form=_form))
# L94b (user, 30 Nov): sres corrected to norm(s + p + W n(e)) (above); down-weighted: the previous state (0.5 p) or the
# whole group (0.5 (p + W n(e)))
SPECS['dotpair_rand_inj_lin_si_coda_sres_p05_lr14'] = dict(
    _W3, dotrec=dict(_W3['dotrec'], t_form='sres', t_prev_w=.5))
SPECS['dotpair_rand_inj_lin_si_coda_sres_g05_lr14'] = dict(
    _W3, dotrec=dict(_W3['dotrec'], t_form='sres', t_group_w=.5))
# L96 (user, 30 Nov ablation: does the loop T need to know the recurrence index?): a depth signal c(i), zero init, for
# the loop translator of the we DOT: a learned table, fixed sincos with a learned scale, or sincos through a learned map,
# added inside T (norm_out(s + W n(e) + c(i))); and the learned table as FiLM after T
for _form, _pos, _tag in (('learn', 'add', 'dlearn'), ('sincos', 'add', 'dsin'), ('sincos_proj', 'add', 'dsinp'),
                          ('learn', 'film', 'dlearnfilm')):
    SPECS[f'dotpair_rand_inj_lin_si_coda_we_{_tag}_lr14'] = dict(
        _W3, dotrec=dict(_W3['dotrec'], t_depth=_form, t_depth_pos=_pos))
# L97 (user, 30 Nov: make more recurrences useful): self-distillation across depths for the we DOT, lambda 0.5
SPECS['dotpair_rand_inj_lin_si_coda_we_sd05_lr14'] = dict(_W3, dotrec=dict(_W3['dotrec'], distill=.5))
# L98 (user, 30 Nov): Huginn's real layout (prelude 2, core 4, coda 2) at r-mean 1, DOT (we T at the loop boundary,
# full backprop) vs Huginn original (truncated k = 1), at the 4-core LRs (d768: DOT x1.4, Huginn x2.8; d1536: x1.0, x2.0)
_C4 = SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14']
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14'] = dict(
    _C4, dotrec=dict(_C4['dotrec'], prelude_layers=2, coda_layers=2))
# L106 (user, 1 Dec): DOT (1, 6, 1), i.e. the same 8 layers as Huginn's (2, 4, 2) but with a 6-layer recurrent core;
# r-mean 1, we T at the loop boundary only, full backprop. At r = 1 both use 8 block applications.
for _lr, _tag in ((1.0, '10'), (1.4, '14'), (.7, '07')):
    SPECS[f'dotpair_c6_r1_inj_lin_si_coda_we_lr{_tag}'] = dict(
        _C4, lr_scale=_lr, dotrec=dict(_C4['dotrec'], core_layers=6))
# L109 (user, 1 Dec): the (2, 4, 2) DOT with a value residual at its readout (last coda attention block uses
# V_coda + alpha V_prelude, alpha per KV head, zero init); d768 x1.4 and d1536 x0.35 (the base arms' LRs)
_P2 = SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14']
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_vres_lr14'] = dict(_P2, dotrec=dict(_P2['dotrec'], value_residual=True))
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_vres_lr035_d1536'] = dict(
    SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_vres_lr14'], lr_scale=.35, config=D1536)
# L110 (1 Dec): the (1, 6, 1) DOT (L106) with the readout value residual (L109), both architecture-only; d768 x1.4
SPECS['dotpair_c6_r1_inj_lin_si_coda_we_vres_lr14'] = dict(
    SPECS['dotpair_c6_r1_inj_lin_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_c6_r1_inj_lin_si_coda_we_lr14']['dotrec'], value_residual=True))
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr10_d1536'] = dict(
    SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14'], lr_scale=1.0, config=D1536)
SPECS['huginn_p2c4c2_r1_lr28'] = dict(SPECS['huginn_c4_r1_lr28'],
                                      full=dict(SPECS['huginn_c4_r1_lr28']['full'], prelude=2, coda=2))
SPECS['huginn_p2c4c2_r1_lr20_d1536'] = dict(SPECS['huginn_p2c4c2_r1_lr28'], lr_scale=2.0, config=D1536)
# L98b (30 Nov): at d1536 the (2, 4, 2) DOT at x1.0 was worse than its own (1, 4, 1) (+0.016 at r=1, +0.040 at r=2)
# while Huginn's improved, so neither side's LR was tuned for the deeper layout: DOT x0.5 / x0.7, Huginn x1.4 / x2.8
for _lr, _tag in ((.5, '05'), (.7, '07')):
    SPECS[f'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr{_tag}_d1536'] = dict(
        SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr10_d1536'], lr_scale=_lr)
for _lr, _tag in ((1.4, '14'), (2.8, '28')):
    SPECS[f'huginn_p2c4c2_r1_lr{_tag}_d1536'] = dict(SPECS['huginn_p2c4c2_r1_lr20_d1536'], lr_scale=_lr)
# L98c (30 Nov, only if L98b ends at an edge): one more LR step for the d1536 (2, 4, 2): DOT x0.35, Huginn x1.0
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr035_d1536'] = dict(
    SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr10_d1536'], lr_scale=.35)
SPECS['huginn_p2c4c2_r1_lr10_d1536'] = dict(SPECS['huginn_p2c4c2_r1_lr20_d1536'], lr_scale=1.0)
# L98b ended with both sides at their lowest LR (Huginn x1.4 on both seeds, DOT x0.5 on seed 0): two more steps each
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr025_d1536'] = dict(
    SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr10_d1536'], lr_scale=.25)
SPECS['huginn_p2c4c2_r1_lr07_d1536'] = dict(SPECS['huginn_p2c4c2_r1_lr20_d1536'], lr_scale=.7)
# L99 (local, 30 Nov): one lower LR per side for the d768 (2, 4, 2), whose LRs were copied from the 4-core arms
# (L98b showed the deeper layout needs a lower LR at d1536): DOT x1.0, Huginn x2.0
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr10'] = dict(SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14'], lr_scale=1.0)
SPECS['huginn_p2c4c2_r1_lr20'] = dict(SPECS['huginn_p2c4c2_r1_lr28'], lr_scale=2.0)
# L113 (user, 1 Dec: the memory caveat of full backprop): the (2, 4, 2) DOT with Huginn's exact truncation (k = 1: the
# last recurrence gets gradients, the n sampled extra ones run frozen); d768 x1.4 and d1536 x0.35, the base arms' LRs
for _base in ('dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr035_d1536'):
    SPECS[_base.replace('_we_', '_we_tbp_')] = dict(SPECS[_base], dotrec=dict(SPECS[_base]['dotrec'], full_backprop=False))
# L114 (user, 1 Dec): two parameter-free loop-T ideas on the we DOT (main (1, 2, 1) line at r-mean 3, d768 x1.4):
#   drope  the injection W n(e) rotated by the recurrence index, RoPE-style ((i - 1) theta_j per channel pair)
#   proj   the projection injection norm_out(s - (s . u_hat) u_hat + u), u = W n(e): no accumulation along u
# and proj on the (2, 4, 2) DOT at r-mean 1 (d768 x1.4)
_W14 = SPECS['dotpair_rand_inj_lin_si_coda_we_lr14']
SPECS['dotpair_rand_inj_lin_si_coda_we_drope_lr14'] = dict(_W14, dotrec=dict(_W14['dotrec'], t_depth='rope', t_depth_pos='rot'))
SPECS['dotpair_rand_inj_lin_si_coda_we_proj_lr14'] = dict(_W14, dotrec=dict(_W14['dotrec'], t_proj=True))
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_proj_lr14'] = dict(
    SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14']['dotrec'], t_proj=True))
# L115 (user, 1 Dec: does the (2, 4, 2) lead keep shrinking with width?): (2, 4, 2) at d2048, both LRs bracketed from the
# d1536 optima (DOT x0.35 / x0.5, Huginn x0.7 / x1.0) moved one step down as width grows; DOT full backprop as at d768 / d1536
for _lr, _tag in ((.25, '025'), (.35, '035')):
    SPECS[f'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr{_tag}_d2048'] = dict(
        SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14'], lr_scale=_lr, config=D2048)
for _lr, _tag in ((.35, '035'), (.5, '05'), (.7, '07')):  # x0.35: L115 rule 2 (x0.5 was the lower edge)
    SPECS[f'huginn_p2c4c2_r1_lr{_tag}_d2048'] = dict(SPECS['huginn_p2c4c2_r1_lr28'], lr_scale=_lr, config=D2048)
# L116 (user, 1 Dec: if T already does the second prelude layer's job, (1, 6, 1) should beat (2, 4, 2) for DOT at d1536):
# the (1, 6, 1) DOT at d1536, LRs at the (2, 4, 2) d1536 optimum x0.35 and x0.5
for _lr, _tag in ((.35, '035'), (.5, '05')):
    SPECS[f'dotpair_c6_r1_inj_lin_si_coda_we_lr{_tag}_d1536'] = dict(
        SPECS['dotpair_c6_r1_inj_lin_si_coda_we_lr14'], lr_scale=_lr, config=D1536)
# L118 (2 Dec): at d1536 both the (1, 6, 1) core (L116) and Huginn's k = 1 truncation (L113) bring the DOT lead back to
# about 0.04. Test them at d2048 (where the full-backprop (2, 4, 2) lead fell to 0.025), combine them, and close the
# open LR edges: (2, 4, 2) truncated at d2048 x0.25 / x0.35; (1, 6, 1) d1536 x0.7 (L116 edge); (1, 6, 1) truncated at
# d1536 x0.5 and d2048 x0.35 / x0.5
SPECS['dotpair_c6_r1_inj_lin_si_coda_we_lr07_d1536'] = dict(
    SPECS['dotpair_c6_r1_inj_lin_si_coda_we_lr14'], lr_scale=.7, config=D1536)
for _lr, _tag in ((.35, '035'), (.5, '05')):
    SPECS[f'dotpair_c6_r1_inj_lin_si_coda_we_lr{_tag}_d2048'] = dict(
        SPECS['dotpair_c6_r1_inj_lin_si_coda_we_lr14'], lr_scale=_lr, config=D2048)
for _base in ('dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr025_d2048', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr035_d2048',
              'dotpair_c6_r1_inj_lin_si_coda_we_lr05_d1536', 'dotpair_c6_r1_inj_lin_si_coda_we_lr035_d2048',
              'dotpair_c6_r1_inj_lin_si_coda_we_lr05_d2048', 'dotpair_c6_r1_inj_lin_si_coda_we_lr07_d1536'):  # x0.7 d1536: L118 edge
    SPECS[_base.replace('_we_', '_we_tbp_')] = dict(SPECS[_base], dotrec=dict(SPECS[_base]['dotrec'], full_backprop=False))
# L120 (user, 2 Dec: has Huginn (1, 6, 1) been tried?): Huginn original recipe with prelude 1, core 6, coda 1 at r-mean 1
# (the layout control for DOT (1, 6, 1), L106 / L116); d768 x2.0 / x2.8 and d1536 x0.7 / x1.0 (the (2, 4, 2) optima)
_H6 = dict(SPECS['huginn_c4_r1_lr28'], full=dict(SPECS['huginn_c4_r1_lr28']['full'], core=6))
for _lr, _tag, _cfg in ((2.0, '20', None), (2.8, '28', None), (.7, '07_d1536', D1536), (1.0, '10_d1536', D1536),
                        (.35, '035_d2048', D2048), (.5, '05_d2048', D2048)):  # d2048: L118 made it the key control
    SPECS[f'huginn_p1c6c1_r1_lr{_tag}'] = dict(_H6, lr_scale=_lr, **({'config': _cfg} if _cfg else {}))
# L121 (user, 2 Dec): ONE shared we translator (loop and coda, recipient codes) in the current main recipe: (2, 4, 2),
# Huginn's k = 1 truncation; d768 x1.4 and d1536 x0.35
for _base in ('dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr035_d1536'):
    SPECS[_base.replace('_we_tbp_', '_we1_tbp_')] = dict(SPECS[_base], dotrec=dict(SPECS[_base]['dotrec'], pair_shared_we=True))
# L122 (user, 2 Dec): state-dependent injection strength per token, g(s) W n(e), in the current main recipe ((2, 4, 2),
# k = 1 truncation); d768 x1.4 and d1536 x0.35
for _base in ('dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr035_d1536'):
    SPECS[_base.replace('_we_tbp_', '_wesg_tbp_')] = dict(SPECS[_base], dotrec=dict(SPECS[_base]['dotrec'], t_sgate=True))
    SPECS[_base.replace('_we_tbp_', '_wesgc_tbp_')] = dict(SPECS[_base], dotrec=dict(SPECS[_base]['dotrec'], t_sgate='cos'))
    SPECS[_base.replace('_we_tbp_', '_wesgl_tbp_')] = dict(SPECS[_base], dotrec=dict(SPECS[_base]['dotrec'], t_sgate='lowrank'))
# L126 (user, 2 Dec): baselines exactly as published, DOT keeps GQA. Huginn's published attention is MHA (kv heads = q heads;
# official raven_modeling_minimal.py has no GQA), so Huginn (2, 4, 2) MHA at d768 / d1536 / d2048, two LRs each around the
# GQA optima, compared with the existing GQA DOT arms. In MHA the port is the official math (parity test, 4/4 heads).
_MHA = lambda cfg: dict(cfg, kv_heads=cfg['heads'])
_D768 = dict(d=768, heads=12, kv_heads=4, head_dim=64, ff=2048)
for _lr, _tag, _cfg in ((2.0, '20', _D768), (2.8, '28', _D768), (.7, '07_d1536', D1536), (1.0, '10_d1536', D1536),
                        (.35, '035_d2048', D2048), (.5, '05_d2048', D2048)):
    SPECS[f'huginn_p2c4c2_r1_mha_lr{_tag}'] = dict(SPECS['huginn_p2c4c2_r1_lr28'], lr_scale=_lr, config=_MHA(_cfg))
    # the same arms run with the authors' own model code (efficient_llm/baselines/huginn_official): L126 uses these
    SPECS[f'huginn_off_p2c4c2_r1_lr{_tag}'] = dict(SPECS[f'huginn_p2c4c2_r1_mha_lr{_tag}'],
                                                  full=dict(SPECS['huginn_p2c4c2_r1_lr28']['full'], kind='huginn_official'))
# Ouro with the authors' own model code (efficient_llm/baselines/ouro_official; published MHA, rope_theta 1e6), T = 4 as
# published, d768 at the f19 LR and two neighbours; needs envs/ouro_env.txt (transformers 4.55.0)
for _lr, _tag in ((1.0, '10'), (.7, '07'), (1.4, '14')):
    SPECS[f'ouro_off_t4_lr{_tag}'] = dict(SPECS['ouro_t4'], lr_scale=_lr, config=_MHA(_D768),
                                         full=dict(SPECS['ouro_t4']['full'], kind='ouro_official'))
# MoR with the authors' own model code (efficient_llm/baselines/mor_official; published GQA 3:1 = our 12 / 4 at d768),
# Middle-Cycle 1 + 3 + 1 as mor_mc3, three LRs; needs envs/mor_env.txt (transformers 4.52.4, omegaconf)
for _lr, _tag in ((1.0, '10'), (1.4, '14'), (2.0, '20')):
    SPECS[f'mor_off_mc3_lr{_tag}'] = dict(SPECS['mor_mc3'], lr_scale=_lr, full=dict(SPECS['mor_mc3']['full'], kind='mor_official'))
# L111 (1 Dec): fairness control for L109 / L109b: Huginn (2, 4, 2) with the same readout value residual, d768 x2.8
SPECS['huginn_p2c4c2_r1_vres_lr28'] = dict(SPECS['huginn_p2c4c2_r1_lr28'],
                                           full=dict(SPECS['huginn_p2c4c2_r1_lr28']['full'], value_residual=True))
# L87 shifted (30 Nov, before launch): the deeper layouts need lower LRs (L98b), so the d2048 4-core LRs move down one
# step: DOT x0.35 / x0.5, Huginn x1.0 / x1.4
SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr035_d2048'] = dict(
    SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr05_d2048'], lr_scale=.35)
SPECS['huginn_c4_r1_lr10_d2048'] = dict(SPECS['huginn_c4_r1_lr14_d2048'], lr_scale=1.0)
# L87b (only if L87 ends at an edge): one more step down per side
SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr025_d2048'] = dict(
    SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr05_d2048'], lr_scale=.25)
SPECS['huginn_c4_r1_lr07_d2048'] = dict(SPECS['huginn_c4_r1_lr14_d2048'], lr_scale=.7)
# L95 (user, 30 Nov): the we MLP anchor bounded, norm_a(MLP(n(e))) (RMSNorm, learned gain), for the collapsed 3-layer
# anchor (L88a) and the working one-layer 4096 anchor
for _a in ('dotpair_rand_inj_mlp2k4k2k_si_coda_we_lr14', 'dotpair_rand_inj_mlp4096_si_coda_we_lr14'):
    SPECS[_a.replace('_we_', '_we_anorm_')] = dict(SPECS[_a], dotrec=dict(SPECS[_a]['dotrec'], t_anorm=True))
# L101 (30 Nov, idea 5: combine the best components): the best native d768 anchor (MLP-4096 with a normed anchor) plus
# the L97 self-distillation (lambda 0.5), so the best native quality and the best low-r quality in one model
SPECS['dotpair_rand_inj_mlp4096_si_coda_we_anorm_sd05_lr14'] = dict(
    SPECS['dotpair_rand_inj_mlp4096_si_coda_we_anorm_lr14'],
    dotrec=dict(SPECS['dotpair_rand_inj_mlp4096_si_coda_we_anorm_lr14']['dotrec'], distill=.5))

# L34: the 4x-token versions of the B200 batch (built from the registered 1x specs; only the step count changes)
SPECS.update({f'{a}_4x': dict(SPECS[a], steps=49152) for a in (
    'huginn_r3_lr28', 'dotpair_rand_inj_t512_si_lr14', 'dotfull_rand_inj_t512_si_lr14', 'dotshared_rand_t512_si_lr14',
    # L38 (second B200 batch): the coda arms of L35-L37
    'dotpair_rand_inj_t512_si_coda_lr14', 'dotfull_rand_inj_t512_si_coda_lr14', 'dotshared_rand_t512_si_coda_lr14',
    'dotpair_rand_inj_t512_si_coda_not_lr14', 'dotpair_rand_inj_lin_si_coda_lr14',
    # L40 (third B200 batch)
    'dotfull_rand_inj_t512_si_coda3_lr14', 'huginn_r3_lr20_adamw', 'huginn_r3_lr14_adamw',
    # L45
    'dotpair_rand_inj_lin_si_coda_lr14_d1024', 'huginn_r3_lr28_d1024', 'huginn_r3_lr14_adamw_d1024',
    'dense8_sq_lr10_fa_d1024',
    # L47
    'dotpair_rand_inj_lin_si_coda_lr14_d1536', 'huginn_r3_lr28_d1536', 'huginn_r3_lr14_adamw_d1536',
    'dense8_sq_lr10_fa_d1536',
    # L50
    'dotpair_rand_inj_lin_si_coda_lr10_d1536', 'dotpair_rand_inj_lin_si_coda_lr20_d1536', 'huginn_r3_lr20_d1536',
    'huginn_r3_lr40_d1536',
    # L55
    'dotpair_rand_inj_lin_si_coda_lr10_d1024', 'dotpair_rand_inj_lin_si_coda_lr20_d1024', 'huginn_r3_lr20_d1024',
    'huginn_r3_lr40_d1024', 'dotpair_rand_inj_lin_si_coda_lr20', 'huginn_r3_lr20', 'huginn_r3_lr40',
    # L61
    'dotpair_rand_inj_lin1_si_coda_lr14', 'dotpair_rand_inj_lin1_si_coda_lr10_d1024',
    'dotpair_rand_inj_lin1_si_coda_lr10_d1536', 'dotpair_rand_inj_lin1_si_coda_r2_lr10_d1536',
    # L66
    'dotpair_rand_inj_lin_si_coda_we_lr14', 'dotpair_rand_inj_lin_si_coda_we_lr10_d1024',
    'dotpair_rand_inj_lin_si_coda_we_lr10_d1536', 'dotfull_rand_inj_lin_si_coda3_lr14',
    # L69
    'dotpair_rand_inj_lin_si_coda_we_lr10_d2048', 'dotpair_rand_inj_lin_si_coda_we_lr07_d2048', 'huginn_r3_lr28_d2048',
    'huginn_r3_lr20_d2048',
    # L71
    'dotfull_rand_inj_lin_si_coda3_we_lr14', 'dotfull_rand_inj_lin_si_cyc_we_lr14', 'dotfull_rand_inj_lin_si_cyc_we_r2_lr14',
    'dotfull_rand_inj_lin_si_mcoda_we_lr14', 'dotfull_rand_inj_lin_si_cyc_lr14', 'dotfull_rand_inj_lin_si_cyc_r2_lr14',
    'dotfull_rand_inj_lin_si_mcoda_lr14', 'dotpair_rand_inj_lin_si_coda_we_r2_lr14',
    # L72, L73
    'dotpair_rand_inj_lin_si_coda_we_lr10', 'huginn_r3_lr10_adamw',
    # L74
    'dotpair_rand_inj_lin_si_coda_we_tbp_lr14', 'dotpair_rand_inj_lin_si_coda_we_tbp_lr10_d1536',
    # L75
    'huginn_r3_lr28_fullbp', 'huginn_r3_lr14_adamw_fullbp', 'huginn_r3_lr20_fullbp_d1536', 'huginn_r3_lr28_fullbp_d1536',
    # L76
    'dotpair_rand_inj_lin_si_coda_we_lr05_d2048', 'huginn_r3_lr14_d2048', 'huginn_r3_lr56_d1024',
    # L77
    'dotpair_rand_inj_lin_si_coda_we_ellis_lr14', 'dotpair_rand_inj_lin_si_coda_we_ellis_lr28',
    # L78
    'dotpair_rand_inj_mlp768_si_coda_we_lr14', 'dotpair_rand_inj_mlp2048_si_coda_we_lr14',
    'dotpair_rand_inj_mlp768x2_si_coda_we_lr14', 'dotpair_rand_inj_mlp4096_si_coda_we_lr14',
    # L79
    'dotpair_c4_r1_inj_lin_si_coda_we_lr14', 'dotpair_c4_r1_inj_lin_si_coda_we_tmid2_lr14',
    'dotpair_c4_r1_inj_lin_si_coda_we_tmid123_lr14', 'dotpair_c4_r1_inj_mlp2048_si_coda_we_lr14', 'huginn_c4_r1_lr28',
    # L94, L95
    'dotpair_rand_inj_lin_si_coda_sprev_lr14', 'dotpair_rand_inj_lin_si_coda_catpre_lr14',
    'dotpair_rand_inj_lin_si_coda_catpost_lr14', 'dotpair_rand_inj_lin_si_coda_sres_lr14',
    'dotpair_rand_inj_mlp2k4k2k_si_coda_we_anorm_lr14', 'dotpair_rand_inj_mlp4096_si_coda_we_anorm_lr14',
    'dotpair_rand_inj_lin_si_coda_sres_p05_lr14', 'dotpair_rand_inj_lin_si_coda_sres_g05_lr14',
    'dotpair_rand_inj_lin_si_coda_we_dlearn_lr14', 'dotpair_rand_inj_lin_si_coda_we_dsin_lr14',
    'dotpair_rand_inj_lin_si_coda_we_dsinp_lr14', 'dotpair_rand_inj_lin_si_coda_we_dlearnfilm_lr14',
    'dotpair_rand_inj_lin_si_coda_we_sd05_lr14', 'dotpair_rand_inj_mlp4096_si_coda_we_anorm_sd05_lr14',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr10_d1536',
    'huginn_p2c4c2_r1_lr28', 'huginn_p2c4c2_r1_lr20_d1536', 'huginn_p2c4c2_r1_vres_lr28',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr035_d1536',
    'dotpair_rand_inj_lin_si_coda_we_drope_lr14', 'dotpair_rand_inj_lin_si_coda_we_proj_lr14',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_proj_lr14',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr025_d2048', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr035_d2048',
    'huginn_p2c4c2_r1_lr035_d2048', 'huginn_p2c4c2_r1_lr05_d2048', 'huginn_p2c4c2_r1_lr07_d2048',
    'huginn_p1c6c1_r1_lr20', 'huginn_p1c6c1_r1_lr28', 'huginn_p1c6c1_r1_lr07_d1536', 'huginn_p1c6c1_r1_lr10_d1536',
    'huginn_p1c6c1_r1_lr035_d2048', 'huginn_p1c6c1_r1_lr05_d2048',
    'huginn_p2c4c2_r1_mha_lr20', 'huginn_p2c4c2_r1_mha_lr28', 'huginn_p2c4c2_r1_mha_lr07_d1536',
    'huginn_p2c4c2_r1_mha_lr10_d1536', 'huginn_p2c4c2_r1_mha_lr035_d2048', 'huginn_p2c4c2_r1_mha_lr05_d2048',
    'huginn_off_p2c4c2_r1_lr20', 'huginn_off_p2c4c2_r1_lr28', 'huginn_off_p2c4c2_r1_lr07_d1536',
    'huginn_off_p2c4c2_r1_lr10_d1536', 'huginn_off_p2c4c2_r1_lr035_d2048', 'huginn_off_p2c4c2_r1_lr05_d2048',
    'ouro_off_t4_lr10', 'ouro_off_t4_lr07', 'ouro_off_t4_lr14',
    'mor_off_mc3_lr10', 'mor_off_mc3_lr14', 'mor_off_mc3_lr20',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_we1_tbp_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we1_tbp_lr035_d1536',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_wesg_tbp_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_wesg_tbp_lr035_d1536',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_wesgc_tbp_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_wesgc_tbp_lr035_d1536',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_wesgl_tbp_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_wesgl_tbp_lr035_d1536',
    'dotpair_c6_r1_inj_lin_si_coda_we_lr035_d1536', 'dotpair_c6_r1_inj_lin_si_coda_we_lr05_d1536',
    'dotpair_c6_r1_inj_lin_si_coda_we_lr07_d1536', 'dotpair_c6_r1_inj_lin_si_coda_we_lr035_d2048',
    'dotpair_c6_r1_inj_lin_si_coda_we_lr05_d2048', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr025_d2048',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr035_d2048', 'dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr05_d1536',
    'dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr035_d2048', 'dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr05_d2048',
    'dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr07_d1536',
    'dotpair_c6_r1_inj_lin_si_coda_we_lr10', 'dotpair_c6_r1_inj_lin_si_coda_we_lr14', 'dotpair_c6_r1_inj_lin_si_coda_we_lr07',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_vres_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_vres_lr035_d1536',
    'dotpair_c6_r1_inj_lin_si_coda_we_vres_lr14',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr05_d1536', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr07_d1536',
    'huginn_p2c4c2_r1_lr14_d1536', 'huginn_p2c4c2_r1_lr28_d1536',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr035_d1536', 'huginn_p2c4c2_r1_lr10_d1536',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr025_d1536', 'huginn_p2c4c2_r1_lr07_d1536',
    'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr10', 'huginn_p2c4c2_r1_lr20',
    'dotpair_c4_r1_inj_lin_si_coda_we_lr035_d2048', 'huginn_c4_r1_lr10_d2048',
    'dotpair_c4_r1_inj_lin_si_coda_we_lr025_d2048', 'huginn_c4_r1_lr07_d2048',
    # L93
    'huginn_r8k2_lr28', 'huginn_r8k2_lr28_fullbp', 'dotpair_rand_inj_lin_si_coda_we_r8k2_lr14',
    'dotpair_rand_inj_lin_si_coda_we_r8k2_tbp_lr14',
    # L90
    'dotpair_rand_inj_lin_si_coda_we_lr025_d3072', 'dotpair_rand_inj_lin_si_coda_we_lr035_d3072', 'huginn_r3_lr10_d3072',
    'huginn_r3_lr14_d3072', 'huginn_r3_lr07_d3072', 'dotpair_rand_inj_lin_si_coda_we_lr018_d3072',
    'dotpair_rand_inj_lin_si_coda_we_lr05_d3072', 'huginn_r3_lr05_d3072', 'huginn_r3_lr035_d3072',
    'huginn_r3_lr10_d2048', 'huginn_r3_lr07_d2048', 'huginn_r3_lr14_d1536', 'dotpair_rand_inj_lin_si_coda_we_lr05_d1536',
    'dotpair_rand_inj_lin_si_coda_we_lr07_d3072',
    # L89
    'dotpair_rand_inj_mlp4096_si_coda_we_tbp_lr14',
    # L88
    'dotpair_rand_inj_mlp2048x2_si_coda_we_lr14', 'dotpair_rand_inj_mlp2k4k2k_si_coda_we_lr14',
    'dotpair_rand_inj_mlp4096_si_coda_we_lr05_d1536', 'dotpair_rand_inj_mlp8192_si_coda_we_lr07_d1536', 'dotpair_rand_inj_mlp8192_si_coda_we_lr05_d1536',
    'dotpair_rand_inj_mlp8192_si_coda_we_lr10_d1536', 'dotpair_rand_inj_lin_si_coda_we_lr07_d1536',
    'dotpair_rand_inj_mlp4096x2_si_coda_we_lr07_d1536', 'dotpair_rand_inj_mlp4k8k4k_si_coda_we_lr07_d1536',
    # L87
    'dotpair_c4_r1_inj_lin_si_coda_we_lr05_d2048', 'dotpair_c4_r1_inj_lin_si_coda_we_lr07_d2048', 'huginn_c4_r1_lr14_d2048',
    'huginn_c4_r1_lr20_d2048',
    # L85, L86
    'dotpair_rand_inj_mlp4096_si_coda_we_lr10', 'dotpair_rand_inj_mlp4096_si_coda_we_r2_lr14',
    'dotpair_c4_r1_inj_lin_si_coda_we_lr20', 'huginn_c4_r1_lr40', 'dotpair_rand_inj_mlp4096_si_coda_we_lr07_d1536',
    'dotpair_rand_inj_lin_si_coda_we_lr035_d2048',
    # L82, L83, L84
    'dotpair_c4_r1_inj_mlp4096_si_coda_we_lr14', 'dotpair_rand_inj_lin_si_coda_we_pre8192_lr14', 'dotpair_rand_inj_mlp4096_si_coda_we_lr10_d1536', 'dotpair_c4_r1_inj_lin_si_coda_we_lr10',
    'dotpair_c4_r1_inj_lin_si_coda_we_lr10_d1536', 'huginn_c4_r1_lr20', 'huginn_c4_r1_lr20_d1536',
    'huginn_c4_r1_lr28_fullbp')})
# speed (user, 29 Nov): the L71 full-backprop arms keep their activations instead of checkpointing each recurrence
# (identical values and gradients, tests/test_dot_recurrent.NoCheckpointTests; about 15% less step time, more memory)
for _a in ('dotfull_rand_inj_lin_si_coda3_we_lr14', 'dotfull_rand_inj_lin_si_cyc_we_lr14', 'dotfull_rand_inj_lin_si_cyc_we_r2_lr14',
           'dotfull_rand_inj_lin_si_mcoda_we_lr14', 'dotfull_rand_inj_lin_si_cyc_lr14', 'dotfull_rand_inj_lin_si_cyc_r2_lr14',
           'dotfull_rand_inj_lin_si_mcoda_lr14', 'dotpair_rand_inj_lin_si_coda_we_r2_lr14',
           'dotpair_rand_inj_lin_si_coda_we_ellis_lr14', 'dotpair_rand_inj_lin_si_coda_we_ellis_lr28',
           'dotpair_rand_inj_mlp768_si_coda_we_lr14', 'dotpair_rand_inj_mlp2048_si_coda_we_lr14',
           'dotpair_rand_inj_mlp768x2_si_coda_we_lr14', 'dotpair_rand_inj_mlp4096_si_coda_we_lr14',
           'dotpair_c4_r1_inj_lin_si_coda_we_lr14',
           'dotpair_c4_r1_inj_lin_si_coda_we_tmid2_lr14', 'dotpair_c4_r1_inj_lin_si_coda_we_tmid123_lr14',
           'dotpair_c4_r1_inj_mlp2048_si_coda_we_lr14', 'dotpair_c4_r1_inj_mlp4096_si_coda_we_lr14',
           'dotpair_rand_inj_lin_si_coda_we_pre8192_lr14', 'dotpair_c4_r1_inj_lin_si_coda_we_lr20',
           'dotpair_rand_inj_mlp4096_si_coda_we_lr07_d1536', 'dotpair_rand_inj_mlp4096_si_coda_we_lr10',
           'dotpair_rand_inj_mlp4096_si_coda_we_r2_lr14', 'dotpair_c4_r1_inj_lin_si_coda_we_lr05_d2048',
           'dotpair_rand_inj_mlp2048x2_si_coda_we_lr14', 'dotpair_rand_inj_mlp2k4k2k_si_coda_we_lr14',
           'dotpair_rand_inj_lin_si_coda_we_lr025_d3072', 'dotpair_rand_inj_lin_si_coda_we_lr035_d3072',
           'dotpair_rand_inj_lin_si_coda_we_lr018_d3072', 'dotpair_rand_inj_lin_si_coda_we_lr05_d3072',
           'dotpair_rand_inj_lin_si_coda_we_lr07_d3072', 'dotpair_rand_inj_lin_si_coda_we_lr05_d1536',
           'dotpair_rand_inj_lin_si_coda_we_r8k2_lr14', 'dotpair_rand_inj_lin_si_coda_sprev_lr14',
           'dotpair_rand_inj_lin_si_coda_catpre_lr14', 'dotpair_rand_inj_lin_si_coda_catpost_lr14',
           'dotpair_rand_inj_lin_si_coda_sres_lr14', 'dotpair_rand_inj_mlp2k4k2k_si_coda_we_anorm_lr14',
           'dotpair_rand_inj_mlp4096_si_coda_we_anorm_lr14', 'dotpair_rand_inj_lin_si_coda_sres_p05_lr14',
           'dotpair_rand_inj_lin_si_coda_sres_g05_lr14', 'dotpair_rand_inj_lin_si_coda_we_dlearn_lr14',
           'dotpair_rand_inj_lin_si_coda_we_dsin_lr14', 'dotpair_rand_inj_lin_si_coda_we_dsinp_lr14',
           'dotpair_rand_inj_lin_si_coda_we_dlearnfilm_lr14', 'dotpair_rand_inj_lin_si_coda_we_sd05_lr14',
           'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr10_d1536',
           'dotpair_c6_r1_inj_lin_si_coda_we_lr10', 'dotpair_c6_r1_inj_lin_si_coda_we_lr14', 'dotpair_c6_r1_inj_lin_si_coda_we_lr07',
           'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_vres_lr14', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_vres_lr035_d1536',
           'dotpair_c6_r1_inj_lin_si_coda_we_vres_lr14',
           'dotpair_rand_inj_lin_si_coda_we_drope_lr14', 'dotpair_rand_inj_lin_si_coda_we_proj_lr14',
           'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_proj_lr14',
           'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr025_d2048', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr035_d2048',
           'dotpair_c6_r1_inj_lin_si_coda_we_lr035_d1536', 'dotpair_c6_r1_inj_lin_si_coda_we_lr05_d1536',
           'dotpair_c6_r1_inj_lin_si_coda_we_lr07_d1536', 'dotpair_c6_r1_inj_lin_si_coda_we_lr035_d2048',
           'dotpair_c6_r1_inj_lin_si_coda_we_lr05_d2048',
           'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr05_d1536', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr07_d1536',
           'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr035_d1536', 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr025_d1536',
           'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr10', 'dotpair_c4_r1_inj_lin_si_coda_we_lr035_d2048',
           'dotpair_c4_r1_inj_lin_si_coda_we_lr025_d2048', 'dotpair_rand_inj_mlp4096_si_coda_we_anorm_sd05_lr14',
           'dotpair_rand_inj_mlp4096_si_coda_we_lr05_d1536', 'dotpair_rand_inj_mlp8192_si_coda_we_lr07_d1536', 'dotpair_rand_inj_mlp8192_si_coda_we_lr05_d1536',
    'dotpair_rand_inj_mlp8192_si_coda_we_lr10_d1536', 'dotpair_rand_inj_lin_si_coda_we_lr07_d1536',
           'dotpair_rand_inj_mlp4096x2_si_coda_we_lr07_d1536', 'dotpair_rand_inj_mlp4k8k4k_si_coda_we_lr07_d1536',
           'dotpair_c4_r1_inj_lin_si_coda_we_lr07_d2048',
           'dotpair_rand_inj_mlp4096_si_coda_we_lr10_d1536',
           'dotpair_c4_r1_inj_lin_si_coda_we_lr10', 'dotpair_c4_r1_inj_lin_si_coda_we_lr10_d1536'):
    SPECS[f'{_a}_4x'] = dict(SPECS[f'{_a}_4x'], dotrec=dict(SPECS[f'{_a}_4x']['dotrec'], no_ckpt=True))
# L102 (user, 30 Nov: train normally, then a short KL phase for faster inference at the old quality): runs continued
# from a finished we run by scripts/depth_distill_finetune.py; the same model, registered so every tool loads them
# L104: the same phase on the r-mean 8 we DOT (L93), where the depth curve leaves room to cut recurrences
for _base in ('dotpair_rand_inj_lin_si_coda_we_lr14', 'dotpair_rand_inj_lin_si_coda_we_r8k2_lr14'):
    for _tag in ('ftkl', 'ftce'):
        SPECS[f'{_base}_{_tag}_4x'] = dict(SPECS[f'{_base}_4x'], ft_of=f'{_base}_4x')
# L108 (user, 1 Dec): longer training of Huginn's (2, 4, 2) comparison (d768, each side's best mean 4x LR), on the
# 4x rows followed by the E2X continuation (rows dir with an 'extension', scripts/local_screen.load)
for _a in ('dotpair_c4_p2c2_r1_inj_lin_si_coda_we_lr14', 'huginn_p2c4c2_r1_lr28'):
    SPECS[f'{_a}_8x'] = dict(SPECS[f'{_a}_4x'], steps=98304)
    SPECS[f'{_a}_16x'] = dict(SPECS[f'{_a}_4x'], steps=196608)
# L117 (2 Dec): does the 25%-cheaper (1, 4, 1) DOT still match Huginn (2, 4, 2) at 8x tokens (L108 shows the lead shrinks)?
SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14_8x'] = dict(SPECS['dotpair_c4_r1_inj_lin_si_coda_we_lr14_4x'], steps=98304)
# L123 (user, 2 Dec: compare at equal training time): the truncated (2, 4, 2) DOT given Huginn's 4x wall-clock (B200 seed 0:
# DOT 2806 s vs Huginn 3713 s at d768, 5167 s vs 6433 s at d1536), i.e. 65536 steps (x1.333) and 61440 steps (x1.25)
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14_tm'] = dict(SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14_4x'],
                                                                 steps=65536)
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr035_d1536_tm'] = dict(
    SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr035_d1536_4x'], steps=61440)
# L119 (2 Dec): the truncated (2, 4, 2) DOT (the default since L113) at 8x, against the L108 Huginn 8x arms
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14_8x'] = dict(SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14_4x'],
                                                                 steps=98304)
# L127 (2 Dec): the best DOT layout, (1, 6, 1) with k = 1 truncation, at d768 4x and 8x (does it keep the lead with more tokens?)
SPECS['dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr14'] = dict(
    SPECS['dotpair_c6_r1_inj_lin_si_coda_we_lr14'],
    dotrec=dict(SPECS['dotpair_c6_r1_inj_lin_si_coda_we_lr14']['dotrec'], full_backprop=False))
SPECS['dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr14_4x'] = dict(SPECS['dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr14'], steps=49152)
SPECS['dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr14_8x'] = dict(SPECS['dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr14'], steps=98304)
# L128 (2 Dec): Huginn (2, 4, 2) as published (authors' code, MHA) at d768 8x, the faithful baseline for L119 / L127
SPECS['huginn_off_p2c4c2_r1_lr28_8x'] = dict(SPECS['huginn_off_p2c4c2_r1_lr28_4x'], steps=98304)
# L130 (2 Dec, proposed after L126 d768 s0: MHA gives Huginn ~0.03): the truncated DOT arms with MHA too (kv heads = q
# heads, everything else unchanged), (2, 4, 2) and (1, 6, 1) at d768 / d1536 / d2048, at each arm's GQA LR; the GQA arms stay
# the main line
for _base, _cfg in (('dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14', _D768), ('dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr14', _D768),
                    ('dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr035_d1536', D1536),
                    ('dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr05_d1536', D1536),
                    ('dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr035_d2048', D2048),
                    ('dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr035_d2048', D2048)):
    _mha = _base.replace('_we_tbp_', '_we_tbp_mha_')
    SPECS[_mha] = dict(SPECS[_base], config=_MHA(_cfg))
    SPECS[f'{_mha}_4x'] = dict(SPECS[_mha], steps=49152)
# L132 (user, 3 Dec): side by side with Parcae and with a properly tuned dense model.
# (a) dense8 (same 8 layers, same GQA config as DOT) LR sweep at 4x, and at x1.25 steps (61440) for training-compute
#     parity with truncated DOT at r-bar = 1 (forward ~12-14 layer passes, backward 8: ~1.17-1.25x dense8 FLOPs)
for _lr, _tag in ((.7, '07'), (1.0, '10'), (1.4, '14')):
    SPECS[f'dense8_sq_lr{_tag}_fa_4x'] = dict(SPECS['dense8'], emb_sqrt_d=True, lr_scale=_lr, fast_attn=True, steps=49152)
    SPECS[f'dense8_sq_lr{_tag}_fa_c125'] = dict(SPECS[f'dense8_sq_lr{_tag}_fa_4x'], steps=61440)
for _lr, _tag in ((.5, '05'), (.7, '07'), (1.0, '10')):
    SPECS[f'dense8_sq_lr{_tag}_fa_d1536_4x'] = dict(SPECS['dense8_sq_lr10_fa_d1536_4x'], lr_scale=_lr)
    SPECS[f'dense8_sq_lr{_tag}_fa_d1536_c125'] = dict(SPECS[f'dense8_sq_lr{_tag}_fa_d1536_4x'], steps=61440)
# (user, 3 Dec 03:30: tune the LR once, on one seed and a short budget, then apply it to every seed and the long runs)
# the 1x (12288-step) sweep arms; dense8_sq_lr10_fa / _lr14_fa / _lr10_fa_d1536 already exist with these exact specs
SPECS['dense8_sq_lr07_fa'] = dict(SPECS['dense8_sq_lr07_fa_4x'], steps=12288)
for _tag in ('05', '07'):
    SPECS[f'dense8_sq_lr{_tag}_fa_d1536'] = dict(SPECS[f'dense8_sq_lr{_tag}_fa_d1536_4x'], steps=12288)
# (b) DOT ablations isolating its two differences from Parcae: the loop translator combines with Parcae's diagonal decay
#     instead of renormalising (t_decay); no T_out before the coda (final_t=False); and both
for _base in ('dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14_4x', 'dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr05_d1536_4x'):
    _d = SPECS[_base]['dotrec']
    SPECS[_base.replace('_we_tbp_', '_wedecay_tbp_')] = dict(SPECS[_base], dotrec=dict(_d, t_decay=True))
    SPECS[_base.replace('_we_tbp_', '_wenotout_tbp_')] = dict(SPECS[_base], dotrec=dict(_d, final_t=False))
    SPECS[_base.replace('_we_tbp_', '_wedecaynotout_tbp_')] = dict(SPECS[_base], dotrec=dict(_d, t_decay=True, final_t=False))
# L131 (2 Dec): the state gates of L122 (V1 scalar, V3 cos, V5 low-rank) on the best DOT layout, (1, 6, 1) with k = 1
# truncation, at d1536 x0.5; seed-0 screen first (user: fewer repeats)
for _g, _mode in (('wesg', True), ('wesgc', 'cos'), ('wesgl', 'lowrank')):
    _b = 'dotpair_c6_r1_inj_lin_si_coda_we_tbp_lr05_d1536'
    SPECS[_b.replace('_we_tbp_', f'_{_g}_tbp_')] = dict(SPECS[_b], dotrec=dict(SPECS[_b]['dotrec'], t_sgate=_mode))
    SPECS[_b.replace('_we_tbp_', f'_{_g}_tbp_') + '_4x'] = dict(SPECS[_b.replace('_we_tbp_', f'_{_g}_tbp_')], steps=49152)
# L133 (user, 3 Dec: "is Parcae at 1x better than dense"; side by side with DOT): Parcae and the dense Transformer of the
# Parcae paper, both with the authors' own code, optimizer (MuonAdamW) and schedule (efficient_llm/baselines/parcae_official,
# parcae_official_lm.py). Published head size 128 (MHA), FFN 4d, value embeddings; Parcae (2, 4, 2) with mean recurrence 2
# and backprop depth 1 (scored at r = 1: the same 8 layer passes as the 8-layer GPT); the GPT also at x1.25 steps (Parcae's
# mean training FLOPs are ~1.17x the GPT's). Published LR 8e-3 is for 32x our batch, so 2e-3 / 4e-3 / 8e-3.
_P768 = dict(d=768, heads=6, kv_heads=6, head_dim=128, ff=3072)
_P1536 = dict(d=1536, heads=12, kv_heads=12, head_dim=128, ff=6144)
for _lr, _lt in ((2e-3, '2e3'), (4e-3, '4e3'), (8e-3, '8e3')):
    for _sz, _cfg in (('', _P768), ('_d1536', _P1536)):
        _common = dict(blocks=4, loop=None, mix='full', var=False, fast_attn=True, lr_scale=_lr / 6e-4, config=_cfg)
        SPECS[f'parcae_off_p2c4c2_mu2_lr{_lt}{_sz}_4x'] = dict(
            _common, steps=49152, full=dict(kind='parcae_official', prelude=2, core=4, coda=2, mean_recurrence=2, backprop=1))
        SPECS[f'parcae_off_p2c4c2_mu2_lr{_lt}{_sz}'] = dict(SPECS[f'parcae_off_p2c4c2_mu2_lr{_lt}{_sz}_4x'], steps=12288)
        SPECS[f'parcae_gpt8_lr{_lt}{_sz}'] = dict(_common, blocks=8, steps=12288, full=dict(kind='parcae_gpt_official', layers=8))
        for _tag, _steps in (('4x', 49152), ('c125', 61440)):
            SPECS[f'parcae_gpt8_lr{_lt}{_sz}_{_tag}'] = dict(
                _common, blocks=8, steps=_steps, full=dict(kind='parcae_gpt_official', layers=8))
# L134 (user, 3 Dec: can DOT beat Parcae with its current differences, in Parcae's setup?): the official Parcae arm with
# DOT's loop combination, T_out and h_0 = e swapped in (ParcaeDotLM), at Parcae's LR from the 1x sweep; seeds 0 / 1
SPECS['parcae_dot_p2c4c2_mu2_lr4e3_4x'] = dict(SPECS['parcae_off_p2c4c2_mu2_lr4e3_4x'],
                                               full=dict(SPECS['parcae_off_p2c4c2_mu2_lr4e3_4x']['full'], kind='parcae_dot'))
SPECS['parcae_dot_p2c4c2_mu2_lr8e3_d1536_4x'] = dict(
    SPECS['parcae_off_p2c4c2_mu2_lr8e3_d1536_4x'], full=dict(SPECS['parcae_off_p2c4c2_mu2_lr8e3_d1536_4x']['full'], kind='parcae_dot'))
# L134b: Parcae + DOT's low-rank state gate (L131 wesgl passed at d1536) on the injection term of Parcae's update
for _a in ('parcae_off_p2c4c2_mu2_lr4e3_4x', 'parcae_off_p2c4c2_mu2_lr8e3_d1536_4x'):
    SPECS[_a.replace('parcae_off_', 'parcae_gate_')] = dict(SPECS[_a], full=dict(SPECS[_a]['full'], kind='parcae_gate'))
# L135 (user, 3 Dec): which of DOT's three differences beats Parcae: each one alone inside the official Parcae recipe, d1536
for _part, _tag in (('combine', 'dotcomb'), ('tout', 'dottout'), ('s0', 'dots0')):
    _a = 'parcae_dot_p2c4c2_mu2_lr8e3_d1536_4x'
    SPECS[_a.replace('parcae_dot_', f'parcae_{_tag}_')] = dict(SPECS[_a], full=dict(SPECS[_a]['full'], dot_parts=(_part,)))
# L136 (user, 3 Dec: DOT in Parcae + the state gate): DOT's L131 gates (low-rank wesgl, cos wesgc) on both translators of
# DOT inside the official Parcae recipe (ParcaeDotLM), d768 4e-3 and d1536 8e-3, seeds 0 / 1
for _g, _tag in (('lowrank', 'dotgl'), ('cos', 'dotgc')):
    for _a in ('parcae_dot_p2c4c2_mu2_lr4e3_4x', 'parcae_dot_p2c4c2_mu2_lr8e3_d1536_4x'):
        SPECS[_a.replace('parcae_dot_', f'parcae_{_tag}_')] = dict(SPECS[_a], full=dict(SPECS[_a]['full'], gate=_g))
# L137 (user, 4 Dec: does DOT-in-Parcae beat Parcae more clearly with a (1, 6, 1) layout; plus seeds 2 / 3 of the (2, 4, 2)
# pair): official Parcae and DOT-in-Parcae with prelude 1 / core 6 / coda 1 (same 8 unique layers, same 4 value-embedding
# tables, same parameters), at the (2, 4, 2) LRs; mean recurrence 2 (14 layer passes at r = 2, 8 at r = 1)
for _lt, _sz in (('4e3', ''), ('8e3', '_d1536')):
    for _tag in ('off', 'dot'):
        _a = f'parcae_{_tag}_p2c4c2_mu2_lr{_lt}{_sz}_4x'
        SPECS[_a.replace('_p2c4c2_', '_p1c6c1_')] = dict(SPECS[_a], full=dict(SPECS[_a]['full'], prelude=1, core=6, coda=1))
# L138 (user, 4 Dec: compare our DOT and DOT-in-Parcae fairly; does the value embedding help Parcae / DOT-in-Parcae?),
# d768, seed 0 first. Single swaps of one recipe ingredient in DOT-in-Parcae (2, 4, 2) at 4e-3, plus Parcae without value
# embeddings, plus our DOT at the same wall-clock as DOT-in-Parcae (B200: 281K vs 168K tokens/s -> x1.68 steps)
_PD = 'parcae_dot_p2c4c2_mu2_lr4e3_4x'
for _a in (_PD, 'parcae_off_p2c4c2_mu2_lr4e3_4x'):
    SPECS[_a.replace('_lr4e3_', '_lr4e3_nove_')] = dict(SPECS[_a], full=dict(SPECS[_a]['full'], no_ve=True))
SPECS[_PD.replace('_lr4e3_', '_lr4e3_pbatch_')] = dict(SPECS[_PD], full=dict(SPECS[_PD]['full'], depth='per-batch'))
SPECS[_PD.replace('_lr4e3_', '_lr4e3_ourblk_')] = dict(SPECS[_PD], full=dict(SPECS[_PD]['full'], blocks='ours'))
for _lr, _lt in ((8.4e-4, '8p4e4'), (2e-3, '2e3')):  # DOT's AdamW at DOT's tuned peak (6e-4 x 1.4) and a higher one
    SPECS[f'parcae_dot_p2c4c2_mu2_adamw_lr{_lt}_4x'] = dict(SPECS[_PD], lr_scale=_lr / 6e-4,
                                                         full=dict(SPECS[_PD]['full'], optim='adamw'))
SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14_eqt'] = dict(
    SPECS['dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14_4x'], steps=82432)
# L139 (user, 4 Dec: direction 1 with pure math): per-loop orthogonal transforms of the shared core weights in
# DOT-in-Parcae (2, 4, 2) d768 4e-3 (efficient_llm/warm_order/loop_rotation.py); loop 0 untouched, same transform at the
# same depth, 8 distinct transforms cycled (hdpow: powers of one step; givens: learned angles from 0)
for _k in ('sign', 'blk64', 'part25', 'hd', 'hdpow', 'haar', 'givens'):
    SPECS[f'parcae_dotrot_{_k}_ffn_p2c4c2_mu2_lr4e3_4x'] = dict(
        SPECS[_PD], full=dict(SPECS[_PD]['full'], rot=dict(kind=_k, where=('ffn',))))
for _k, _w, _tag in (('hd', ('qk',), 'qk'), ('hd', ('q',), 'q'), ('hd', ('ffn', 'qk'), 'ffnqk'), ('haar', ('qk',), 'qk')):
    SPECS[f'parcae_dotrot_{_k}_{_tag}_p2c4c2_mu2_lr4e3_4x'] = dict(
        SPECS[_PD], full=dict(SPECS[_PD]['full'], rot=dict(kind=_k, where=_w)))
# L140 (user, 4 Dec): (a) our DOT with Parcae's MuonAdamW (our blocks, data, schedule shape and depth sampler), at 4e-3
# (Parcae's d768 peak) and 2e-3, plus 4e-3 at the same wall-clock as DOT-in-Parcae; (b) "DOT looped + DOT dynamic order":
# DOT-in-Parcae (2, 4, 2) d768 with a loop-dependent order of the 4 core blocks, with / without a DOT translator between
# core blocks (shared or per boundary), and the translator alone as the control
_OD = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr14_4x'
for _lr, _lt in ((4e-3, '4e3'), (2e-3, '2e3')):
    SPECS[_OD.replace('_lr14_4x', f'_muon_lr{_lt}_4x')] = dict(SPECS[_OD], lr_scale=_lr / 6e-4,
                                                            dotrec=dict(SPECS[_OD]['dotrec'], optim='muon'))
SPECS[_OD.replace('_lr14_4x', '_muon_lr4e3_eqt')] = dict(SPECS[_OD.replace('_lr14_4x', '_muon_lr4e3_4x')], steps=82432)
for _o in ('cyc', 'rev', 'rand'):
    SPECS[f'parcae_dotord_{_o}_p2c4c2_mu2_lr4e3_4x'] = dict(SPECS[_PD], full=dict(SPECS[_PD]['full'], reorder=_o))
# user (4 Dec): only two kinds of T: 'all' = one single T (loop boundary, between core blocks, before the coda);
# 'shared' = the current loop T and T_out plus one extra T shared by every boundary between core blocks
# ('pos', one T per boundary, is kept only as a spec for completeness and is not run)
for _t, _tag in (('shared', 'tmid'), ('pos', 'tmidpos'), ('all', 'tall')):
    SPECS[f'parcae_dotord_cyc_{_tag}_p2c4c2_mu2_lr4e3_4x'] = dict(
        SPECS[_PD], full=dict(SPECS[_PD]['full'], reorder='cyc', tmid=_t))
SPECS['parcae_dottmid_p2c4c2_mu2_lr4e3_4x'] = dict(SPECS[_PD], full=dict(SPECS[_PD]['full'], tmid='shared'))
SPECS['parcae_dottall_p2c4c2_mu2_lr4e3_4x'] = dict(SPECS[_PD], full=dict(SPECS[_PD]['full'], tmid='all'))
# L140 (user, 4 Dec: "our DOT with the same attention heads and dims as Parcae?"): our DOT + Muon with Parcae's attention
# shape (MHA, 6 heads of 128: q / k / v all 768-wide); the FFN stays SwiGLU 2048 (same parameters as Parcae's ReLU^2 3072)
SPECS[_OD.replace('_lr14_4x', '_mha128_muon_lr4e3_4x')] = dict(
    SPECS[_OD.replace('_lr14_4x', '_muon_lr4e3_4x')], config=dict(_D768, heads=6, kv_heads=6, head_dim=128))
# L140 follow-up (4 Dec, after the 4x results: Muon 2e-3 >> 4e-3 for our DOT): a lower LR, the equal-wall-clock run at
# 2e-3, and Parcae's attention shape at 2e-3
SPECS[_OD.replace('_lr14_4x', '_muon_lr1e3_4x')] = dict(SPECS[_OD.replace('_lr14_4x', '_muon_lr4e3_4x')], lr_scale=1e-3 / 6e-4)
SPECS[_OD.replace('_lr14_4x', '_muon_lr2e3_eqt')] = dict(SPECS[_OD.replace('_lr14_4x', '_muon_lr2e3_4x')], steps=82432)
SPECS[_OD.replace('_lr14_4x', '_mha128_muon_lr2e3_4x')] = dict(
    SPECS[_OD.replace('_lr14_4x', '_mha128_muon_lr4e3_4x')], lr_scale=2e-3 / 6e-4)
SPECS[_OD.replace('_lr14_4x', '_mha128_muon_lr2e3_eqt')] = dict(SPECS[_OD.replace('_lr14_4x', '_mha128_muon_lr2e3_4x')], steps=82432)
# L143 (4 Dec, after our DOT + Muon 2e-3 at equal wall-clock beat DOT-in-Parcae at d768 s0): the d1536 version of the
# comparison. Our DOT (2, 4, 2) d1536 runs 154.7K tokens/s on the B200 vs DOT-in-Parcae d1536 85.2K -> x1.82 steps
# (89,088) for the same wall-clock; Muon at 1e-3 and 2e-3 (d768's best was 2e-3), at 4x and at equal wall-clock
_OD15 = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_lr035_d1536_4x'
for _lr, _lt in ((1e-3, '1e3'), (2e-3, '2e3')):
    SPECS[_OD15.replace('_lr035_d1536_4x', f'_muon_lr{_lt}_d1536_4x')] = dict(
        SPECS[_OD15], lr_scale=_lr / 6e-4, dotrec=dict(SPECS[_OD15]['dotrec'], optim='muon'))
    SPECS[_OD15.replace('_lr035_d1536_4x', f'_muon_lr{_lt}_d1536_eqt')] = dict(
        SPECS[_OD15.replace('_lr035_d1536_4x', f'_muon_lr{_lt}_d1536_4x')], steps=89088)
# L141 (user, 4 Dec "ok" to ReLU^2): Parcae's FFN form (ReLU^2, width 3072 = 4d; same parameters as our SwiGLU 2048) in
# our DOT + Muon 2e-3, with our GQA attention and with Parcae's attention shape (MHA 6 x 128)
for _base, _tag in (('_muon_lr2e3_4x', '_relu2_muon_lr2e3_4x'), ('_mha128_muon_lr2e3_4x', '_mha128_relu2_muon_lr2e3_4x')):
    _b = SPECS[_OD.replace('_lr14_4x', _base)]
    SPECS[_OD.replace('_lr14_4x', _tag)] = dict(_b, dotrec=dict(_b['dotrec'], mlp='relu2', mlp_ff=3072))
# L141 (user, 4 Dec: warm up identical copies in different core orders, then merge): DOT-in-Parcae (2, 4, 2) d768, K = 4
# copies (the 'cyc' orders, one per loop position), warm-up 2048 (short) or 12288 (long) steps on the same batches, then
# parameter + optimizer-state averaging and the usual training with the loop-dependent order. Position vectors: none,
# p_k at every loop of copy k ('every'), or only at loop k with depth bias and full backprop in the warm-up ('at_k').
# Controls: the loop order + position vectors from scratch (no warm-up), and the warm-up/merge with one order (no reorder)
_W = SPECS[_PD]['full']
for _tag, _w, _extra in (('s', dict(steps=2048), {}), ('l', dict(steps=12288), {}),
                         ('s_every', dict(steps=2048, pos='every'), dict(loop_pos=4)),
                         ('l_every', dict(steps=12288, pos='every'), dict(loop_pos=4)),
                         ('s_atkb', dict(steps=2048, pos='at_k', bias=True, full_bp=True), dict(loop_pos=4)),
                         ('l_atkb', dict(steps=12288, pos='at_k', bias=True, full_bp=True), dict(loop_pos=4))):
    SPECS[f'parcae_dotwarm_{_tag}_p2c4c2_mu2_lr4e3_4x'] = dict(
        SPECS[_PD], full=dict(_W, kind='parcae_dotwarm', reorder='cyc', warm=dict(k=4, **_w), **_extra))
SPECS['parcae_dotwarm_s_same_p2c4c2_mu2_lr4e3_4x'] = dict(
    SPECS[_PD], full=dict(_W, kind='parcae_dotwarm', warm=dict(k=4, steps=2048, same_order=True)))
SPECS['parcae_dotord_cyc_pos_p2c4c2_mu2_lr4e3_4x'] = dict(SPECS[_PD], full=dict(_W, reorder='cyc', loop_pos=4))
# L141 (user, 4 Dec: the early DOT trained with random layer orders lost nothing): one model, random core order per step
# for the first 25% (or for all of training), then the loop-dependent 'cyc' order; with a core translator; random per loop
for _tag, _ow, _extra in (('l', dict(steps=12288, mode='step'), {}), ('l_tmid', dict(steps=12288, mode='step'), dict(tmid='shared')),
                          ('l_loop', dict(steps=12288, mode='loop'), {}), ('all', dict(steps=49152, mode='step'), {})):
    SPECS[f'parcae_dotrwarm_{_tag}_p2c4c2_mu2_lr4e3_4x'] = dict(SPECS[_PD], full=dict(_W, reorder='cyc', order_warm=_ow, **_extra))
# L142 (user, 4 Dec: make the order-robust DOT sandwich, then take it looped): the 1x DOT sandwich (T -> M -> T, tied T
# with recipient ids, 3 middles; docs/DOT_SANDWICH_20261123.md). Phase A (first half): the plain sandwich at depth 3
# (sw_prior: token router with the fixed-order prior, which kept quality while using ~27 orders); phase B: a random
# depth of 3..9 steps per training step, revisiting middles (looping), routers of steps >= 3 copied from step (s mod 3).
# Controls: the same with the fixed cyclic order (a plain looped sandwich), and the routed loop without phase A.
_SWL = dict(blocks=4, loop=None, mix='sandwich', var=False, steps=12288, depth_eval=(3, 6, 9))
for _tag, _mode, _prior, _a in (('prior', 'route', True, .5), ('fixed', 'fixed', False, .5), ('prior_noa', 'route', True, 0.)):
    _sw = dict(depth=9, mode=_mode, residual='plain', recipient=True, loop_phase=dict(a=_a, depth_a=3, lo=3, hi=9))
    if _prior:
        _sw['prior'] = True
    SPECS[f'swl_{_tag}'] = dict(_SWL, sandwich=_sw)
    SPECS[f'swl_{_tag}_4x'] = dict(SPECS[f'swl_{_tag}'], steps=49152)  # L142c (user, 5 Dec: "run it full on the B200")
SPECS['sw_prior_4x'] = dict(SPECS['sw_prior'], steps=49152)  # L142c depth-3 baselines at the same 4x budget
SPECS['sw_fixed_4x'] = dict(SPECS['sw_fixed'], steps=49152)
# L145 (user, 5 Dec, direction B, "few parameters, no slowdown"): our DOT + Muon 2e-3 (2, 4, 2) d768 4x with the core
# FFNs' weights changed per token and per loop (LoopModMLP, efficient_llm/warm_order/dot_recurrent.py). B2: a bank of
# 16 rank-4 adapters on the gate pre-activation, top-2 by a token + loop router (and the loop-only / token-only
# controls); B3: each token picks one of 4 sign reflections of the FFN neuron basis (identity prior +3)
_BM = _OD.replace('_lr14_4x', '_muon_lr2e3_4x')
for _tag, _lm in (('bmlora', dict(kind='lora', k=16, rank=4, top=2)),
                  ('bmlora_loop', dict(kind='lora', k=16, rank=4, top=2, use_state=False, balance=0.)),
                  ('bmlora_state', dict(kind='lora', k=16, rank=4, top=2, use_loop=False)),
                  ('bmsign', dict(kind='sign', k=4))):
    SPECS[_BM.replace('_4x', f'_{_tag}_4x')] = dict(SPECS[_BM], dotrec=dict(SPECS[_BM]['dotrec'], loop_mod=_lm))
# L145b (5 Dec, after L145: B3 +0.026 because the 0.01 load balancing drove the router to ~uniform use of the 4
# reflections, 73-78% of tokens off the identity; B2 neutral with balanced, loop-independent adapters): B3 without
# load balancing (hard choice), and the exact soft mixture over the reflections (signsoft: silu(g) - q g), prior +5
for _tag, _lm in (('bmsign_nobal', dict(kind='sign', k=4, balance=0.)),
                  ('bmsignsoft', dict(kind='signsoft', k=4, balance=0., prior=5.))):
    SPECS[_BM.replace('_4x', f'_{_tag}_4x')] = dict(SPECS[_BM], dotrec=dict(SPECS[_BM]['dotrec'], loop_mod=_lm))
# L147 (5 Dec, after L146: at exact equal training wall-clock our DOT + Muon ties GPT8 at r1 (8 passes) and is ~0.04
# better at r2 (12 passes)): the 12-layer dense GPT (Parcae code) at the same training wall-clock, i.e. dense at the
# same inference depth as DOT r2. Steps from the FLOP ratio GPT12 / GPT8 (layers + head): d768 1.31 -> 58,240; d1536
# 1.38 -> 56,064 (to be checked against the measured train seconds, GPT8 eqt 4828 s / 9346 s). LR: GPT8's tuned value
# and one lower value (not tuned for 12 layers).
for _lr, _lt in ((4e-3, '4e3'), (2e-3, '2e3')):
    SPECS[f'parcae_gpt12_lr{_lt}_eqt'] = dict(SPECS['parcae_gpt8_lr4e3_4x'], blocks=12, lr_scale=_lr / 6e-4, steps=58240,
                                             full=dict(SPECS['parcae_gpt8_lr4e3_4x']['full'], layers=12))
for _lr, _lt in ((8e-3, '8e3'), (4e-3, '4e3')):
    SPECS[f'parcae_gpt12_lr{_lt}_d1536_eqt'] = dict(SPECS['parcae_gpt8_lr8e3_d1536_4x'], blocks=12, lr_scale=_lr / 6e-4,
                                                   steps=56064, full=dict(SPECS['parcae_gpt8_lr8e3_d1536_4x']['full'], layers=12))
# L145c (5 Dec, after L145 / L145b: with an exact gradient the model keeps the core weights (soft B3 stays at the
# identity, B2 adapters are the same at every loop); our recipe trains only ~2 core passes (mean_recurrence 1 +
# backprop 1), so per-loop weights have little to tell apart): the same base and B arms at mean_recurrence 4
_BM4 = _BM.replace('_4x', '_mr4_4x')
SPECS[_BM4] = dict(SPECS[_BM], dotrec=dict(SPECS[_BM]['dotrec'], mean_recurrence=4))
for _tag in ('bmlora', 'bmlora_loop', 'bmsignsoft'):
    _src = SPECS[_BM.replace('_4x', f'_{_tag}_4x')]
    SPECS[_BM.replace('_4x', f'_{_tag}_mr4_4x')] = dict(_src, dotrec=dict(_src['dotrec'], mean_recurrence=4))
# L144 (4 Dec, after L143: our DOT + Muon at equal wall-clock beats DOT-in-Parcae at d768 (3 seeds) and d1536): the
# dense Transformer of the Parcae paper (GPT8, Muon, its LR 8e-3) at the SAME wall-clock as DOT-in-Parcae 4x on the B200
# (GPT8 260K vs 168K tokens/s at d768 -> 76,288 steps; 134.4K vs 85.2K at d1536 -> 77,312 steps)
SPECS['parcae_gpt8_lr8e3_eqt'] = dict(SPECS['parcae_gpt8_lr8e3_4x'], steps=76288)
SPECS['parcae_gpt8_lr8e3_d1536_eqt'] = dict(SPECS['parcae_gpt8_lr8e3_d1536_4x'], steps=77312)
# L144b (5 Dec): parcae_gpt8_lr8e3_eqt used LR 8e-3 at d768, but the tuned d768 GPT8 baseline is LR 4e-3 (4x: 3.6179 /
# 3.6175; at 8e-3 the equal-wall-clock run ended at 3.653 / 3.657, worse than 4x at 4e-3): rerun at 4e-3
SPECS['parcae_gpt8_lr4e3_eqt'] = dict(SPECS['parcae_gpt8_lr4e3_4x'], steps=76288)
# L146 (5 Dec): exact equal wall-clock. The _eqt steps of our DOT + Muon were set from the AdamW speed, so on the B200
# they trained longer than DOT-in-Parcae 4x (4807 s d768, 9455 s d1536) and than GPT8 eqt (4828 s / 9346 s): GQA + Muon
# 5084 s (+5.8%), MHA128 + Muon 5551 s (+15.5%), d1536 10351 s (+9.5%). Steps rescaled by the measured train seconds.
_O7 = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp'
SPECS[f'{_O7}_muon_lr2e3_eqw'] = dict(SPECS[f'{_O7}_muon_lr2e3_4x'], steps=77952)  # 82,432 x 4807 / 5084
SPECS[f'{_O7}_mha128_muon_lr2e3_eqw'] = dict(SPECS[f'{_O7}_mha128_muon_lr2e3_4x'], steps=71424)  # x 4807 / 5551
SPECS[f'{_O7}_muon_lr2e3_d1536_eqw'] = dict(SPECS[f'{_O7}_muon_lr2e3_d1536_4x'], steps=81408)  # 89,088 x 9455 / 10351
_PD6 = 'parcae_dot_p1c6c1_mu2_lr4e3_4x'  # a 6-block core: more orders to choose from
for _o in ('cyc', 'rand'):
    SPECS[f'parcae_dotord_{_o}_p1c6c1_mu2_lr4e3_4x'] = dict(SPECS[_PD6], full=dict(SPECS[_PD6]['full'], reorder=_o))
ALL_ARMS = tuple(SPECS)


# L148 (5 Dec, after L147: GPT12 d768 at LR 2e-3 (3.5346) beat LR 4e-3 (3.5677) by 0.033, so 4e-3, GPT8's d768 value,
# may be too high for GPT8 too (2e-3 was never run for GPT8 d768; our DOT was tuned on {1e-3, 2e-3, 4e-3})): the same
# LR grid (x2 steps) for every model at equal training wall-clock - GPT8 d768 2e-3, GPT12 d768 1e-3, d1536 GPT8 / GPT12
# at 4e-3 and 1.6e-2 around 8e-3, our DOT d1536 at 4e-3 (1e-3 < 2e-3 so far)
SPECS['parcae_gpt8_lr2e3_eqt'] = dict(SPECS['parcae_gpt8_lr4e3_eqt'], lr_scale=2e-3 / 6e-4)
SPECS['parcae_gpt12_lr1e3_eqt'] = dict(SPECS['parcae_gpt12_lr4e3_eqt'], lr_scale=1e-3 / 6e-4)
for _lr, _lt in ((4e-3, '4e3'), (1.6e-2, '16e3')):
    SPECS[f'parcae_gpt8_lr{_lt}_d1536_eqt'] = dict(SPECS['parcae_gpt8_lr8e3_d1536_eqt'], lr_scale=_lr / 6e-4)
SPECS['parcae_gpt12_lr16e3_d1536_eqt'] = dict(SPECS['parcae_gpt12_lr8e3_d1536_eqt'], lr_scale=1.6e-2 / 6e-4)
SPECS[f'{_O7}_muon_lr4e3_d1536_eqw'] = dict(SPECS[f'{_O7}_muon_lr2e3_d1536_eqw'], lr_scale=4e-3 / 6e-4)


# L149 (user, 5 Dec: does Parcae / DOT-in-Parcae lose quality with one depth per batch?): per-sequence depth makes the
# batch run to its deepest sequence (~5.4 loops) and costs ~37% of the step time (A100: 401.8 -> 253.3 ms). Parcae and
# DOT-in-Parcae with per-batch depth at 4x (quality at equal tokens; measures the B200 speed) and at the same training
# wall-clock as our DOT eqw (estimated 1.586 x 167.5K tokens/s -> 77,952 steps; to be checked against train seconds)
for _m in ('off', 'dot'):
    _src = SPECS[f'parcae_{_m}_p2c4c2_mu2_lr4e3_4x']
    SPECS[f'parcae_{_m}_p2c4c2_mu2_lr4e3_pbatch_4x'] = SPECS.get(f'parcae_{_m}_p2c4c2_mu2_lr4e3_pbatch_4x') or dict(
        _src, full=dict(_src['full'], depth='per-batch'))
    SPECS[f'parcae_{_m}_p2c4c2_mu2_lr4e3_pbatch_eqw'] = dict(SPECS[f'parcae_{_m}_p2c4c2_mu2_lr4e3_pbatch_4x'], steps=77952)
# L149b: on the B200 per-batch depth gives 219K (DOT-in-Parcae) / 215K (Parcae) tokens/s, not the estimated 266K, so the
# 77,952-step runs train ~21-23% longer than our DOT eqw (implied 5829 s / 5930 s vs 4807 s): exact-time steps
SPECS['parcae_dot_p2c4c2_mu2_lr4e3_pbatch_eqw2'] = dict(SPECS['parcae_dot_p2c4c2_mu2_lr4e3_pbatch_4x'], steps=64256)
SPECS['parcae_off_p2c4c2_mu2_lr4e3_pbatch_eqw2'] = dict(SPECS['parcae_off_p2c4c2_mu2_lr4e3_pbatch_4x'], steps=63232)
# L149c (6 Dec): Parcae's own LR 4e-3 was never re-tuned here, while GPT8 in the same code prefers 1.4e-3 (by ~0.02):
# the exact-time per-batch Parcae / DOT-in-Parcae at 2e-3 and 1.4e-3, so "ours vs Parcae" uses each side's best LR
for _m, _st in (('dot', 64256), ('off', 63232)):
    for _lr, _lt in ((2e-3, '2e3'), (1.4e-3, '14e4')):
        SPECS[f'parcae_{_m}_p2c4c2_mu2_lr{_lt}_pbatch_eqw2'] = dict(SPECS[f'parcae_{_m}_p2c4c2_mu2_lr4e3_pbatch_4x'],
                                                                   steps=_st, lr_scale=_lr / 6e-4)
SPECS['parcae_off_p2c4c2_mu2_lr1e3_pbatch_eqw2'] = dict(SPECS['parcae_off_p2c4c2_mu2_lr4e3_pbatch_4x'], steps=63232,
                                                        lr_scale=1e-3 / 6e-4)  # L157: Parcae best at 1.4e-3, bracket below

# L150 (user, 5 Dec: does Parcae's GPT8 need its value embeddings?): GPT8 d768 without value embeddings (tables and
# gates removed) at LR 4e-3, at 4x (equal tokens; measures the B200 speed) and at the same training wall-clock as GPT8 eqt
# (steps from the A100 speed ratio, to be checked against the train seconds)
SPECS['parcae_gpt8_nove_lr4e3_4x'] = dict(SPECS['parcae_gpt8_lr4e3_4x'], full=dict(SPECS['parcae_gpt8_lr4e3_4x']['full'], no_ve=True))
SPECS['parcae_gpt8_nove_lr4e3_eqt'] = dict(SPECS['parcae_gpt8_nove_lr4e3_4x'], steps=79104)  # 76,288 x 244.0 / 235.5 ms (A100)
# L150c (user, 6 Dec: "GPT8 or GPT12 without value embeddings?"): both dense baselines without value embeddings at their
# best LR (GPT8 1.4e-3; GPT12 2e-3), at equal wall-clock (no-VE steps from the measured speed: GPT8 275K vs 260K
# tokens/s -> 79,104 as before; GPT12 measured 322.1 vs 308.9 ms on the A100 -> 60,672) - our DOT has no value embeddings either
SPECS['parcae_gpt8_nove_lr14e4_eqt'] = dict(SPECS['parcae_gpt8_nove_lr4e3_eqt'], lr_scale=1.4e-3 / 6e-4)

# L151 (user, 5 Dec): (1) attention heads split into heads shared by all loops and heads owned by one loop (2 of the 6
# MHA heads per core block; 3 head sets: loops 1, 2, 3+ with 'clamp', or cycling), and 2 extra loop-owned heads ('add');
# (2) B2 on q / k / v. Base: our DOT + Muon 2e-3, MHA 6 x 128, d768, 4x.
_MH = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr2e3_4x'
for _tag, _key, _val in (('lhsplit_clamp', 'loop_heads', dict(mode='split', heads=2, sets=3, wrap='clamp')),
                         ('lhsplit_cycle', 'loop_heads', dict(mode='split', heads=2, sets=3, wrap='cycle')),
                         ('lhadd_clamp', 'loop_heads', dict(mode='add', heads=2, sets=3, wrap='clamp')),
                         ('bqkv', 'loop_mod_attn', dict(k=16, rank=4, top=2)),
                         # L151b (user, 5 Dec): partition the 6 heads, no new parameters - 3 shared + 1 per loop (4 heads
                         # per loop), and 2 / 2 / 2 (each loop its own 2 heads, none shared)
                         ('lhpart_3_111', 'loop_heads', dict(mode='partition', shared=3, heads=1, sets=3, wrap='clamp')),
                         ('lhpart_0_222', 'loop_heads', dict(mode='partition', shared=0, heads=2, sets=3, wrap='clamp'))):
    SPECS[_MH.replace('_4x', f'_{_tag}_4x')] = dict(SPECS[_MH], dotrec=dict(SPECS[_MH]['dotrec'], **{_key: _val}))

# L152 (user, 5 Dec: "run B1, it costs memory but may not be as slow as I thought"): one product-key bank of 65,536 rank-1
# experts (100.7M parameters, AdamW rows) shared by the 4 core blocks and every loop, read beside each core FFN with a
# block + loop query (4 heads x top 8); and the same bank without the loop term. Base: our DOT + Muon 2e-3, MHA 6 x 128.
for _tag, _bank in (('bank64k', dict(n_keys=256, heads=4, dq=128, top=8)),
                    ('bank64k_noloop', dict(n_keys=256, heads=4, dq=128, top=8, use_loop=False)),
                    ('bank64k_last', dict(n_keys=256, heads=4, dq=128, top=8, positions=(3,))),
                    ('bank64k_h2k4', dict(n_keys=256, heads=2, dq=128, top=4)),
                    ('bank64k_last_noloop', dict(n_keys=256, heads=4, dq=128, top=8, positions=(3,), use_loop=False))):
    SPECS[_MH.replace('_4x', f'_{_tag}_4x')] = dict(SPECS[_MH], dotrec=dict(SPECS[_MH]['dotrec'], loop_bank=_bank))

# L148c (5 Dec, after L148b: GPT8 d768 at LR 2e-3 beats its LR 4e-3 by ~0.013, so 2e-3 must be bracketed below for GPT8,
# and our DOT MHA128 (only 2e-3 / 4e-3 run) must be bracketed below too): LR 1e-3 for both at equal wall-clock, and
# GPT8 without value embeddings at its better LR 2e-3
SPECS['parcae_gpt8_lr1e3_eqt'] = dict(SPECS['parcae_gpt8_lr4e3_eqt'], lr_scale=1e-3 / 6e-4)
SPECS['parcae_gpt8_nove_lr2e3_eqt'] = dict(SPECS['parcae_gpt8_nove_lr4e3_eqt'], lr_scale=2e-3 / 6e-4)
SPECS[f'{_O7}_mha128_muon_lr1e3_eqw'] = dict(SPECS[f'{_O7}_mha128_muon_lr2e3_eqw'], lr_scale=1e-3 / 6e-4)
# L148d (user, 5 Dec: "tune DOT more, it has been tuned less"): a sqrt(2) grid around 2e-3 for our DOT MHA eqw and, for
# the same tuning effort, for GPT8 eqt
for _lr, _lt in ((1.4e-3, '14e4'), (2.8e-3, '28e4')):
    SPECS[f'{_O7}_mha128_muon_lr{_lt}_eqw'] = dict(SPECS[f'{_O7}_mha128_muon_lr2e3_eqw'], lr_scale=_lr / 6e-4)
    SPECS[f'parcae_gpt8_lr{_lt}_eqt'] = dict(SPECS['parcae_gpt8_lr4e3_eqt'], lr_scale=_lr / 6e-4)
# L148e (6 Dec, after L148d: both our DOT MHA (3.5860) and GPT8 (3.5696) are best at 1.4e-3 on seed 0): seeds at 1.4e-3,
# GPT12 at 1.4e-3, and the same sqrt(2) refinement at d1536 (our DOT 1.4e-3; GPT8 5.6e-3 / 1.13e-2 around 8e-3)
SPECS['parcae_gpt12_lr14e4_eqt'] = dict(SPECS['parcae_gpt12_lr4e3_eqt'], lr_scale=1.4e-3 / 6e-4)
SPECS['parcae_gpt12_lr28e4_eqt'] = dict(SPECS['parcae_gpt12_lr4e3_eqt'], lr_scale=2.8e-3 / 6e-4)  # L157: bracket 2e-3
SPECS['parcae_gpt12_nove_lr2e3_eqt'] = dict(SPECS['parcae_gpt12_lr2e3_eqt'], steps=60672,
                                            full=dict(SPECS['parcae_gpt12_lr2e3_eqt']['full'], no_ve=True))  # L150c
SPECS[f'{_O7}_muon_lr14e4_d1536_eqw'] = dict(SPECS[f'{_O7}_muon_lr2e3_d1536_eqw'], lr_scale=1.4e-3 / 6e-4)
for _lr, _lt in ((5.6e-3, '56e4'), (1.13e-2, '113e4')):
    SPECS[f'parcae_gpt8_lr{_lt}_d1536_eqt'] = dict(SPECS['parcae_gpt8_lr8e3_d1536_eqt'], lr_scale=_lr / 6e-4)

# L154 (user, 5 Dec): head-sharing variants, first in the LAST core block only (positions=(3,)), to pick the best before
# trying the first / middle / all core blocks: whole-head split / partition (L151), overlapping windows 1-4 / 2-5 / 3-6
# (clamp, cycle), windows + new heads shared by every loop (2, or 1 for an odd count), 3-head windows over 4 loop sets,
# new heads per loop (1 or 2 on top of the 6 shared), and loop-owned head DIMS (25% of every head's dims, rotary pairs)
_LAST = dict(positions=(3,))
for _tag, _key, _val in (
        ('last_split', 'loop_heads', dict(mode='split', heads=2, sets=3, wrap='clamp')),
        ('last_part3', 'loop_heads', dict(mode='partition', shared=3, heads=1, sets=3, wrap='clamp')),
        ('last_part0', 'loop_heads', dict(mode='partition', shared=0, heads=2, sets=3, wrap='clamp')),
        ('last_win4', 'loop_rows', dict(kind='window', w=4, sets=3, wrap='clamp')),
        ('last_win4c', 'loop_rows', dict(kind='window', w=4, sets=3, wrap='cycle')),
        ('last_win4sh2', 'loop_rows', dict(kind='window_new', w=4, new=2, sets=3, wrap='clamp')),
        ('last_win4sh1', 'loop_rows', dict(kind='window_new', w=4, new=1, sets=3, wrap='clamp')),
        ('last_win3x4', 'loop_rows', dict(kind='window', w=3, sets=4, wrap='clamp')),
        ('last_add1', 'loop_rows', dict(kind='add', n=1, sets=3, wrap='clamp')),
        ('last_add2', 'loop_rows', dict(kind='add', n=2, sets=3, wrap='clamp')),
        ('last_dim25', 'loop_rows', dict(kind='dimsplit', m=16, sets=3, wrap='clamp'))):
    SPECS[_MH.replace('_4x', f'_{_tag}_4x')] = dict(SPECS[_MH], dotrec=dict(SPECS[_MH]['dotrec'], **{_key: dict(_val, **_LAST)}))

# L155 (user, 5 Dec: shared / loop-owned LAYERS, as for heads): the core's 4 blocks (MHA 6 x 128 base) as layer sets per
# loop - the last (or first) block owned by each loop (3 sets: copies), a new block per loop on top of the 4 shared,
# overlapping windows of 4 (or 3, over 4 sets) over a pool of 6 blocks, and no-new-block partitions (block 1 shared +
# blocks 2 / 3 / 4 one per loop; windows of 2 over the 4 blocks)
for _tag, _val in (('ll_split_last', dict(kind='split', own=(3,), sets=3)),
                   ('ll_split_first', dict(kind='split', own=(0,), sets=3)),
                   ('ll_add', dict(kind='add', sets=3)),
                   ('ll_win4', dict(kind='window', w=4, sets=3)),
                   ('ll_win3x4', dict(kind='window', w=3, sets=4)),
                   ('ll_part_111', dict(kind='partition', shared=(0,), own=(1, 2, 3), sets=3)),
                   ('ll_win2', dict(kind='window', w=2, sets=3))):
    SPECS[_MH.replace('_4x', f'_{_tag}_4x')] = dict(SPECS[_MH], dotrec=dict(SPECS[_MH]['dotrec'], loop_layers=_val))

# L156 (5 Dec, after the code check: with truncated backprop only the last loop gets gradients, so a loop-owned set is
# updated on 42% / 33% / 26% of the steps (loops 1 / 2 / 3+) while shared weights are updated on every step): full
# backprop through every loop (same depth sampler; activations kept, no recompute) for the MHA base and the loop-owned
# heads / layer / head-dim variants, to test whether their deficit is this under-training
for _tag, _extra in (('', {}), ('_lhsplit_clamp', dict(loop_heads=dict(mode='split', heads=2, sets=3, wrap='clamp'))),
                     ('_ll_split_last', dict(loop_layers=dict(kind='split', own=(3,), sets=3))),
                     ('_last_dim25', dict(loop_rows=dict(kind='dimsplit', m=16, sets=3, wrap='clamp', positions=(3,))))):
    SPECS[_MH.replace('_4x', f'{_tag}_fbp_4x')] = dict(SPECS[_MH], dotrec=dict(SPECS[_MH]['dotrec'], full_backprop=True,
                                                                             no_ckpt=True, **_extra))

# L157 (6 Dec, after L156: full backprop improves the MHA base at equal tokens by -0.003 / -0.009 (r1 / r2) but runs ~15%
# slower on the B200 (207K vs 243K tokens/s)): full backprop at the same training wall-clock as our DOT eqw (71,424 x
# 207 / 243 -> 60,800 steps) at the best LR 1.4e-3, seeds 0-1
SPECS[f'{_O7}_mha128_muon_lr14e4_fbp_eqw'] = dict(SPECS[f'{_O7}_mha128_muon_lr14e4_eqw'], steps=60800,
                                                  dotrec=dict(SPECS[f'{_O7}_mha128_muon_lr14e4_eqw']['dotrec'], full_backprop=True, no_ckpt=True))

# L158 (user, 6 Dec: "try directions 1, 2a, 2b, 4"):
# (1) scale: d2048 (16 x 128 MHA heads) for GPT8, the best looped model (DOT-in-Parcae, per-batch depth) and our DOT MHA,
#     two LRs each; equal wall-clock estimated from the d1536 B200 speeds relative to GPT8 (GPT8 134K, our DOT 141K,
#     DOT-in-Parcae per-batch ~111K tokens/s; GPT8 at 49,152 steps) - to be checked against the measured train seconds
_C2048 = {'d': 2048, 'heads': 16, 'kv_heads': 16, 'head_dim': 128}
for _lr, _lt in ((4e-3, '4e3'), (8e-3, '8e3')):
    SPECS[f'parcae_gpt8_lr{_lt}_d2048_eqt'] = dict(SPECS['parcae_gpt8_lr8e3_d1536_4x'], config=dict(_C2048, ff=8192),
                                                  steps=49152, lr_scale=_lr / 6e-4)
for _lr, _lt in ((2e-3, '2e3'), (4e-3, '4e3')):
    _src = SPECS['parcae_dot_p2c4c2_mu2_lr8e3_d1536_4x']
    SPECS[f'parcae_dot_p2c4c2_mu2_lr{_lt}_pbatch_d2048_eqt'] = dict(_src, config=dict(_C2048, ff=8192), steps=40704,
                                                                   lr_scale=_lr / 6e-4, full=dict(_src['full'], depth='per-batch'))
for _lr, _lt in ((1.4e-3, '14e4'), (2e-3, '2e3')):
    SPECS[f'{_O7}_mha128_muon_lr{_lt}_d2048_eqt'] = dict(SPECS[f'{_O7}_mha128_muon_lr14e4_eqw'], config=dict(_C2048, ff=5440),
                                                        steps=51712, lr_scale=_lr / 6e-4)
# L158b (6 Dec, measured on the B200: GPT8 d2048 ~94K tokens/s (implied 8433-8606 s), per-batch DOT-in-Parcae ~80K
# (8228-8362 s, -2.6%, fine), our DOT MHA d2048 only ~88K (9602-9681 s, +13% longer than GPT8)): our DOT d2048 at the
# corrected equal-time step count 51,712 x 8520 / 9640 -> 45,696
for _lr, _lt in ((1.4e-3, '14e4'), (2e-3, '2e3')):
    SPECS[f'{_O7}_mha128_muon_lr{_lt}_d2048_eqw2'] = dict(SPECS[f'{_O7}_mha128_muon_lr{_lt}_d2048_eqt'], steps=45696)
# L162 (6 Dec, d2048 seed 0: GPT8 4e-3 3.3657 = 8e-3 3.3673, per-batch DOT-in-Parcae 2e-3 r1 3.4145 / r2 3.3806 and 4e-3
# 3.4643 / 3.4308 - the lower LR is better and neither grid is bracketed below): LR brackets at d2048 - GPT8 2e-3,
# DOT-in-Parcae 1.4e-3 / 1e-3, our DOT 1e-3 (equal-time eqw2 steps)
SPECS['parcae_gpt8_lr2e3_d2048_eqt'] = dict(SPECS['parcae_gpt8_lr4e3_d2048_eqt'], lr_scale=2e-3 / 6e-4)
for _lr, _lt in ((1.4e-3, '14e4'), (1e-3, '1e3')):
    SPECS[f'parcae_dot_p2c4c2_mu2_lr{_lt}_pbatch_d2048_eqt'] = dict(SPECS['parcae_dot_p2c4c2_mu2_lr2e3_pbatch_d2048_eqt'],
                                                                   lr_scale=_lr / 6e-4)
SPECS[f'{_O7}_mha128_muon_lr1e3_d2048_eqw2'] = dict(SPECS[f'{_O7}_mha128_muon_lr14e4_d2048_eqw2'], lr_scale=1e-3 / 6e-4)
# our DOT d2048 (+13% time) was better at 2e-3 (3.4069 / 3.3668) than 1.4e-3 (3.4211 / 3.3796): bracket above at 2.8e-3,
# and the r = 1-tilted sampler (L158 2a: -0.016 at r1 at d768) at d2048, 2e-3 (equal time: 45,696 x 1.047 -> 47,872)
SPECS[f'{_O7}_mha128_muon_lr28e4_d2048_eqw2'] = dict(SPECS[f'{_O7}_mha128_muon_lr14e4_d2048_eqw2'], lr_scale=2.8e-3 / 6e-4)
SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_d2048_eqw2'] = dict(SPECS[f'{_O7}_mha128_muon_lr2e3_d2048_eqw2'], steps=47872,
                                                          dotrec=dict(SPECS[f'{_O7}_mha128_muon_lr2e3_d2048_eqw2']['dotrec'], depth_p1=.5))
# (2a) the depth sampler tilted toward r = 1 (P(r = 1) 0.42 -> 0.71), our DOT MHA at 1.4e-3, equal wall-clock (~7% cheaper
#      steps: 71,424 x 1.077 -> 76,928)
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_eqw'] = dict(SPECS[f'{_O7}_mha128_muon_lr14e4_eqw'], steps=76928,
                                                    dotrec=dict(SPECS[f'{_O7}_mha128_muon_lr14e4_eqw']['dotrec'], depth_p1=.5))
# L161 (6 Dec, after L158 2a passed on 2 seeds: r1 3.5701 (-0.016 vs the plain sampler, = GPT8 3.5732), r2 3.5499
# (+0.0035)): firm up and tune - exact equal time (the tilted sampler ran 254.5K vs 243K tokens/s: 71,424 x 1.047 ->
# 74,752 steps) seeds 0-4, the tilt strength p1 = 0.3 / 0.7 (73,472 / 76,160 steps), and LR 1e-3 / 2e-3 at p1 = 0.5
for _q, _qt, _st in ((.5, '50', 74752), (.3, '30', 73472), (.7, '70', 76160)):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q{_qt}_eqw2'] = dict(SPECS[f'{_O7}_mha128_muon_lr14e4_eqw'], steps=_st,
                                                            dotrec=dict(SPECS[f'{_O7}_mha128_muon_lr14e4_eqw']['dotrec'], depth_p1=_q))
for _lr, _lt in ((1e-3, '1e3'), (2e-3, '2e3')):
    SPECS[f'{_O7}_mha128_muon_lr{_lt}_p1q50_eqw2'] = dict(SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_eqw2'], lr_scale=_lr / 6e-4)
# (2b) deep supervision at r = 1 (weight 0.5; a second forward through one loop + coda when the sampled depth is > 1),
#      our DOT MHA at 1.4e-3 and the eqw step count (equal tokens to the eqw base 3.5863; costs more compute per step)
SPECS[f'{_O7}_mha128_muon_lr14e4_r1aux_eqw'] = dict(SPECS[f'{_O7}_mha128_muon_lr14e4_eqw'],
                                                    dotrec=dict(SPECS[f'{_O7}_mha128_muon_lr14e4_eqw']['dotrec'], depth_aux_r1=.5))
# (4) the translator as the contribution: DOT-in-Parcae's three parts (combine = norm_out(h + W n(e)) in the loop, T_out
#     before the coda, h0 = e) one at a time and combine + T_out, at the best looped setting (per-batch depth, LR 2e-3,
#     exact equal time 64,256 steps) - vs the full DOT-in-Parcae (3 seeds 3.5779 / 3.5441) and Parcae (3.5912 / 3.5639)
for _parts, _tag in ((('combine',), 'dotcomb'), (('tout',), 'dottout'), (('s0',), 'dots0'), (('combine', 'tout'), 'dotct')):
    _src = SPECS['parcae_dot_p2c4c2_mu2_lr2e3_pbatch_eqw2']
    SPECS[f'parcae_{_tag}_p2c4c2_mu2_lr2e3_pbatch_eqw2'] = dict(_src, full=dict(_src['full'], dot_parts=_parts))
# control for L155 ll_add (4 shared + 1 loop-owned block per loop, -0.005): 5 shared core blocks (same compute per loop)
SPECS[_MH.replace('_4x', '_c5_4x')] = dict(SPECS[_MH], dotrec=dict(SPECS[_MH]['dotrec'], core_layers=5))

# L159 (user, 6 Dec: improve the width-wise loop split, all five directions; MHA128 base, 4x, seed 0):
#   (1) residual: loop rows = shared + zero-init delta; (2) continuous: shared + phi(r) B; (3) coverage: head dims on all
#   four core blocks, and a loop-owned FFN-width slice (25% of the SwiGLU neurons); (4) which channels: high-frequency
#   rotary dims, q/k only, v/o only; (5) fraction 12.5% / 50% of the head dims (25% = L154 last_dim25)
_LS = dict(m=16, sets=3, wrap='clamp')
for _tag, _key, _val in (
        ('sl_res_last', 'loop_slice_attn', dict(_LS, mode='res', positions=(3,))),
        ('sl_cont_last', 'loop_slice_attn', dict(_LS, mode='cont', positions=(3,))),
        ('sl_copy_all', 'loop_slice_attn', dict(_LS, mode='copy')),
        ('sl_res_all', 'loop_slice_attn', dict(_LS, mode='res')),
        ('sl_ffn25_last', 'loop_slice_mlp', dict(frac=.25, sets=3, mode='copy', positions=(3,))),
        ('sl_ffn25res_last', 'loop_slice_mlp', dict(frac=.25, sets=3, mode='res', positions=(3,))),
        ('sl_high_last', 'loop_slice_attn', dict(_LS, mode='copy', freq='high', positions=(3,))),
        ('sl_qk_last', 'loop_slice_attn', dict(_LS, mode='copy', targets='qk', positions=(3,))),
        ('sl_vo_last', 'loop_slice_attn', dict(_LS, mode='copy', targets='vo', positions=(3,))),
        ('sl_m8_last', 'loop_slice_attn', dict(_LS, m=8, mode='copy', positions=(3,))),
        ('sl_m32_last', 'loop_slice_attn', dict(_LS, m=32, mode='copy', positions=(3,)))):
    SPECS[_MH.replace('_4x', f'_{_tag}_4x')] = dict(SPECS[_MH], dotrec=dict(SPECS[_MH]['dotrec'], **{_key: _val}))

# L160b (6 Dec, re-evaluation of the width-split plan): the gaps - continuous mode on all four core blocks; residual mode
# on head dims AND the FFN-width slice together (all blocks); loop-owned residual-stream WRITE channels (12.5% of d: rows
# of o_proj and down_proj, residual mode, all blocks; the read side is a translator's job); and the continuous slice
# under a deeper training depth (mean_recurrence 4, where loop-specific capacity has more loops to serve)
for _tag, _extra in (('sl_cont_all', dict(loop_slice_attn=dict(_LS, mode='cont'))),
                     ('sl_res_af_all', dict(loop_slice_attn=dict(_LS, mode='res'),
                                            loop_slice_mlp=dict(frac=.25, sets=3, mode='res'))),
                     ('sl_resid_res_all', dict(loop_slice_attn=dict(sets=3, mode='res', space='resid', frac=.125),
                                               loop_slice_mlp=dict(sets=3, mode='res', space='resid', frac=.125))),
                     ('sl_cont_last_mr4', dict(loop_slice_attn=dict(_LS, mode='cont', positions=(3,)), mean_recurrence=4))):
    SPECS[_MH.replace('_4x', f'_{_tag}_4x')] = dict(SPECS[_MH], dotrec=dict(SPECS[_MH]['dotrec'], **_extra))
SPECS[_MH.replace('_4x', '_mr4_4x')] = dict(SPECS[_MH], dotrec=dict(SPECS[_MH]['dotrec'], mean_recurrence=4))  # its base

# L163 (6 Dec, pre-registered): (a) L158 (4) seeds - T_out carries the translator gain (seed 0: T_out alone -0.011 / -0.017
# vs Parcae, combine + T_out -0.016 / -0.023 = the full DOT-in-Parcae); (b) the r = 1-tilted depth sampler (L158 2a, p1 =
# 0.5: -0.016 at r1 on our DOT) ported to DOT-in-Parcae and to Parcae (per-batch; P(r = 1) 0.41 -> 0.70, mean loops 2.14
# -> 1.57). Equal time: the tilt saves ~5-9% per step (cost model incl. lm_head); steps x 1.05 (conservative, the tilted
# arm gets at most the base's time) - checked against measured tokens/s on the B200 and corrected if off by > 2%
SPECS['parcae_dot_p2c4c2_mu2_lr2e3_pbatch_p1q50_eqw2'] = dict(
    SPECS['parcae_dot_p2c4c2_mu2_lr2e3_pbatch_eqw2'], steps=67456,
    full=dict(SPECS['parcae_dot_p2c4c2_mu2_lr2e3_pbatch_eqw2']['full'], depth_p1=.5))
SPECS['parcae_dotct_p2c4c2_mu2_lr2e3_pbatch_p1q50_eqw2'] = dict(
    SPECS['parcae_dotct_p2c4c2_mu2_lr2e3_pbatch_eqw2'], steps=67456,
    full=dict(SPECS['parcae_dotct_p2c4c2_mu2_lr2e3_pbatch_eqw2']['full'], depth_p1=.5))
SPECS['parcae_off_p2c4c2_mu2_lr14e4_pbatch_p1q50_eqw2'] = dict(
    SPECS['parcae_off_p2c4c2_mu2_lr14e4_pbatch_eqw2'], steps=66432,
    full=dict(SPECS['parcae_off_p2c4c2_mu2_lr14e4_pbatch_eqw2']['full'], depth_p1=.5))

# L163b (6 Dec, d2048 equal-time seed 0: GPT8 2e-3 / 4e-3 / 8e-3 = 3.3830 / 3.3657 / 3.3673 (bracketed); DOT-in-Parcae 1e-3 /
# 1.4e-3 / 2e-3 / 4e-3 r1 3.4545 / 3.4312 / 3.4145 / 3.4643 (bracketed); our DOT eqw2 1.4e-3 / 2e-3 / 2.8e-3 r1 3.4406 /
# 3.4277 / 3.4188 - best at the upper edge; the tilt at 2e-3 3.4122 (-0.016 at r1)): bracket our DOT above (4e-3), the tilt
# at 2.8e-3, and seed 1 of each side's best LR
_D2 = f'{_O7}_mha128_muon_lr14e4_d2048_eqw2'
SPECS[f'{_O7}_mha128_muon_lr4e3_d2048_eqw2'] = dict(SPECS[_D2], lr_scale=4e-3 / 6e-4)
SPECS[f'{_O7}_mha128_muon_lr28e4_p1q50_d2048_eqw2'] = dict(SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_d2048_eqw2'], lr_scale=2.8e-3 / 6e-4)

# L164 (user, 7 Dec: "try removing the prelude"; and: drop the T before the first core layer too?): our DOT MHA with the
# r = 1-tilted sampler (p1 0.5, LR 1.4e-3: 7-seed line vs GPT8) without a prelude: (0, 6, 2) - the two prelude layers move
# into the shared core, 8 layers at r = 1 as GPT8, e = the scaled token embedding (T and T_out unchanged; s0 = e). Equal
# time from a cost model calibrated on the measured plain / tilted speeds (cost (0,6,2) / (2,4,2) = 1.024 -> 74,752 /
# 1.024 = 72,960 steps; checked against the B200 tokens/s and corrected if off by > 2%). Also LR 2e-3, and t_first =
# 'skip' (recurrence 1 feeds s0 = e to the core without the loop T; later recurrences use T as usual)
_T7 = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_eqw2']
for _lr, _lt in ((1.4e-3, '14e4'), (2e-3, '2e3')):
    SPECS[f'{_O7}_mha128_muon_lr{_lt}_p1q50_p0c6c2_eqw2'] = dict(_T7, steps=72960, lr_scale=_lr / 6e-4,
                                                                 dotrec=dict(_T7['dotrec'], prelude_layers=0, core_layers=6))
# and (1, 6, 1) in the same recipe (the prelude-size curve 2 / 1 / 0 layers; same cost model as (0, 6, 2): 72,960 steps)
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_eqw2'] = dict(_T7, steps=72960, dotrec=dict(_T7['dotrec'], prelude_layers=1,
                                                                                        core_layers=6, coda_layers=1))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p0c6c2_t1skip_eqw2'] = dict(
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p0c6c2_eqw2'],
    dotrec=dict(SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p0c6c2_eqw2']['dotrec'], t_first='skip'))

# L166 (7 Dec, pre-registered after L164: the tilted (1, 6, 1) beat the tilted (2, 4, 2) on both seeds at r1 (3.5627 /
# 3.5656 vs 3.5701 / 3.5722: -0.007 / -0.007; GPT8 3.5696 / 3.5700) while (0, 6, 2) was 3.5681 at s0): firm up the
# (1, 6, 1) line - seeds 2-6 (vs GPT8's 7 seeds), its LR bracket (1e-3, 2e-3), and d2048 (LR 2e-3, the tilted (2, 4, 2)
# best there; steps 47,872 / 1.024 -> 46,720 by the same cost model)
_P161 = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_eqw2']
for _lr, _lt in ((1e-3, '1e3'), (2e-3, '2e3')):
    SPECS[f'{_O7}_mha128_muon_lr{_lt}_p1q50_p1c6c1_eqw2'] = dict(_P161, lr_scale=_lr / 6e-4)
_D2T = SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_d2048_eqw2']
SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_d2048_eqw2'] = dict(_D2T, steps=46720, dotrec=dict(
    _D2T['dotrec'], prelude_layers=1, core_layers=6, coda_layers=1))
# and the tilt on DOT-in-Parcae at d2048 (its best LR 2e-3; steps 40,704 x 1.05 -> 42,752, as at d768)
_D2P = SPECS['parcae_dot_p2c4c2_mu2_lr2e3_pbatch_d2048_eqt']
SPECS['parcae_dot_p2c4c2_mu2_lr2e3_pbatch_p1q50_d2048_eqt'] = dict(_D2P, steps=42752, full=dict(_D2P['full'], depth_p1=.5))

# L167 (user, 7 Dec): a smaller prelude in the best layout, the tilted (1, 6, 1) at 1.4e-3 (2 seeds 3.5627 / 3.5656) -
# half the heads (3 x 128), half-width heads (6 x 64), both (3 x 64), half the FFN (1024), and all (3 x 64 + FFN 1024).
# Same step count as the (1, 6, 1) base (72,960): a thinner prelude is slightly faster, so it trains a little less than
# equal time (conservative for the thin arms). And (0, 7, 1) vs (0, 6, 2) (no prelude; one coda layer moves into the
# core; cost model 1.036 x the tilted (2, 4, 2) -> 72,192 steps)
for _tag, _pc in (('h3', dict(heads=3)), ('hd64', dict(head_dim=64)), ('h3hd64', dict(heads=3, head_dim=64)),
                  ('ff1024', dict(ff=1024)), ('all', dict(heads=3, head_dim=64, ff=1024))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_pre{_tag}_eqw2'] = dict(_P161, dotrec=dict(_P161['dotrec'], prelude_cfg=_pc))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p0c7c1_eqw2'] = dict(_T7, steps=72192, dotrec=dict(
    _T7['dotrec'], prelude_layers=0, core_layers=7, coda_layers=1))
# L168 (7 Dec, own initiative under the standing rules): the best layout and the best looped model together - the tilted
# DOT-in-Parcae (per-batch, 2e-3) in (1, 6, 1); cost model with Parcae's sampler under the tilt (E[n] 0.57): 1.027 x the
# tilted (2, 4, 2) -> 67,456 / 1.027 = 65,664 steps
_PT = SPECS['parcae_dot_p2c4c2_mu2_lr2e3_pbatch_p1q50_eqw2']
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_eqw2'] = dict(_PT, steps=65664, full=dict(_PT['full'], prelude=1, core=6, coda=1))

# L170 (7 Dec, pre-registered; the open problem is the d2048 gap: tilted DOT-in-Parcae +0.029, tilted (1, 6, 1) +0.040 vs
# GPT8 at r1): (a) is the gap a data-budget effect? GPT8 and the tilted DOT-in-Parcae at d2048 trained 2x longer (equal
# time, 2x steps); (b) the tilted DOT-in-Parcae at d2048: LR 1.4e-3, seeds 1 / 2, combine + T_out (no h0 = e; better
# on 4 seeds at d768), and (1, 6, 1) (41,600 steps by the cost model); GPT8 seed 2; (c) does h0 = e also hurt our DOT?
# the tilted (1, 6, 1) with s0 = zero (Huginn-like initial state; T injects e from the first recurrence)
SPECS['parcae_gpt8_lr4e3_d2048_eqt2x'] = dict(SPECS['parcae_gpt8_lr4e3_d2048_eqt'], steps=98304)
_DT2 = SPECS['parcae_dot_p2c4c2_mu2_lr2e3_pbatch_p1q50_d2048_eqt']
SPECS['parcae_dot_p2c4c2_mu2_lr2e3_pbatch_p1q50_d2048_eqt2x'] = dict(_DT2, steps=85504)
SPECS['parcae_dot_p2c4c2_mu2_lr14e4_pbatch_p1q50_d2048_eqt'] = dict(_DT2, lr_scale=1.4e-3 / 6e-4)
SPECS['parcae_dotct_p2c4c2_mu2_lr2e3_pbatch_p1q50_d2048_eqt'] = dict(_DT2, full=dict(_DT2['full'], dot_parts=('combine', 'tout')))
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt'] = dict(_DT2, steps=41600, full=dict(_DT2['full'], prelude=1, core=6,
                                                                                               coda=1))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_s0zero_eqw2'] = dict(_P161, dotrec=dict(_P161['dotrec'], s0='zero'))
# L170b (after L168: the tilted DOT-in-Parcae in (1, 6, 1) gave r1 3.5591 / 3.5570 (-0.006 / -0.004 vs (2, 4, 2), -0.0105 /
# -0.0130 vs GPT8) and r2 3.5388 / 3.5376): its seeds 2-4 at d768, and the better translator variant (combine + T_out, no
# h0 = e) in the same layout, seeds 0 / 1
_P1T = SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_eqw2']
SPECS['parcae_dotct_p1c6c1_mu2_lr2e3_pbatch_p1q50_eqw2'] = dict(_P1T, full=dict(_P1T['full'], dot_parts=('combine', 'tout')))

# L172 (7 Dec, pre-registered after L170 d2048: GPT8 4e-3 seed 2 = 3.4339 (seeds 0 / 1 = 3.3657 / 3.3770; its calibration
# NLL fell behind from step ~10K on - a training instability at the edge LR), the tilted DOT-in-Parcae 3.3948 / 3.3898 /
# 3.3906, combine + T_out 3.3865, (1, 6, 1) 3.3898): a fair d2048 table - GPT8 at 2.8e-3 (between its 2e-3 and 4e-3)
# seeds 0-2 and at 4e-3 seeds 3 / 4; the tilted looped arms (DOT-in-Parcae, combine + T_out, (1, 6, 1)) to 3+ seeds
SPECS['parcae_gpt8_lr28e4_d2048_eqt'] = dict(SPECS['parcae_gpt8_lr4e3_d2048_eqt'], lr_scale=2.8e-3 / 6e-4)
# L172b (after L170 2x: GPT8 4e-3 2x 3.3523 (only -0.013 vs its 1x s0) vs the tilted DOT-in-Parcae 2x r1 3.3024 (-0.092 vs
# its 1x): the gap flips from +0.029 to -0.050 - check GPT8 2x at the lower LR 2.8e-3 (stability) and a second seed of
# both 2x arms
SPECS['parcae_gpt8_lr28e4_d2048_eqt2x'] = dict(SPECS['parcae_gpt8_lr4e3_d2048_eqt2x'], lr_scale=2.8e-3 / 6e-4)

# L173 (7 Dec, own initiative under the standing rules; user: "keep looking for ways"): on the best looped model (tilted
# DOT-in-Parcae (1, 6, 1), 7 seeds r1 3.5590 / r2 3.5392) - (a) loop warm-up: p1 falls linearly from 1 (all steps at r = 1,
# i.e. dense-like training) to 0.5 over the first half of training (the 2x d2048 run suggested looped models learn slower
# early); mean p1 0.625 -> cost model (Parcae sampler, E[n] 1.135 x (1 - p1)) 1.020 x cheaper per step -> 65,664 x 1.02 =
# 66,944 steps; (b) a stronger constant tilt p1 = 0.7 (1.033 -> 67,840 steps). Both 2 seeds; rule: vs the tilted (1, 6, 1)
# same seed (3.5591 / 3.5570), better if r1 <= -0.003 on both seeds with r2 <= +0.003
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50w50_eqw2'] = dict(_P1T, steps=66944, full=dict(_P1T['full'], depth_p1_warm=.5))
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q70_eqw2'] = dict(_P1T, steps=67840, full=dict(_P1T['full'], depth_p1=.7))
# L174 (pre-registered for the batch after L172): looping vs dense at EQUAL inference compute with fewer parameters - the
# tilted DOT-in-Parcae (1, 5, 1): r = 1 is 7 layer passes (vs GPT8's 8), r = 2 is 12 passes = GPT12's 12, with 7 unique
# layers (vs GPT12's 12). Cost model 1.09 x cheaper per step than the (1, 6, 1) -> 65,664 x 1.09 = 71,552 steps (checked
# against the B200 tokens/s). Rule: r2 vs GPT12 same seed (tie <= +0.005, win <= -0.005 on both seeds); r1 vs GPT8 reported
SPECS['parcae_dot_p1c5c1_mu2_lr2e3_pbatch_p1q50_eqw2'] = dict(_P1T, steps=71552, full=dict(_P1T['full'], core=5))
# and the best layout at d2048 with 2x data (the tilted (1, 6, 1) DOT-in-Parcae; 41,600 x 2 = 83,200 steps)
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt2x'] = dict(SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt'],
                                                                   steps=83200)
# and the data-budget effect at d768: GPT8 (1.4e-3, its bracketed best) vs the tilted DOT-in-Parcae (1, 6, 1), both 2x
SPECS['parcae_gpt8_lr14e4_eqt2x'] = dict(SPECS['parcae_gpt8_lr14e4_eqt'], steps=2 * SPECS['parcae_gpt8_lr14e4_eqt']['steps'])
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_eqw2x'] = dict(_P1T, steps=2 * _P1T['steps'])

# L176 (8 Dec, pre-registered): (a) a middle scale for the main comparison - the tilted DOT-in-Parcae (1, 6, 1) at d1536,
# LR 2e-3 / 2.8e-3, equal time with GPT8 d1536 eqt (77,312 steps) by the step ratio measured at d768 / d2048 (0.861 /
# 0.846 -> 0.853 x 77,312 = 65,920; checked against the B200 tokens/s), vs GPT8 d1536 8e-3 (3 seeds 3.4190, noisy) and
# 5.6e-3 (stability); (b) d2048 (1, 6, 1) with downstream at r = 1 (node_dot_queue --downstream-r1); (c) more d2048 2x seeds
_D15 = SPECS['parcae_dot_p1c6c1_mu2_lr8e3_d1536_4x']
for _lr, _lt in ((2e-3, '2e3'), (2.8e-3, '28e4')):
    SPECS[f'parcae_dot_p1c6c1_mu2_lr{_lt}_pbatch_p1q50_d1536_eqt'] = dict(_D15, steps=65920, lr_scale=_lr / 6e-4, full=dict(
        _D15['full'], depth='per-batch', depth_p1=.5))

# L177 (8 Dec, local; ablations on the final recipe for the paper): the tilted (1, 6, 1) per-batch setting with (a) plain
# Parcae (no DOT parts; its bracketed LR 1.4e-3; steps 66,432 / 1.027 = 64,640 by the same cost model) and (b) DOT-in-Parcae
# without T_out (combine + h0 = e only) - how much of the final model's gain is the translator, and T_out in particular
_POT = SPECS['parcae_off_p2c4c2_mu2_lr14e4_pbatch_p1q50_eqw2']
SPECS['parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2'] = dict(_POT, steps=64640, full=dict(_POT['full'], prelude=1, core=6, coda=1))
SPECS['parcae_dotnotout_p1c6c1_mu2_lr2e3_pbatch_p1q50_eqw2'] = dict(_P1T, full=dict(_P1T['full'], dot_parts=('combine', 's0')))

# L178 (user, 8 Dec: "try a breakthrough / something different"): attention T_out on the best model (tilted DOT-in-Parcae
# (1, 6, 1)) - the coda input reads the prelude output e through a causal cross-attention after the linear T_out (+4 d^2
# = 2.36M parameters, ~+3% compute: 65,664 / 1.03 = 63,744 steps, checked against measured tokens/s)
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_txattn_eqw2'] = dict(_P1T, steps=63744, full=dict(_P1T['full'], tout_xattn=True))
# L178b (after L176 d1536: the tilted (1, 6, 1) at 2.8e-3 3.3768 / 3.3786 beat 2e-3 (3.3838 / 3.3809), best at the upper
# edge; GPT8 d1536 5.6e-3 3.4452 / 3.4341 / 3.4313, 8e-3 (5 Dec) 3.4084 / 3.4330 / 3.4156, traces clean): bracket the
# looped LR above (4e-3), more seeds at 2.8e-3, and fresh GPT8 8e-3 seeds 0 / 3 / 4 in the current code
SPECS['parcae_dot_p1c6c1_mu2_lr4e3_pbatch_p1q50_d1536_eqt'] = dict(SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_d1536_eqt'],
                                                                 lr_scale=4e-3 / 6e-4)

# L179 (user, 8 Dec: "we took Muon etc. from Parcae into our DOT - why is DOT-in-Parcae still better?" (tilted (1, 6, 1):
# 3.5651 vs 3.5590)): attribute the gap by single swaps on our DOT - (a) Parcae's LR schedule (no warm-up, 50% linear
# cool-down; peak as ours), (b) Parcae's FFN (BaseMLP, ReLU^2, width 4d = 3072, same parameter count as our SwiGLU 2048).
# (The depth law is not a difference: our sampler at mean 1 + backprop 1 already averages ~2 loops with P(r = 1) 0.42,
# Parcae's Poisson(2) gives 2.13 / 0.41.) Remaining unported: Parcae's scaled-zero + orthogonal init and value embeddings
# (the latter shown unnecessary for DOT-in-Parcae in L138: +0.002)
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2'] = dict(_P161, dotrec=dict(_P161['dotrec'], sched='parcae'))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_relu2_eqw2'] = dict(_P161, dotrec=dict(_P161['dotrec'], mlp='relu2', mlp_ff=3072))

# L180 (user, 8 Dec: "find bolder directions and try them"): the mechanism behind the r = 1 win - is it the looping during
# training, or only DOT's translators / the Parcae recipe? The tilt curve on the best model (DOT-in-Parcae (1, 6, 1)):
# p1 = 1.0 never loops (a dense 8-layer net with T at the entry and T_out; = "GPT8 + DOT translators"), p1 = 0.9 loops on
# 10% of steps; existing p1 = 0.5 / 0.7. Equal time by the cost model (Parcae sampler E[n] = 1.135 (1 - p1)): p1 1.0 ->
# 65,664 x 1.086 = 71,296 steps; 0.9 -> x 1.068 = 70,016. If p1 = 1.0 already beats GPT8, the gain is architectural; if
# the curve has its minimum below 1 the extra loops during training make the dense forward better ("loop to train,
# deploy dense")
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q100_eqw2'] = dict(_P1T, steps=71296, full=dict(_P1T['full'], depth_p1=1.0))
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q90_eqw2'] = dict(_P1T, steps=70016, full=dict(_P1T['full'], depth_p1=.9))
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q80_eqw2'] = dict(_P1T, steps=68864, full=dict(_P1T['full'], depth_p1=.8))  # x1.050
# and the same control on our DOT (1, 6, 1): never loop (p1 = 1) - cost 1.075 x cheaper than p1 = 0.5 -> 78,336 steps
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q100_p1c6c1_eqw2'] = dict(_P161, steps=78336, dotrec=dict(_P161['dotrec'], depth_p1=1.0))

# L182 (L180: the never-looping DOT-in-Parcae (1, 6, 1), p1 = 1.0, beats GPT8 by 0.022 at r = 1 on 3 / 3 seeds and the
# tilted looped model by 0.010 - the r = 1 gain is the translators, not the looping): decisive dense tests -
# (a) DOT's T_out alone on the plain GPT8 (e = layer-1 output, re-injected before layer 8: ~+0.7% compute -> 75,776);
# (b) the closest dense prior, modded-nanogpt's residual mixing (x0 lambdas + U-Net skips; scalars only -> 76,160);
# (c) both; (d) the dense DOT LR bracket (2.8e-3 / 1.4e-3 around the looped-tuned 2e-3); (e) d1536 never-looping DOT at
# the d1536-tuned 2.8e-3 (steps: tilted 65,920 x 1.089 = 71,808, conservative vs the cost model's 1.107)
_G8 = SPECS['parcae_gpt8_lr4e3_eqt']
SPECS['parcae_gpt8_tout_lr4e3_eqt'] = dict(_G8, steps=75776, full=dict(_G8['full'], gpt_tout=True))
SPECS['parcae_gpt8_skips_lr4e3_eqt'] = dict(_G8, steps=76160, full=dict(_G8['full'], gpt_skips=True))
SPECS['parcae_gpt8_skips_tout_lr4e3_eqt'] = dict(_G8, steps=75648, full=dict(_G8['full'], gpt_skips=True, gpt_tout=True))
_P1D = SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q100_eqw2']
SPECS['parcae_dot_p1c6c1_mu2_lr28e4_pbatch_p1q100_eqw2'] = dict(_P1D, lr_scale=2.8e-3 / 6e-4)
SPECS['parcae_dot_p1c6c1_mu2_lr14e4_pbatch_p1q100_eqw2'] = dict(_P1D, lr_scale=1.4e-3 / 6e-4)
_P15 = SPECS['parcae_dot_p1c6c1_mu2_lr28e4_pbatch_p1q50_d1536_eqt']
SPECS['parcae_dot_p1c6c1_mu2_lr28e4_pbatch_p1q100_d1536_eqt'] = dict(_P15, steps=71808, full=dict(_P15['full'], depth_p1=1.0))
# L183 (L180: our DOT + Parcae's LR schedule beats DOT-in-Parcae at r = 1 and r = 2 without value embeddings): the never-
# looping our DOT (p1 = 1.0, 78,336 steps) with Parcae's schedule - the dense DOT without value embeddings
_O100 = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q100_p1c6c1_eqw2']
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q100_p1c6c1_parsched_eqw2'] = dict(_O100, dotrec=dict(_O100['dotrec'], sched='parcae'))
# L184 candidates (L180: our DOT + Parcae's schedule is the best looped model): the LR re-bracketed under the new schedule
# at d768 (1e-3 / 2e-3 around 1.4e-3), and d1536 (MHA 12 x 128, SwiGLU 4096 - parameter-equal to Parcae's ReLU^2 6144) at
# 1.4e-3 / 2e-3 / 2.8e-3. Equal time with GPT8 d1536 (9,452 s): our DOT d768 65.7 ms / step x 1.95 (the d1536 / d768 step
# ratio measured for GPT8 1.947 and DOT-in-Parcae 1.95) = 128 ms -> 73,380 steps; 72,960 (conservative)
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _lt, _lr in (('1e3', 1e-3), ('2e3', 2e-3)):
    SPECS[f'{_O7}_mha128_muon_lr{_lt}_p1q50_p1c6c1_parsched_eqw2'] = dict(_OPS, lr_scale=_lr / 6e-4)
for _lt, _lr in (('14e4', 1.4e-3), ('2e3', 2e-3), ('28e4', 2.8e-3)):
    SPECS[f'{_O7}_mha128_muon_lr{_lt}_p1q50_p1c6c1_parsched_d1536_eqt'] = dict(
        _OPS, steps=72960, lr_scale=_lr / 6e-4, config=dict(d=1536, heads=12, kv_heads=12, head_dim=128, ff=4096))

# L184 (L182: DOT's T_out on plain GPT8 hurts (+0.020 / +0.008) - the never-looping DOT-in-Parcae's -0.022 vs GPT8 is not a
# generic T_out effect): ablate the never-looping model itself - without T_out (combine + s0) and Parcae's own adapter / C
# (no DOT part); equal time (p1 = 1.0 costs 1.086 x less than p1 = 0.5: DOT-in-Parcae 71,296; Parcae 64,640 x 1.086 ->
# 70,144; without T_out keeps 71,296, slightly conservative)
_NT = SPECS['parcae_dotnotout_p1c6c1_mu2_lr2e3_pbatch_p1q50_eqw2']
SPECS['parcae_dotnotout_p1c6c1_mu2_lr2e3_pbatch_p1q100_eqw2'] = dict(_NT, steps=71296, full=dict(_NT['full'], depth_p1=1.0))
_PO = SPECS['parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2']
SPECS['parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q100_eqw2'] = dict(_PO, steps=70144, full=dict(_PO['full'], depth_p1=1.0))

# L185 (looped line only; L184: our DOT + Parcae's schedule, no value embeddings, beats GPT8 by 0.025 at d768 (5 seeds) and
# 0.041 at d1536 (2 seeds), ties DOT-in-Parcae at d1536; LR 2e-3 ~ 1.4e-3 at d768, 2e-3 ~ 2.8e-3 at d1536):
# (a) d2048 (MHA 16 x 128, SwiGLU 5440 ~ parameter-equal to Parcae's ReLU^2 8192) vs GPT8 2.8e-3 (stable) at 1x and 2x data -
# the open d2048 gap; equal time: DOT-in-Parcae d2048 201 ms / step x (our DOT / DOT-in-Parcae step-time ratio measured at
# d1536: 128 / 142.4 ms) = 181 ms -> 8,411 s / 0.181 = 46,470 steps; 46,336 (conservative), 2x 92,672;
# (b) d1536 2x data pair (ours 2e-3 145,920 steps, GPT8 8e-3 154,624) - the data-budget trend;
# (c) the schedule change split: our 128-step warm-up + Parcae's 50% cool-down (sched warm_cool50) on the d768 recipe
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
_C20 = dict(d=2048, heads=16, kv_heads=16, head_dim=128, ff=5440)
for _lt, _lr in (('2e3', 2e-3), ('28e4', 2.8e-3)):
    SPECS[f'{_O7}_mha128_muon_lr{_lt}_p1q50_p1c6c1_parsched_d2048_eqt'] = dict(_OPS, steps=46336, lr_scale=_lr / 6e-4, config=_C20)
SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d2048_eqt2x'] = dict(_OPS, steps=92672, lr_scale=2e-3 / 6e-4, config=_C20)
SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d1536_eqt2x'] = dict(
    SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d1536_eqt'], steps=145920)
SPECS['parcae_gpt8_lr8e3_d1536_eqt2x'] = dict(SPECS['parcae_gpt8_lr8e3_d1536_eqt'], steps=154624)
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_warmcool50_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], sched='warm_cool50'))

# L186 (docs/DOT_HIGHWAY_AND_EXIT_LENS_20261209.md; user, 9 Dec: "try these ideas - tight thresholds can lose promising
# directions"): on the 7-seed base (our DOT (1, 6, 1) tilted + Parcae schedule, LR 1.4e-3, 72,960 steps): the highway
# (scalar / token-gated step), the rank-64 exit lens on T_out, and both. Extra cost ~0 (checked against measured tok/s)
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _extra in (('hwscalar', dict(highway='scalar')), ('hwtok', dict(highway='tokgate')),
                     ('lens', dict(tout_lens=64)), ('hwlens', dict(highway='scalar', tout_lens=64))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))

# L187 (user, 9 Dec: "an idea strong enough for A* if it works"): prediction feedback - each recurrence reads the previous
# recurrence's draft readout (coda(T_out(s, e)), stop-gradient); target: extra recurrences keep paying (r = 4 < r = 2)
# without an r = 1 cost. Deeper recurrences must be trained to be usable, so also a deeper depth law (p1 = 0.5 kept, the
# other half from mean_recurrence 2: ~3 loops) - alone (control) and with feedback. Equal time by the cost model: the
# drafts add T_out + one coda block (no head) per non-final recurrence, forward only: x1.014 at mean 1 (72,960 ->
# 71,936), the deeper law x1.035 (70,528) and both (69,504); checked against measured tokens/s after the run
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_fb_eqw2'] = dict(_OPS, steps=71936, dotrec=dict(_OPS['dotrec'], feedback=True))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_mr2_eqw2'] = dict(_OPS, steps=70528, dotrec=dict(_OPS['dotrec'], mean_recurrence=2))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_fbmr2_eqw2'] = dict(
    _OPS, steps=69504, dotrec=dict(_OPS['dotrec'], mean_recurrence=2, feedback=True))

# L188 (L185: d2048 our DOT ties GPT8 at 1x, 2.8e-3 > 2e-3 (LR at the upper edge); 2x beats GPT8 but trails DOT-in-Parcae
# on s0): bracket the d2048 LR above (4e-3 at 1x) and rerun 2x at 2.8e-3
_C20 = dict(d=2048, heads=16, kv_heads=16, head_dim=128, ff=5440)
SPECS[f'{_O7}_mha128_muon_lr4e3_p1q50_p1c6c1_parsched_d2048_eqt'] = dict(
    SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d2048_eqt'], lr_scale=4e-3 / 6e-4)
SPECS[f'{_O7}_mha128_muon_lr28e4_p1q50_p1c6c1_parsched_d2048_eqt2x'] = dict(
    SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d2048_eqt2x'], lr_scale=2.8e-3 / 6e-4)
# fairness at 2x: GPT8 d1536 2x at a lower LR (8e-3 was tuned at 1x; 5.6e-3) and DOT-in-Parcae d2048 2x at 2.8e-3 (as ours)
SPECS['parcae_gpt8_lr56e4_d1536_eqt2x'] = dict(SPECS['parcae_gpt8_lr8e3_d1536_eqt2x'], lr_scale=5.6e-3 / 6e-4)
SPECS['parcae_dot_p1c6c1_mu2_lr28e4_pbatch_p1q50_d2048_eqt2x'] = dict(
    SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt2x'], lr_scale=2.8e-3 / 6e-4)

# L189 (user, 9 Dec: "a new component strong enough for A*"; L186 / L187: no change of the state update or the loop input
# makes loops >= 3 pay): multi-resolution recurrence - loops 1 - 2 unchanged, loop t >= 3 runs the shared core on the
# sequence pooled causally by 2^(t-2) (capped at 8) and adds the causally upsampled update. No parameters; deeper loops get
# cheaper (equal time kept at the base step counts: conservative). With the base and the deeper (mean 2) depth laws
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_mres_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], multires=8))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_mresmr2_eqw2'] = dict(
    _OPS, steps=70528, dotrec=dict(_OPS['dotrec'], multires=8, mean_recurrence=2))

# L190 (L188: at d2048 2x DOT-in-Parcae beats our DOT by 0.008 at r1, while ours wins by 0.012 at d768 and ties at d1536 -
# is it the value embeddings (+400M lookup parameters at d2048) growing in value with scale and data?): DOT-in-Parcae
# without value embeddings (no tables, no gates; ~3.7% faster, so x1.03 steps - checked against train seconds) at d2048
# 2x and in the d768 / d1536 recipe; plus fairness / seeds at 2x (GPT8 d1536 4e-3; DOT-in-Parcae d1536 2x; d2048 2x s2)
_D20 = SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt2x']
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_nove_d2048_eqt2x'] = dict(_D20, steps=85632, full=dict(_D20['full'], no_ve=True))
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_nove_eqw2'] = dict(_P1T, steps=68096, full=dict(_P1T['full'], no_ve=True))
_D15 = SPECS['parcae_dot_p1c6c1_mu2_lr28e4_pbatch_p1q50_d1536_eqt']
SPECS['parcae_dot_p1c6c1_mu2_lr28e4_pbatch_p1q50_nove_d1536_eqt'] = dict(_D15, steps=67840, full=dict(_D15['full'], no_ve=True))
SPECS['parcae_dot_p1c6c1_mu2_lr28e4_pbatch_p1q50_d1536_eqt2x'] = dict(_D15, steps=131840)
SPECS['parcae_gpt8_lr4e3_d1536_eqt2x'] = dict(SPECS['parcae_gpt8_lr8e3_d1536_eqt2x'], lr_scale=4e-3 / 6e-4)

# L192 (L190: no value embeddings are needed at any scale; the d2048 2x gap of our DOT to DOT-in-Parcae (+0.010) and the
# trend with width (d768 -0.012, d1536 0, d2048 +0.01) point at the init: ours a fixed N(0, 0.02) + GPT-2 scaled outputs,
# Parcae's scaled-zero N(0, 2 / (5 d)) with zero residual outputs): one swap on our DOT + Parcae schedule at three widths
for _src in (f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2', f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d1536_eqt',
             f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d2048_eqt', f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d2048_eqt2x'):
    SPECS[_src.replace('_parsched_', '_parsched_szinit_')] = dict(SPECS[_src], dotrec=dict(SPECS[_src]['dotrec'], init='scaledzero'))

# L194 (main tables): the closest prior, tilted Parcae (1, 6, 1) (no DOT part), at d1536 / d2048 in the current protocol
# (LR bracketed around 2e-3: DOT-in-Parcae's d1536 optimum is 2.8e-3, Parcae's d768 one 1.4e-3); equal time: Parcae
# runs 0.984 x DOT-in-Parcae's steps at d768 (64,640 / 65,664) -> d1536 64,768, d2048 40,832, d2048 2x 81,664
_POT1 = SPECS['parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2']
_C15 = SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_d1536_eqt']['config']
_C20P = SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt']['config']
for _lt, _lr in (('2e3', 2e-3), ('28e4', 2.8e-3)):
    SPECS[f'parcae_off_p1c6c1_mu2_lr{_lt}_pbatch_p1q50_d1536_eqt'] = dict(_POT1, steps=64768, lr_scale=_lr / 6e-4, config=_C15)
SPECS['parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_d1536_eqt'] = dict(_POT1, steps=64768, lr_scale=1.4e-3 / 6e-4, config=_C15)  # L197
SPECS['parcae_off_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt'] = dict(_POT1, steps=40832, lr_scale=2e-3 / 6e-4, config=_C20P)
SPECS['parcae_off_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt2x'] = dict(_POT1, steps=81664, lr_scale=2e-3 / 6e-4, config=_C20P)

# L196 (user, 10 Dec: raise the novelty - show the two fixes are general): Huginn (2, 4, 2) (its blocks, adapter, random
# s0, optimizer and schedule; mean recurrence 1 + backprop 1, LR x2.8 as before) with DOT's T_out ('we' form) and / or our
# r = 1 tilt. Equal time with our DOT (2, 4, 2) eqw (71,424 steps, 4,807 s): Huginn measured 1.258x slower per step
# (546.8 vs 687.8 ms, same GPU) -> 56,704 steps; tilted x1.05 -> 59,520; checked against train seconds after the run
_HG = SPECS['huginn_p2c4c2_r1_lr28']
for _tag, _extra, _steps in (('', {}, 56704), ('_p1q50', dict(depth_p1=.5), 59520), ('_tout', dict(coda_t='we'), 56704),
                             ('_tout_p1q50', dict(coda_t='we', depth_p1=.5), 59520)):
    SPECS[f'huginn_p2c4c2_r1_lr28{_tag}_eqw2'] = dict(_HG, steps=_steps, full=dict(_HG['full'], **_extra))

# L198 (user, 10 Dec: novelty plan (b) - an anytime baseline): the authors' Ouro (official code, MHA, T = 4, per-step
# losses with the entropy-regularised exit objective) with 8 shared layers at our d768 MHA 6 x 128 width, so T = 1 is the
# same 8 layer passes as GPT8 / our r = 1. Three LRs around the f19 one; steps set from measured speed (below)
for _lr, _tag in ((1.0, '10'), (.7, '07'), (1.4, '14'), (.5, '05'), (.35, '035')):  # L198b: .5 / .35 bracket the low edge
    SPECS[f'ouro_off_l8_t4_mha128_lr{_tag}'] = dict(SPECS['ouro_t4'], lr_scale=_lr, config=dict(d=768, heads=6, kv_heads=6, head_dim=128, ff=2048),
                                                   full=dict(SPECS['ouro_t4']['full'], kind='ouro_official', layers=8))
    # equal time with our DOT (1, 6, 1) tilted (72,960 steps): Ouro measured through the training path 20.0k vs 69.0k
    # tokens/s on the same idle GPU (it runs all T = 4 loops with gradients every step) -> 72,960 / 3.44 = 21,120 steps
    SPECS[f'ouro_off_l8_t4_mha128_lr{_tag}_eqw2'] = dict(SPECS[f'ouro_off_l8_t4_mha128_lr{_tag}'], steps=21120)
# L197b: Huginn at true equal time. The L196 step counts used a shared-GPU timing (1.258x); the B200 L197 runs measured
# 218.9k / 228.4k / 214.0k / 225.3k tokens/s (base / tilt / T_out / both), so 4,794 s (our DOT tilted, GPT8) needs
# 64,000 / 66,816 / 62,592 / 65,920 steps (the local A100 ratio 1.041 does not carry over to the B200)
_HG = SPECS['huginn_p2c4c2_r1_lr28']
for _tag, _extra, _steps in (('', {}, 64000), ('_p1q50', dict(depth_p1=.5), 66816), ('_tout', dict(coda_t='we'), 62592),
                             ('_tout_p1q50', dict(coda_t='we', depth_p1=.5), 65920)):
    SPECS[f'huginn_p2c4c2_r1_lr28{_tag}_eqw3'] = dict(_HG, steps=_steps, full=dict(_HG['full'], **_extra))

# L200 (novelty plan (a) at scale): Huginn (2, 4, 2) at d1536 (its config: GQA 24 x 64, kv 8, ff 4096; 206.1M; LR x1.0 =
# its best at d1536 in L98c) with / without DOT's T_out and the tilt, equal time with GPT8 d1536 (9,452 s): Huginn's
# B200 speed estimated from d768 (219k vs our DOT 248k tokens/s -> 0.883 x our d1536 128k = 113k) -> 65,152 steps,
# T_out 64,512, tilted x1.04 67,712 / 67,072; checked against train seconds after the run
_HG15 = SPECS['huginn_p2c4c2_r1_lr10_d1536']
for _tag, _extra, _steps in (('', {}, 65152), ('_tout', dict(coda_t='we'), 64512), ('_p1q50', dict(depth_p1=.5), 67712),
                             ('_tout_p1q50', dict(coda_t='we', depth_p1=.5), 67072)):
    SPECS[f'huginn_p2c4c2_r1_lr10{_tag}_d1536_eqt'] = dict(_HG15, steps=_steps, full=dict(_HG15['full'], **_extra))

# L201 (user, 10 Dec: "if we claim we help every looped model, check whether earlier methods help as much - and do the
# same for our entry T and the corresponding parts of Parcae and Huginn"), d768, 2 seeds, equal time:
# EXIT, on plain tilted Parcae (1, 6, 1) (64,640 steps): C = I; C h + lambda e (learned scalar long skip, the
#   modded-nanogpt U-Net / DenseFormer way); DOT's T_out; T_out without its output norm; T_out reading the token embedding
# EXIT, on Huginn (2, 4, 2) eqw3: ln_f(s) + lambda e (64,000); T_out full form W [n(s), n(e)] (L49; 62,592); T_out we
#   reading the token embedding (62,592)
# ENTRY (the loop injection swapped across families): Parcae + DOT's T (combine only, Parcae's LR, 64,640); Huginn with
#   DOT's T in its adapter's place (loop_t we, 64,000); our DOT with Parcae's decay injection (t_decay, 72,960)
_POT1 = SPECS['parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2']
for _ex in ('identity', 'skip', 'tout', 'tout_nonorm', 'tout_x0'):
    SPECS[f'parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_ex{_ex.replace("_", "")}_eqw2'] = dict(_POT1, full=dict(_POT1['full'], exit=_ex))
_HG = SPECS['huginn_p2c4c2_r1_lr28']
for _tag, _ct, _steps in (('_skip', 'skip', 64000), ('_toutfull', True, 62592), ('_toutx0', 'we_x0', 62592)):
    SPECS[f'huginn_p2c4c2_r1_lr28{_tag}_eqw3'] = dict(_HG, steps=_steps, full=dict(_HG['full'], coda_t=_ct))
SPECS['huginn_p2c4c2_r1_lr28_loopt_eqw3'] = dict(_HG, steps=64000, full=dict(_HG['full'], loop_t='we'))
SPECS['parcae_dotcomb_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2'] = dict(_P1T, steps=64640, lr_scale=1.4e-3 / 6e-4,
                                                                    full=dict(_P1T['full'], dot_parts=('combine',)))
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tdecay_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], t_decay=True))

# L202 (user, 11 Dec: "measure whatever is not measured yet"; reframe = one architecture that is both a better dense model
# and an anytime looped model): d768 unless named, steps from the cost model (GPT12 / GPT8 = 1.31 -> head ~4.9 layer units;
# GPT16 / GPT8 = 1.62; ours dense (1, 6, 1) 78,336 -> (1, 10, 1) 59,776, (1, 14, 1) 48,320; tilted / dense 0.931)
#   * compute-equivalence: GPT8 d768 at 2x tokens (LR 4e-3 = the 1x optimum, and 2.8e-3)
#   * the pair on a plain stack: our dense (1, 6, 1) without T_out (GPT8 + the entry T only)
#   * equal-token tax: our dense (1, 6, 1) at the tilted model's 72,960 steps
#   * scale: our dense (1, 6, 1) at d2048 (szinit, 2e-3, 46,336 x 78,336 / 72,960 -> 49,728)
#   * depth: our dense (1, 10, 1) vs GPT12, the tilted (1, 10, 1), our dense (1, 14, 1) vs GPT16 (new, LR 2e-3 / 1.4e-3)
_OD = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q100_p1c6c1_parsched_eqw2']
SPECS['parcae_gpt8_lr4e3_eqt2x'] = dict(SPECS['parcae_gpt8_lr4e3_eqt'], steps=152576)
SPECS['parcae_gpt8_lr28e4_eqt2x'] = dict(SPECS['parcae_gpt8_lr28e4_eqt'], steps=152576)
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q100_p1c6c1_parsched_notout_eqw2'] = dict(_OD, dotrec=dict(_OD['dotrec'], final_t=False))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q100_p1c6c1_parsched_eqtok'] = dict(_OD, steps=72960)
_ODD = SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_szinit_d2048_eqt']
SPECS[f'{_O7}_mha128_muon_lr2e3_p1q100_p1c6c1_parsched_szinit_d2048_eqt'] = dict(_ODD, steps=49728,
                                                                                 dotrec=dict(_ODD['dotrec'], depth_p1=1.0))
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _lr, _lt in ((1.4e-3, '14e4'), (1e-3, '1e3')):
    for _c, _st in ((10, 59776), (14, 48320)):
        SPECS[f'{_O7}_mha128_muon_lr{_lt}_p1q100_p1c{_c}c1_parsched_eqw2'] = dict(
            _OD, steps=_st, lr_scale=_lr / 6e-4, dotrec=dict(_OD['dotrec'], core_layers=_c))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c10c1_parsched_eqw2'] = dict(_OPS, steps=55616,
                                                                      dotrec=dict(_OPS['dotrec'], core_layers=10))
for _lr, _lt in ((2e-3, '2e3'), (1.4e-3, '14e4')):
    SPECS[f'parcae_gpt16_lr{_lt}_eqt'] = dict(SPECS['parcae_gpt8_lr4e3_4x'], blocks=16, lr_scale=_lr / 6e-4, steps=47104,
                                             full=dict(SPECS['parcae_gpt8_lr4e3_4x']['full'], layers=16))

# L203 (user, 11 Dec: "RMSNorm -> Partial RMSNorm, a different partial at each loop?"): the loop T's output norm only
# (T_out and the block norms unchanged), our DOT (1, 6, 1) tilted + Parcae schedule, d768, 72,960 steps: the RMS from a
# fixed 1/8 of the channels (isolates the partial estimate); from a 1/8 block that moves with the loop (the user's idea);
# from a half that alternates with the loop
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _fr, _rot in (('prms8', 0.125, False), ('prms8rot', 0.125, True), ('prms2rot', 0.5, True)):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], prms=_fr,
                                                                                               prms_rot=_rot))

# L204 (user, 11 Dec: "add the variants in the core layers too, not only in T"): the two pre-norms of each of the 6 shared
# core blocks as partial RMSNorms (1/8 of the channels; prelude, coda, QK-norm and T_out unchanged): fixed first block;
# the block moving with the loop; moving with layer and loop; and the loop-moving block in both the loop T and the core
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _extra in (('cprms8', dict(cprms=0.125)), ('cprms8rot', dict(cprms=0.125, cprms_rot='loop')),
                     ('cprms8lrot', dict(cprms=0.125, cprms_rot='layer')),
                     ('aprms8rot', dict(prms=0.125, prms_rot=True, cprms=0.125, cprms_rot='loop'))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))

# L205 (user, 11 Dec: "add the remaining variants of cprms and aprms"): the rest of the grid, same base and steps as L204
#   core (cprms): fraction 1/2 (fixed, loop, layer+loop), 1/4 (loop, layer+loop), 1/16 (loop), and 1/8 with a different
#   block per norm that stays the same in every loop (layerfix); layer+loop at 1/2 and 1/4 with loop stride 1 (the default
#   stride 12 is 0 mod 2 and mod 4)
#   loop T + core (aprms): 1/8 fixed, 1/8 (T by loop, core by layer+loop), 1/2 by loop, 1/4 by loop
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _extra in (('cprms2', dict(cprms=0.5)), ('cprms2rot', dict(cprms=0.5, cprms_rot='loop')),
                     ('cprms2lrot', dict(cprms=0.5, cprms_rot='layer', cprms_stride=1)),
                     ('cprms4rot', dict(cprms=0.25, cprms_rot='loop')),
                     ('cprms4lrot', dict(cprms=0.25, cprms_rot='layer', cprms_stride=1)),
                     ('cprms16rot', dict(cprms=0.0625, cprms_rot='loop')),
                     ('cprms8lfix', dict(cprms=0.125, cprms_rot='layerfix')),
                     ('aprms8', dict(prms=0.125, cprms=0.125)),
                     ('aprms8lrot', dict(prms=0.125, prms_rot=True, cprms=0.125, cprms_rot='layer')),
                     ('aprms2rot', dict(prms=0.5, prms_rot=True, cprms=0.5, cprms_rot='loop')),
                     ('aprms4rot', dict(prms=0.25, prms_rot=True, cprms=0.25, cprms_rot='loop'))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))

# L206 (user, 11 Dec: "keep the main parameters but change factors such as pre-norm -> post-norm in the core between
# loops"): no new parameter, the same weights arranged differently, our DOT (1, 6, 1) tilted + Parcae schedule, d768:
#   cpost     post-norm core in every loop (the structure control)
#   cprepost  loop 1 pre-norm, loops >= 2 post-norm          cpostpre  loop 1 post-norm, loops >= 2 pre-norm
#   corderalt even loops run MLP before attention             crevalt   even loops run the 6 core blocks in reverse order
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _extra in (('cpost', dict(core_norm='post')), ('cprepost', dict(core_norm='prepost')),
                     ('cpostpre', dict(core_norm='postpre')), ('corderalt', dict(core_order_alt=True)),
                     ('crevalt', dict(core_rev_alt=True))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))

# L207 (user, 11 Dec: "post-norm may need a warm-up, or train post-norm at loop 1, then pre-norm at loop 1, then stack";
# "crevalt - did we try it with a warm-up?"): same base and steps as L206
#   *_wu2k   2,000-step linear warm-up (2.7%) + Parcae's 50% cool-down: cpost, cprepost, cpostpre, and the base (control)
#   *_cur    curriculum: 10% of the steps at r = 1 with the post-norm core, 10% at r = 1 pre-norm, then the tilted sampler
#            with the arm's own arrangement (with the 2,000-step warm-up): cprepost, cpostpre
#   crevalt_cur / base_cur: 20% at r = 1, then the tilted sampler (stack later; Parcae's schedule)
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
_WU = dict(sched='warm_cool50', warmup=2000)
_CUR = ((0.1, True, 'post'), (0.1, True, 'pre'), (0.8, False, None))
_STACK = ((0.2, True, None), (0.8, False, None))
for _tag, _extra in (('cpost_wu2k', dict(core_norm='post', **_WU)), ('cprepost_wu2k', dict(core_norm='prepost', **_WU)),
                     ('cpostpre_wu2k', dict(core_norm='postpre', **_WU)), ('base_wu2k', dict(_WU)),
                     ('cprepost_cur', dict(core_norm='prepost', cur=_CUR, **_WU)),
                     ('cpostpre_cur', dict(core_norm='postpre', cur=_CUR, **_WU)),
                     ('crevalt_cur', dict(core_rev_alt=True, cur=_STACK)), ('base_cur', dict(cur=_STACK))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))

# L208 (user, 11 Dec: "I asked to use the order-robust DOT sandwich for the looped model, a different order in each
# loop"): the L142 idea (old recipe: no gain over a fixed-order sandwich loop) in the current recipe - our DOT (1, 6, 1)
# tilted + Parcae schedule, d768, with one shared sandwich T (receiver codes, W = 0 and codes = 0 at init) before core
# blocks 2..6 of every loop. sand_fixed: canonical order in every loop (the control); sand_rev: even loops reversed;
# sand_rand: a fixed random permutation per loop index (loop 1 canonical); sand_rand_warm: first 20% of the steps at
# r = 1 with a random core order per step (the order-robust sandwich phase), then sand_rand
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _extra in (('sand_fixed', dict(sand=True)), ('sand_rev', dict(sand=True, sand_order='rev')),
                     ('sand_rand', dict(sand=True, sand_order='rand')),
                     ('sand_rand_warm', dict(sand=True, sand_order='rand', sand_warm=0.2))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))

# L209 (user, 11 Dec: "see what can be improved or which variants of this approach to try"): variants of the L208
# sandwich loop, same base and steps: milder orders (cyc: loop r starts at block r - 1; pairswap: even loops swap
# neighbours); sandwich T without its output norm (rand order); the sandwich T reusing the loop T's anchor W n(e) (no W of
# its own, codes only; rand order); a longer order-robust phase (50% at r = 1 with random orders, as the old sandwich's
# phase A); a fresh random order per training step at loops >= 2 (evaluated with the fixed per-loop permutations)
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _extra in (('sand_cyc', dict(sand=True, sand_order='cyc')), ('sand_pairswap', dict(sand=True, sand_order='pairswap')),
                     ('sand_rand_nonorm', dict(sand=True, sand_order='rand', sand_norm=False)),
                     ('sand_rand_share', dict(sand=True, sand_order='rand', sand_share=True)),
                     ('sand_rand_warm50', dict(sand=True, sand_order='rand', sand_warm=0.5)),
                     ('sand_randtrain', dict(sand=True, sand_order='randtrain'))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))

# L210 (L201: a scalar long skip from the prelude to the exit already gives most of T_out's gain - Parcae -0.013 vs T_out
# -0.016/-0.019, Huginn -0.031 vs -0.026): the rung between the scalar and the matrix, a per-channel lambda (ones at init)
SPECS['parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_exvskip_eqw2'] = dict(_POT1, full=dict(_POT1['full'], exit='vskip'))
SPECS['huginn_p2c4c2_r1_lr28_vskip_eqw3'] = dict(_HG, steps=64000, full=dict(_HG['full'], coda_t='vskip'))

# L211 (L202 offline (i): GPT8 d768 jumps at 2x its best LR - 8e-3: max rise 0.123, 14.5 jumps per run - while DOT was
# never run that far above its optimum 1.4e-3): our DOT d768 at 2x and ~3x its best LR, looped (2.8e-3, 4e-3) and dense
# (2.8e-3), local, seed 0 - the stability half of the reframed claim
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
_OD = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q100_p1c6c1_parsched_eqw2']
for _lt, _lr in (('28e4', 2.8e-3), ('4e3', 4e-3)):
    SPECS[f'{_O7}_mha128_muon_lr{_lt}_p1q50_p1c6c1_parsched_eqw2'] = dict(_OPS, lr_scale=_lr / 6e-4)
SPECS[f'{_O7}_mha128_muon_lr28e4_p1q100_p1c6c1_parsched_eqw2'] = dict(_OD, lr_scale=2.8e-3 / 6e-4)

# L212 (user, 11 Dec: "are there variants combining the DOT sandwich loop with core changes across loops (RMSNorm ...)?"):
# the sandwich loop with a per-loop random core order (sand_rand) combined with the loop-dependent core changes, local
# (A100), seed 0, with sand_rand itself rerun locally as the same-hardware reference
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
_SR = dict(sand=True, sand_order='rand')
for _tag, _extra in (('sand_rand_cprms8rot', dict(_SR, cprms=0.125, cprms_rot='loop')),
                     ('sand_rand_aprms8rot', dict(_SR, prms=0.125, prms_rot=True, cprms=0.125, cprms_rot='loop')),
                     ('sand_rand_sprms8rot', dict(_SR, sand_prms=0.125)),
                     ('sand_rand_cprepost', dict(_SR, core_norm='prepost'))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))

# L212b (L202 a02: sand_fixed - the shared sandwich T before core blocks 2..6, canonical order - is -0.013 / -0.010 at
# r1 / r2 s0): the same loop-dependent core changes on the sand_fixed base instead of sand_rand
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
_SF = dict(sand=True)
for _tag, _extra in (('sand_fixed_cprms8rot', dict(_SF, cprms=0.125, cprms_rot='loop')),
                     ('sand_fixed_aprms8rot', dict(_SF, prms=0.125, prms_rot=True, cprms=0.125, cprms_rot='loop')),
                     ('sand_fixed_sprms8rot', dict(_SF, sand_prms=0.125)),
                     ('sand_fixed_cprepost', dict(_SF, core_norm='prepost'))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))

# L213 (user, 11 Dec, "ok"): firm up the two positive arms with seeds 4-6 (the DOT base has s0-s7), and close the two open
# LR edges - GPT16 was best at its top LR (2e-3 > 1.4e-3) -> 2.8e-3; GPT8 d768 at 2x data was best at its lowest LR
# (2.8e-3 > 4e-3) -> 2e-3
SPECS['parcae_gpt16_lr28e4_eqt'] = dict(SPECS['parcae_gpt16_lr2e3_eqt'], lr_scale=2.8e-3 / 6e-4)
SPECS['parcae_gpt8_lr2e3_eqt2x'] = dict(SPECS['parcae_gpt8_lr2e3_eqt'], steps=152576)

# L214 (user, 11 Dec: claim = looped DOT + a new component; the only positive new part is sand_fixed - a shared
# translator with receiver codes before every core block, which also removes the looping tax at r1): dissect it and check
# that it grows, d768 unless named, seeds s4 / s5 (the paper's seeds; base s4 / s5 3.5438 / 3.5456):
#   sand_fixed_nocode   no receiver codes (renormalise + anchor only)
#   sand_fixed_noe      no input anchor (renormalise + receiver code only)
#   sand_fixed_share    the sandwich T reuses the loop T's anchor W n(e) (codes only, +5k parameters)
#   sand_all            ONE translator at every boundary: loop entry, before every core block, exit (pair_shared_we +
#                       sand_share + the loop T's output norm; entry / exit / block codes) - fewer parameters than the base
#   sand_fixed dense    never looping (p1 = 1.0) with the sandwich, vs our dense DOT at s4 / s5 (also run)
#   sand_fixed d1536    seeds 1 / 2 (base d1536 s1 / s2 3.3800 / 3.3760)
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _extra in (('sand_fixed_nocode', dict(sand=True, sand_code=False)),
                     ('sand_fixed_noe', dict(sand=True, sand_anchor=False)),
                     ('sand_fixed_share', dict(sand=True, sand_share=True)),
                     ('sand_all', dict(sand=True, sand_share=True, sand_share_norm=True, pair_shared_we=True))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))
_OD = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q100_p1c6c1_parsched_eqw2']
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q100_p1c6c1_parsched_sand_fixed_eqw2'] = dict(_OD, dotrec=dict(_OD['dotrec'], sand=True))
_O15 = SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d1536_eqt']
SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_sand_fixed_d1536_eqt'] = dict(_O15, dotrec=dict(_O15['dotrec'], sand=True))

# L215 (user, 12 Dec: "a different T for each block within the same loop?"): sand_pos - one unshared sandwich T per
# position before core blocks 2..6 (no codes), fixed order; the ablation of the shared sandwich T (+2.95M at d768)
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_sand_pos_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], sand=True, sand_pos=True))

# L216 (user, 12 Dec: "loops that differ hurt - how to get past it? a new norm, dropout differing between loops, or loop 1
# with many layers and later loops with only a few - try it with the sandwich DOT and the plain DOT"): d768, seeds s4 / s5
#   tail3 / head3   loops >= 2 run only B4..B6 / B1..B3 (loop 1 runs all six)
#   sand_tail3      the sandwich DOT with tail3 (B4 gets its own sandwich T with B4's code when a loop enters there)
#   ldrop50         training only: in loops >= 2 each core block is dropped with p = 0.5; evaluation runs all blocks,
#                   plus r2 / r4 with tail3 and head3 on the same checkpoint (a compute dial for later loops)
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _extra in (('tail3', dict(loop_blocks='tail3')), ('head3', dict(loop_blocks='head3')),
                     ('sand_tail3', dict(sand=True, loop_blocks='tail3')), ('ldrop50', dict(layerdrop=0.5))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))

# L216b (user, 12 Dec: "why training only? inference matters too; layer dropping probably suits the sandwich DOT; unit
# dropout works for the plain DOT too"): d768, s4 / s5
#   sand_ldrop50   the sandwich DOT with the training-only per-loop layer drop (evaluated full and with tail3 / head3)
#   udrop10        unit dropout 0.1 on the core sub-layer outputs in loops >= 2 only (training only)
#   udrop10_all    the same in every loop (control: dropout itself vs loops that differ)
#   ffnhalf_later  loops >= 2 run a fixed half of every core FFN (units 0..1023), in training and inference alike
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _extra in (('sand_ldrop50', dict(sand=True, layerdrop=0.5)), ('udrop10', dict(udrop=0.1)),
                     ('udrop10_all', dict(udrop=0.1, udrop_all=True)), ('ffnhalf_later', dict(ffn_later=0.5))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], **_extra))

# L217 (user, 12 Dec: "share W_q/k/v between layers: one set in loop 1, another in later loops - no new parameters";
# literature: CLA shares K, V between adjacent layers; MASA shares Q, K, V, O through a dictionary; MoR / PLT reuse the first
# loop's KV): core blocks paired (B1, B2), (B3, B4), (B5, B6); loop 1 uses the first block's projections for both blocks of
# a pair, loops >= 2 the second block's; bank_qkv / bank_kv (CLA-like) / bank_qk; d768, s4 / s5
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _w in (('bank_qkv', 'qkv'), ('bank_kv', 'kv'), ('bank_qk', 'qk')):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], qkv_bank=_w))

# L219 (user, 12 Dec: MASA on the loop; "test whether MASA as described works; should we use its stabiliser, and how
# (one or several MLPs - unclear in the paper)"; "try idea B"; "not idea C (novelty)"): d768, seeds s4 / s5
#   looped DOT + MasaLoop (atoms = the core's own matrices, per-loop coefficients, identity at init):
#     masa_qkvo_direct_g2 / _g4   coefficients learned directly, 2 or 4 loop groups (loops >= groups share the last)
#     masa_qkvo_mlp_g4            MASA's stabiliser read as: per (loop group, layer) embedding -> one MLP per projection
#     masa_qkvo_mlp1_g4           ... -> one MLP for all projections
#     masa_qkvo_sin               idea B: sinusoidal loop-index embedding + layer embedding -> MLP (any loop, no groups)
#     masa_qkv_direct_g2          O left untouched
#   MASA as published on the never-looping DOT (replication; vs dense DOT s4 / s5): the core's q / k / v replaced by S = 2
#   shared atoms (L / 3), coefficients direct or through the stabiliser
_OPS = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _ml in (('masa_qkvo_direct_g2', dict(projs='qkvo', groups=2, mode='direct')),
                  ('masa_qkvo_direct_g4', dict(projs='qkvo', groups=4, mode='direct')),
                  ('masa_qkvo_mlp_g4', dict(projs='qkvo', groups=4, mode='mlp')),
                  ('masa_qkvo_mlp1_g4', dict(projs='qkvo', groups=4, mode='mlp1')),
                  ('masa_qkvo_sin', dict(projs='qkvo', groups=1, mode='sin')),
                  ('masa_qkv_direct_g2', dict(projs='qkv', groups=2, mode='direct'))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(_OPS, dotrec=dict(_OPS['dotrec'], masa_loop=_ml))
_OD = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q100_p1c6c1_parsched_eqw2']
for _tag, _mlp in (('masacore_qkv_s2', False), ('masacore_qkv_s2_mlp', True)):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q100_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _OD, dotrec=dict(_OD['dotrec'], masa_core=dict(S=2, projs='qkv', mlp=_mlp)))

# L220 (12 Dec, code review area 2 - baseline fairness; local): the main-table baselines' LRs were bracketed at the
# untilted (2, 4, 2) layout (Parcae 1.4e-3 of {1e-3, 1.4e-3, 2e-3, 4e-3}; DOT-in-Parcae 2e-3 of {1.4e-3, 2e-3, 4e-3})
# and carried to the tilted (1, 6, 1) main setting, while DOT and GPT8 were bracketed in their own main setting. Bracket
# them there too (same steps - equal time does not depend on LR): Parcae tilted 1e-3 / 2e-3, DOT-in-Parcae tilted 1.4e-3
_PO1 = SPECS['parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2']
_PD1 = SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_eqw2']
SPECS['parcae_off_p1c6c1_mu2_lr1e3_pbatch_p1q50_eqw2'] = dict(_PO1, lr_scale=1e-3 / 6e-4)
SPECS['parcae_off_p1c6c1_mu2_lr2e3_pbatch_p1q50_eqw2'] = dict(_PO1, lr_scale=2e-3 / 6e-4)
SPECS['parcae_dot_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2'] = dict(_PD1, lr_scale=1.4e-3 / 6e-4)

# L221 (12 Dec, prepared; B200 only with the user's go-ahead): the L216 / L217 arms whose Muon matrices took ghost steps
# (code review round 2, F10; scripts/ghost_step_audit.py), rerun unchanged except that the DOT optimizer now skips
# gradient-less matrices (dot_recurrent.muon_skip_none). '_f10' only renames them apart from the confounded L216 runs.
for _tag in ('tail3', 'head3', 'ldrop50', 'bank_qkv'):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_f10_eqw2'] = dict(
        SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'])

# L222 (user, 12 Dec: "ok, do what you proposed" - the main comparison at a larger token budget): d2048 at 4x the
# equal-time budget (~3.2B tokens, ~8 tokens per parameter; 4.3x is the most the pinned E2 + E2X rows allow without
# repetition). Same specs as the bracketed eqt arms, steps x 4 (equal time is preserved: every arm scales by 4):
#   looped DOT (1, 6, 1) 2e-3; never-looping DOT (1, 6, 1) 2e-3; tilted Parcae (1, 6, 1) 2e-3 (closest prior);
#   GPT8 2e-3 (2 seeds) and 2.8e-3 (1 seed) - GPT8's best LR fell with budget (4e-3 lost at 2x, 2.8e-3 spiked once)
# L224 (user, 13 Dec "ok": recheck the "loop-owned parameters never help" memo, whose arms ran with Muon ghost steps, F10):
# the two loop-owned designs of L151 / L155 on the current recipe ((1, 6, 1), tilted sampler, 1.4e-3, eqw2) with the fixed
# DOT optimizer - per-loop attention heads (2 of 6 heads owned per loop set, 3 sets, clamp) and the last core block owned
# per loop set (3 sets). Equal compute per step (only parameters added), so the base's 72,960 steps.
for _tag, _key, _val in (('lhsplit_clamp', 'loop_heads', dict(mode='split', heads=2, sets=3, wrap='clamp')),
                         ('ll_split_last', 'loop_layers', dict(kind='split', own=(5,), sets=3))):
    _b = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_f10_eqw2'] = dict(_b, dotrec=dict(_b['dotrec'], **{_key: _val}))

# L225 (user, 13 Dec "ok" to A + B): (A) the state-dependent injection gate (t_sgate 'lowrank', +0.39M at d1536) - the only
# add-on that ever passed (L131, d1536 -0.011 / -0.007, on the pre-Muon recipe) - on the current recipe, with its controls:
# the gate read from n(e) instead of n(s) ('lowrank_e': token- but not state-dependent) and T_out only ('lowrank_out');
# d1536 (where it won) and the d768 main-table seeds. (B) the d2048 gap to DOT-in-Parcae: Parcae's injection combination
# (t_decay) on our DOT at d2048 2x, and DOT-in-Parcae at d2048 4x beside L222.
for _base in (f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d1536_eqt', f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2'):
    for _tag, _mode in (('wesgl', 'lowrank'), ('wesgle', 'lowrank_e'), ('wesglo', 'lowrank_out')):
        _n = _base.replace('_parsched_', f'_parsched_{_tag}_')
        SPECS[_n] = dict(SPECS[_base], dotrec=dict(SPECS[_base]['dotrec'], t_sgate=_mode))
_b2x = SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d2048_eqt2x']
SPECS[f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_tdecay_d2048_eqt2x'] = dict(_b2x, dotrec=dict(_b2x['dotrec'], t_decay=True))
SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt4x'] = dict(
    SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt'], steps=4 * SPECS['parcae_dot_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt']['steps'])

# L226 (user, 13 Dec: "and idea 2 of that doc too"): trajectory readout at T_out (docs/DOT_NOVEL_ARCHITECTURE_IDEAS_20261212.md
# idea 2, with the review's init fix: base-identical at every r) on the main d768 recipe; +0.20M (AdamW), read-out only
_b = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_traj_eqw2'] = dict(_b, dotrec=dict(_b['dotrec'], traj_out=True))

# L228 (user, 13 Dec: "MoE-T, try both the e- and the s-routed version"): mixture of 4 low-rank (64) experts on the plain
# DOT translators (loop T and T_out), routed by n(e) (once per forward) or by rms(s) (every recurrence); +0.79M, AdamW
_b = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _route in ('s', 'e'):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tmoe{_route}_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t_moe=dict(k=4, rank=64, route=_route)))
    # full d x d experts (user, 13 Dec: "try both low-rank and d x d experts"): +4.72M, Muon, same steps (equal tokens);
    # read at equal time with the measured train-seconds correction
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tmoe{_route}full_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t_moe=dict(k=4, rank=None, route=_route)))
    # standard MoE from scratch (user, 13 Dec): expert 1 = W, experts 2-4 random like W, no shared term; +3.54M, Muon
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tmoe{_route}std_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t_moe=dict(k=4, rank=None, route=_route, init='random')))
    # parameter-neutral split (user, 13 Dec): W replaced by 4 random-init rank-96 experts (4 x 2 x 96 x 768 = 768^2)
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tmoe{_route}split_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t_moe=dict(k=4, rank=None, route=_route, init='split')))
# L229 (user, 13 Dec): parameter-neutral splits into 2 / 3 experts (rank 192 / 128), and twice W's parameters split into 4
# (rank 192; +1 W per translator, vs +3 W for four d x d experts) - state-routed; and an MoE after the plain T
for _tag, _cfg in (('tmoessplit2', dict(k=2, init='split')), ('tmoessplit3', dict(k=3, init='split')),
                   ('tmoessplit4x2', dict(k=4, init='split', mult=2))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t_moe=dict(rank=None, route='s', **_cfg)))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tmoeafter_eqw2'] = dict(
    _b, dotrec=dict(_b['dotrec'], t_moe_after=dict(k=4, rank=128)))
# L230 (user, 13 Dec: "pick a few earlier directions that were not all-in and rerun them"): independent random init in
# place of the base-identical one - loop-owned heads / last block per loop set drawn fresh (L224 used copies), and the
# trajectory readout reading every state from step 0 (L226 starts base-identical with beta = -8)
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_lhsplit_fresh_eqw2'] = dict(
    _b, dotrec=dict(_b['dotrec'], loop_heads=dict(mode='split', heads=2, sets=3, wrap='clamp', init='fresh')))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_ll_split_last_fresh_eqw2'] = dict(
    _b, dotrec=dict(_b['dotrec'], loop_layers=dict(kind='split', own=(5,), sets=3, init='fresh')))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_trajuni_eqw2'] = dict(_b, dotrec=dict(_b['dotrec'], traj_out='uniform'))

# L231 (user, 13 Dec: "sao lại tự chế ra MoE mềm? ... phải theo MoE chuẩn"): the standard sparse MoE (Mixtral / Switch /
# ST-MoE recipe, dot_recurrent.SparseTMoE) in place of each DOT translator's W: 8 d x d experts N(0, 0.02), fp32 router,
# top-2 renormalised (Mixtral) or top-1 (Switch), dropless, load-balance loss 0.01 (HF form) + z-loss 1e-3, all on Muon;
# routed by the state s (the user's choice) or by n(e) (the experts' own input, the textbook placement). +8.3M effective
# parameters (8 W per translator, W itself unused), active per token 2 W (top-2) or 1 W (top-1).
_b = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
for _tag, _cfg in (('tsmoe8top2s', dict(e=8, top=2, route='s')), ('tsmoe8top1s', dict(e=8, top=1, route='s')),
                   ('tsmoe8top2e', dict(e=8, top=2, route='e'))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t_smoe=dict(_cfg, router_norm=False)))  # as launched in L231 (raw s; stopped)
# L232 (user, 13 Dec: "làm và train đúng như MoE chuẩn, mọi thứ theo best practice"; "thử tất"; "4 expert được không"):
# every expert form, standard training (top-k fp32 router on the normalised state, dropless, balance 0.01 + z 1e-3,
# Muon, N(0, 0.02)), routed by the state s:
#   A linear d x d experts, replace W          8 top-2 | 4 top-1
#   B SwiGLU h256 experts (active = W), replace W (Switch)   8 top-1 | 4 top-1
#   C SwiGLU h128 experts (active = W), replace W (Mixtral-small)   16 top-2
#   D W kept as the shared expert + SwiGLU routed experts (DeepSeekMoE)   8 x h64 top-2 | 4 x h128 top-1
#   E W kept + LoRA experts (MoLoRA)   8 x r32 top-2 | 4 x r64 top-1
for _tag, _cfg in (('smoeA8', dict(e=8, top=2, kind='linear')), ('smoeA4', dict(e=4, top=1, kind='linear')),
                   ('smoeB8', dict(e=8, top=1, kind='swiglu', hidden=256)),
                   ('smoeB4', dict(e=4, top=1, kind='swiglu', hidden=256)),
                   ('smoeC16', dict(e=16, top=2, kind='swiglu', hidden=128)),
                   ('smoeD8', dict(e=8, top=2, kind='swiglu', hidden=64, shared=True)),
                   ('smoeD4', dict(e=4, top=1, kind='swiglu', hidden=128, shared=True)),
                   ('smoeE8', dict(e=8, top=2, kind='lora', rank=32, shared=True)),
                   ('smoeE4', dict(e=4, top=1, kind='lora', rank=64, shared=True))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t_smoe=dict(_cfg, route='s')))

# L233 (user, 14 Dec: "MoE at T input seems unnecessary - it is too early"): the standard MoE-T at T_out only (the loop T
# keeps its plain W; at loop 1 s_0 = e, so a T_in router sees no state), plus the FLOP-matched dense controls (best
# practice: MoE vs dense of equal active compute) - the same SparseTMoE code with E = 1 (gate 1: a dense expert).
for _tag, _cfg in (('smoeB4o', dict(e=4, top=1, kind='swiglu', hidden=256)),
                   ('smoeD8o', dict(e=8, top=2, kind='swiglu', hidden=64, shared=True)),
                   ('smoeD4o', dict(e=4, top=1, kind='swiglu', hidden=128, shared=True)),
                   ('smoeA8o', dict(e=8, top=2, kind='linear')),
                   ('smoeA4o', dict(e=4, top=1, kind='linear')),  # Switch: 4 linear experts, top-1 (user: 4 experts)
                   ('denseBo', dict(e=1, top=1, kind='swiglu', hidden=256)),
                   ('denseDo', dict(e=1, top=1, kind='swiglu', hidden=128, shared=True))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t_smoe=dict(_cfg, route='s', where='out', dispatch='sorted')))  # same maths

# L233b (user, 14 Dec: "chạy lại tất cả theo dạng MoE chuẩn"): the standard grid only - experts of the same type as the
# replaced layer (linear d x d maps, as W), Mixtral (8, top-2) / Switch (top-1, 8 or 4), router on RMSNorm(s) or on n(e)
# (the experts' own input), at both translators or at T_out only; balance 0.01 + z 1e-3, dropless, N(0, 0.02), Muon.
for _tag, _cfg in (('smoeA8t1', dict(e=8, top=1, route='s', where='both')),
                   ('smoeA4e', dict(e=4, top=1, route='e', where='both')),
                   ('smoeA8oe', dict(e=8, top=2, route='e', where='out')),
                   ('smoeA4oe', dict(e=4, top=1, route='e', where='out'))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t_smoe=dict(_cfg, kind='linear', dispatch='sorted')))

# L234 (docs/DOT_MOET_CODE_REVIEW_20261213.md, M1-M4 fixed via std2; user 14 Dec: "chạy lại tất cả theo dạng MoE chuẩn"):
# the standard MoE-T grid - linear d x d experts (the replaced layer's own type), N(0, 0.02), Muon; fp32 router on AdamW
# with no weight decay (M1); the replaced W removed and not computed (M2); route 'e' cached once per forward (M3);
# balance 0.01 with f_e normalised by top (M4) + z-loss 1e-3; dropless, sorted dispatch. Columns: Mixtral 8 top-2,
# Mixtral 4 top-2, Switch 4 top-1; rows: router on n(e) (the textbook: the experts' own input) or on RMSNorm(s), at both
# translators or at T_out only. Arm msm{E}k{top}{route}_{b|o}.
for _E, _k in ((8, 2), (4, 2), (4, 1)):
    for _route in ('e', 's'):
        for _where, _w in (('both', 'b'), ('out', 'o')):
            SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_msm{_E}k{_k}{_route}_{_w}_eqw2'] = dict(
                _b, dotrec=dict(_b['dotrec'], t_smoe=dict(e=_E, top=_k, route=_route, where=_where, kind='linear',
                                                          dispatch='sorted', std2=True)))

# L235 (user, 14 Dec: "thử lại FFN 1 lớp ẩn với activation func"): the L78 anchor FFN on the current recipe - each
# translator's W replaced by a SwiGLU FFN d -> 2048 -> d of n(e) (TMLP; computed once per forward, as W n(e)); dense,
# not MoE. L78 (old recipe, d768): -0.011 / -0.012; L82 (d1536): +0.009 / +0.018. +8.26M parameters, ~+3% time.
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tffn2048_eqw2'] = dict(
    _b, dotrec=dict(_b['dotrec'], t='mlp', t_ff=2048, t_hidden=1))

# L236 (user, 14 Dec: fine-grained MoE on the FFN T): the OLMoE recipe (Muennighoff et al. 2024: SwiGLU experts, softmax
# router on the FFN's own input n(e), top-k with no renormalisation (norm_topk_prob False), balance 0.01 + z-loss 1e-3,
# dropless, no shared expert) in place of each translator's FFN; std2 (router AdamW wd 0, f_e / top, cached once per
# forward since n(e) is loop-invariant, the replaced W removed). Sizes: fine-grained x2 / x4 = 16 / 32 experts of
# hidden 256, top-8 (active hidden 2048 = the L235 dense FFN); OLMoE expert size d/2 = 384 with top-4 (16 experts,
# active 1536) or top-2 (8 experts, active 768), total = 4x active. FLOP-matched dense controls: L235 (2048) and dense
# SwiGLU FFN T of hidden 1536 / 768.
for _tag, _cfg in (('fgmoe16x256k8', dict(e=16, top=8, hidden=256)), ('fgmoe32x256k8', dict(e=32, top=8, hidden=256)),
                   ('fgmoe16x384k4', dict(e=16, top=4, hidden=384)), ('fgmoe8x384k2', dict(e=8, top=2, hidden=384))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t_smoe=dict(_cfg, kind='swiglu', route='e', where='both', renorm=True,
                                                  dispatch='sorted', std2=True)))  # FG1: sum of top-k gates = 1
for _h in (1536, 768):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tffn{_h}_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t='mlp', t_ff=_h, t_hidden=1))

# L237 (user, 14 Dec: "nên thử 4x"): the standard MoE-T form whose gap to the base kept falling to the end of L234
# (Mixtral 8 top-2, router on RMSNorm(s), both translators; calibration gap +0.0073 / +0.0005 / +0.0001 / -0.0009 at
# 25 / 50 / 75 / 100%) and the base, both at 4x the tokens (same recipe, steps x4)
for _a in (f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2',
           f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_msm8k2s_b_eqw2'):
    SPECS[_a + '4x'] = dict(SPECS[_a], steps=4 * SPECS[_a]['steps'])

# L238 (user, 14 Dec: "choose the theoretically strongest form, heavy is fine, to see if it beats the non-MoE model,
# then cut the weight"): the full OLMoE-1B-7B configuration on each translator's FFN (64 SwiGLU experts of hidden d/2,
# top-8, active hidden 4d = 3072, total = 8x active; router on n(e), balance 0.01 + z 1e-3, dropless, std2), at 1x and
# 4x tokens. Gates: renormalised over the top-8 (review FG1, 14 Dec; OLMoE's raw gates shrink the anchor to k/E here -
# the raw form survives only as the fgmoe16x384k4noren ablation)
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_fgmoe64x384k8_eqw2'] = dict(
    _b, dotrec=dict(_b['dotrec'], t_smoe=dict(e=64, top=8, hidden=384, kind='swiglu', route='e', where='both',
                                              renorm=True, dispatch='sorted', std2=True)))  # FG1
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_fgmoe64x384k8_eqw24x'] = dict(
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_fgmoe64x384k8_eqw2'],
    steps=4 * SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_fgmoe64x384k8_eqw2']['steps'])

# docs/DOT_FGMOET_AND_4X_REVIEW_20261214.md (FG1-FG4): the fine-grained arms above now renormalise the top-k gates (FG1:
# with OLMoE's raw gates the anchor shrinks to k/E under Muon's weight decay - Mixtral / Qwen3-MoE / DeepSeek-V3 renormalise);
# FG2: the dense FFN-T control of active hidden 3072 = 4d for the OLMoE-size arm (1x and 4x); FG3: a state-routed
# fine-grained arm (router on RMSNorm(s), renormalised); FG1 ablation: the OLMoE raw-gate form at 1x only
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tffn3072_eqw2'] = dict(
    _b, dotrec=dict(_b['dotrec'], t='mlp', t_ff=3072, t_hidden=1))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tffn3072_eqw24x'] = dict(
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tffn3072_eqw2'],
    steps=4 * SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tffn3072_eqw2']['steps'])
for _tag, _cfg in (('fgmoe16x384k4s', dict(e=16, top=4, hidden=384, route='s', renorm=True)),
                   ('fgmoe16x384k4noren', dict(e=16, top=4, hidden=384, route='e', renorm=False))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b, dotrec=dict(_b['dotrec'], t_smoe=dict(_cfg, kind='swiglu', where='both', dispatch='sorted', std2=True)))

# L239 (user, 14 Dec: "try MoE for the DOT sandwich"): sand_fixed (one shared sandwich T before core blocks 2..6, receiver
# codes, canonical order) with the standard sparse MoE in place of the sandwich T's linear W: 8 linear d x d experts,
# top-2 renormalised (Mixtral), router on the normalised state entering each boundary (route s), LB 0.01 + z-loss 1e-3,
# router AdamW wd 0, experts Muon. The control is sand_fixed itself, rerun with the current code (F1: codes on AdamW)
_sf = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_sand_fixed_eqw2']
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_sand_fixed_smoe8k2s_eqw2'] = dict(
    _sf, dotrec=dict(_sf['dotrec'], sand_smoe=dict(e=8, top=2, route='s')))
# L240 (user, 14 Dec: "DOT sandwich (1, 6, 1) but a T only every 2 blocks, MoE or plain"): the sandwich T before core
# blocks 3 and 5 only (2 boundaries per loop instead of 5), plain W or the L239 standard MoE
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_sand_fixed_ev2_eqw2'] = dict(
    _sf, dotrec=dict(_sf['dotrec'], sand_every=2))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_sand_fixed_ev2_smoe8k2s_eqw2'] = dict(
    _sf, dotrec=dict(_sf['dotrec'], sand_every=2, sand_smoe=dict(e=8, top=2, route='s')))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_sand_fixed_ev2_smoe8k2sbmm_eqw2'] = dict(  # bmm dispatch
    _sf, dotrec=dict(_sf['dotrec'], sand_every=2, sand_smoe=dict(e=8, top=2, route='s', dispatch='bmm')))

# User, 15 Dec ("equal time is only the code? optimise and see if the OLMoE-size MoE-T runs as fast"): the same MoE-T
# arms with the batched-matmul dispatch (SparseTMoE._dispatch_bmm: one bmm per projection for all experts; same
# function as 'sorted' up to matmul rounding) - speed measurement first (bench_step), no new training implied
for _t in ('fgmoe64x384k8', 'fgmoe16x384k4', 'fgmoe16x384k4s'):
    _src = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_t}_eqw2']
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_t}bmm_eqw2'] = dict(
        _src, dotrec=dict(_src['dotrec'], t_smoe=dict(_src['dotrec']['t_smoe'], dispatch='bmm')))
SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_msm8k2s_bbmm_eqw2'] = dict(
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_msm8k2s_b_eqw2'],
    dotrec=dict(SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_msm8k2s_b_eqw2']['dotrec'],
                t_smoe=dict(SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_msm8k2s_b_eqw2']['dotrec']['t_smoe'],
                            dispatch='bmm')))

# L242 (user, 15 Dec: "the failed jobs can be rerun"): the L235b 4x arms crashed at step ~215k of 291,840 - a seed has
# 786,432 + 786,432 + 5,307,397 = 6,880,261 training rows (E2 own + other + E2X), i.e. at most 215,008 steps of 32 rows
# without repeating data. Rerun at 2.9x eqw2 = 211,584 steps (6,770,688 rows, no repetition): base, the dense FFN T,
# the linear Mixtral MoE-T and the OLMoE-size MoE-T (bmm dispatch: the same function as sorted, faster)
for _src, _tag in (('eqw2', 'eqw2_29x'), ('tffn3072_eqw2', 'tffn3072_eqw2_29x'), ('msm8k2s_b_eqw2', 'msm8k2s_b_eqw2_29x'),
                   ('fgmoe64x384k8bmm_eqw2', 'fgmoe64x384k8bmm_eqw2_29x')):
    _s = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_src}']
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}'] = dict(_s, steps=_s['steps'] * 29 // 10)

# L243 (docs/DOT_TRANSLATORS_AND_CAPACITY_20261215.md; user, 15 Dec: "read it and try running it"; d768, seeds 4-6):
# Contribution 1 - why paired translators work: the four-way T_in x T_out comparison on one backbone (A identity /
# identity, B T_in only, C T_out only, D both = DOT), with the usual tilted random depth and with training fixed at
# r = 1 (depth_p1 = 1); the scalar exit skip control (T_out -> s + lambda e); Idea 3 - stop_gradient(e) into the
# exit / entrance / both anchors. All log the prelude gradient norm by depth (log_pgrad).
# Contribution 2 - placement of sparse capacity on a common wide backbone (six candidate sites dense SwiGLU 3072:
# T_in, T_out, the prelude / coda FFNs, the FFNs of core blocks 3 and 5; the other four core FFNs 2048): A all dense,
# B the two translators as 64 x 384 top-8 MoE routed from n(e) (cached once per forward), C the prelude and coda FFNs
# as that MoE, D the FFNs of core blocks 3 and 5 as that MoE (routed every pass), E the translators routed from the
# state; and Idea 4 - shared SwiGLU features for both translators (full 4608, or 2304 shared + 1536 private each;
# the independent control is tffn3072, all 14.16M projection parameters).
_b43 = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
_PG = dict(log_pgrad=True)
for _tag, _extra in (('xA', dict(tin_off=True, final_t=False)), ('xB', dict(final_t=False)), ('xC', dict(tin_off=True)),
                     ('xD', {}), ('xskip', dict(final_t=False, tout_skip=True)),
                     ('xA1', dict(tin_off=True, final_t=False, depth_p1=1.)), ('xB1', dict(final_t=False, depth_p1=1.)),
                     ('xC1', dict(tin_off=True, depth_p1=1.)), ('xD1', dict(depth_p1=1.)),
                     ('detout', dict(detach_out=True)), ('detin', dict(detach_in=True)),
                     ('detboth', dict(detach_in=True, detach_out=True))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b43, dotrec=dict(_b43['dotrec'], **_PG, **_extra))
# L249 (docs/DOT_PARCAE_CITERS_NOVELTY_20261217.md; user, 17 Dec: "read the Parcae citers - are we still unique?"):
# the closest prior exit re-injection, Chen et al. 2609.19107's boundary operator Norm(s) + alpha e, on the L243 backbone
# (same base, init and recipe as xD = DOT; alpha a learned scalar, initialised at 1): bo_out replaces T_out only;
# bo_all is their whole boundary design (pass 1 reads e, the same operator between passes and before the coda).
# Bai et al. 2611.34276's raw e + h_R is L243's xskip.
for _tag, _extra in (('bo_out', dict(final_t=False, bo=dict(where='out'))),
                     ('bo_all', dict(final_t=False, tin_off=True, bo=dict(where='all')))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b43, dotrec=dict(_b43['dotrec'], **_PG, **_extra))
# L250 (docs/DOT_PARCAE_CITERS_NOVELTY_20261217.md; user, 17 Dec: "do every test needed to compare with the other papers;
# implement or run their methods"), d768 1x on the L243 backbone:
#   a  Part II's truncation condition: Huginn's Poisson-log-normal depth with mean 5 (mean_recurrence 4), no r = 1 tilt,
#      gradients through the last 1 / 2 loops or all of them; DOT and Parcae (original, per-batch, the same draws)
#   b  Chen et al.'s recipe: always 2 loops, gradients through both (fixed_r); DOT vs their whole boundary design (alpha
#      fixed at their tuned 0.707) vs their operator at the exit only
#   c  Bai et al.'s information flow (loop_v3, dense) under their recipe (2 loops, full gradients) and under ours
#   d  Bai's layout question at a fixed 14 layer passes (2 loops) and equal parameters: (2, 5, 2) and (3, 4, 3) with the
#      FFN narrowed to the DOT (1, 6, 1) parameter count, their recipe
_P50 = f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
_R2 = dict(mean_recurrence=2, fixed_r=True, depth_p1=None)
_BO_ALL, _BO_OUT = dict(final_t=False, tin_off=True, bo=dict(where='all', alpha=.707)), dict(final_t=False, bo=dict(where='out', alpha=.707))
_BAI = dict(final_t=False, tin_off=True, bai=True)
for _tag, _extra in (('tr_m4b1', dict(mean_recurrence=4, backprop=1, depth_p1=None)),
                     ('tr_m4b2', dict(mean_recurrence=4, backprop=2, depth_p1=None)),
                     ('tr_m4full', dict(mean_recurrence=4, backprop=1, depth_p1=None, full_backprop=True)),
                     ('r2fix', dict(_R2)), ('bo_all_r2fix', dict(_R2, **_BO_ALL)), ('bo_out_r2fix', dict(_R2, **_BO_OUT)),
                     ('bai_r2fix', dict(_R2, **_BAI)), ('bai', dict(_BAI)),
                     ('l252_r2fix', dict(_R2, prelude_layers=2, core_layers=5, coda_layers=2)),
                     ('l343_r2fix', dict(_R2, prelude_layers=3, core_layers=4, coda_layers=3))):
    SPECS[f'{_P50}{_tag}_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, **_extra))
for _tag, _ff in (('l252_r2fix', 1706), ('l343_r2fix', 1432)):  # FFN narrowed to the DOT (1, 6, 1) count (57.82M):
    _s = SPECS[f'{_P50}{_tag}_eqw2']                              # 57.81M / 57.79M non-embedding parameters
    SPECS[f'{_P50}{_tag}_eqw2'] = dict(_s, config=dict(_s['config'], ff=_ff))
# L250h (user, 18 Dec: "was the truncation test also run for Chen and Bai?"): the same Part II condition (PLN depth with
# mean 5, no r = 1 tilt; gradients through the last loop or through all) for Chen's whole boundary design (alpha 0.707, as
# L250b) and Bai's information flow (as L250c); each penalty is read within its own batch
for _m, _mx in (('bo_all', _BO_ALL), ('bai', _BAI)):
    for _tag, _extra in (('tr_m4b1', dict(mean_recurrence=4, backprop=1, depth_p1=None)),
                         ('tr_m4full', dict(mean_recurrence=4, backprop=1, depth_p1=None, full_backprop=True))):
        SPECS[f'{_P50}{_m}_{_tag}_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, **_mx, **_extra))
# L250i (user, 18 Dec: "why not compare (1, 6, 1) with (2, 4, 2) at the same FFN width?"): DOT (2, 4, 2) on the
# current recipe (same 8 blocks, FFN 2048, parameters, and 8 block applications at r = 1); (1, 6, 1) runs 14 at r = 2
# versus 12. Earlier comparisons (L106 / L116 / L118) used older recipes.
SPECS[f'{_P50}l242_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, prelude_layers=2, core_layers=4, coda_layers=2))
# L251 (docs/DOT_PRELUDE_KEYED_ATTENTION_20261218.md; user, 18 Dec; Phase 1 probe: GO): prelude-keyed dual-address
# attention on the DOT recipe - a key anchor W_Ke RMSNorm(e) (2 anchor heads, each serving 3 attention heads) added
# through a zero-init per-head gate to W_K x before k_norm / RoPE in core1, core3, core5 and the coda; the value-only
# control (as value residual) and both
for _tag, _kind in (('anck', 'k'), ('ancv', 'v'), ('anckv', 'kv')):
    SPECS[f'{_P50}{_tag}_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, anc_attn=dict(kind=_kind, ha=2)))
# L252 (docs/DOT_TRANSLATORS_AND_TRUNCATED_BACKPROP_20261218.md, user 18 Dec): does the exit translator's gradient path
# explain why DOT tolerates truncation? A 2 x 2 on the L250a condition (PLN depth with mean 5): backward window last pass
# (A, C) or all (B, D), exit input intact (A, B) or stop_gradient(e) before the exit's input norm (C, D); seeds 4-6 in one
# batch (A / B rerun next to C / D). Extra penalty = (C - D) - (A - B).
for _tag, _extra in (('tr_m4b1_detout', dict(mean_recurrence=4, backprop=1, depth_p1=None, detach_out=True)),
                     ('tr_m4full_detout', dict(mean_recurrence=4, backprop=1, depth_p1=None, full_backprop=True,
                                               detach_out=True))):
    SPECS[f'{_P50}{_tag}_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, **_extra))
# L253 (docs/DOT_TRANSLATORS_AND_TRUNCATED_BACKPROP_20261218.md section 3, after L252 passed on 3/3 seeds): (a) the
# entrance path - stop_gradient(e) into T_in's anchor, with the last-pass / full windows; (b) a two-pass window with and
# without the exit path; (c) the exit without its learned matrix (L250f normc: RMSNorm_out(s + RMSNorm_e(e)), T_out with
# W = I) with the last-pass / full windows. Seeds 4-6 in one batch with the references A = tr_m4b1, B = tr_m4full and
# D = tr_m4full_detout rerun beside them.
_TR = dict(mean_recurrence=4, depth_p1=None)
for _tag, _extra in (('tr_m4b1_detin', dict(_TR, backprop=1, detach_in=True)),
                     ('tr_m4full_detin', dict(_TR, backprop=1, full_backprop=True, detach_in=True)),
                     ('tr_m4b2_detout', dict(_TR, backprop=2, detach_out=True)),
                     ('tr_m4b1_normc', dict(_TR, backprop=1, final_t=False, tout_alt='normc')),
                     ('tr_m4full_normc', dict(_TR, backprop=1, full_backprop=True, final_t=False, tout_alt='normc'))):
    SPECS[f'{_P50}{_tag}_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, **_extra))
# Depth-symmetry LM arm (user, 19 Dec: mean training depth 3 next to the shallow recipe's 1.5 and tr_m4b1's 5): the
# Poisson-lognormal sampler with mean 3 (mean_recurrence 2), no r1 tilt, last-pass backprop; for NLL and downstream at
# 1-32 loops beside eqw2 and tr_m4b1 of the same batch.
SPECS[f'{_P50}tr_m2b1_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, mean_recurrence=2, backprop=1, depth_p1=None))
# Depth-schedule LM arm (19 Dec, fact test section 7.31: half one pass / half five passes recalled ~99% at every depth):
# depth_mix ((.5, 1), (.5, 5)) with last-pass backprop, mean depth 3 like tr_m2b1.
SPECS[f'{_P50}tr_mix15b1_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, mean_recurrence=3, backprop=1, depth_p1=None,
                                                         depth_mix=((.5, 1), (.5, 5))))
# L255 (user, 19 Dec: "find the optimal one-pass share or mean training depth"): depth_mix ((p, 1), (1 - p, D)) with
# last-pass backprop at EQUAL TRAINING TIME with eqw2 (4,793 s on the B200 for 72,960 steps). Steps come from the L254
# time fit t = 3,767 s + 702 s x mean depth (residuals under 45 s), rounded to 128. One-pass share p = 0.3 ... 0.7 at
# D = 5, and the deep depth D = 3 / 9 at p = 0.5. mean_recurrence only sets the native evaluation depth here.
_L255 = ((.3, 5, 54400), (.4, 5, 56832), (.5, 5, 59520), (.6, 5, 62464), (.7, 5, 65792), (.5, 3, 67584), (.5, 9, 48000))
for _p, _d, _st in _L255:
    SPECS[f'{_P50}sch_p{round(_p * 100)}d{_d}_eqt'] = dict(
        _b43, steps=_st, dotrec=dict(_b43['dotrec'], **_PG, mean_recurrence=max(1, round(_p + (1 - _p) * _d)), backprop=1,
                                     depth_p1=None, depth_mix=((_p, 1), (round(1 - _p, 2), _d))))
# L256 (user, 20 Dec: "a looped model whose extra loops do not help is pointless"): every DOT variant stops improving
# after about 4 loops, even trained at 9 loops (L255 p50d9) or with full backprop (L253 tr_m4full). Does Huginn's design
# keep improving past 4 loops under the SAME depth sampler (Poisson-lognormal, mean 5) and the same last-pass backprop?
# Huginn (2, 4, 2) exactly as the L197b equal-time baseline (64,000 steps, its blocks, adapter, random s0, ELLISAdam,
# trapezoid, LR x2.8), only mean_recurrence 1 -> 4; compared with tr_m4b1 of the same batch on the 4 -> 16 loop gain.
SPECS['huginn_p2c4c2_m4b1_lr28_eqw3'] = dict(SPECS['huginn_p2c4c2_r1_lr28_eqw3'],
                                             full=dict(SPECS['huginn_p2c4c2_r1_lr28_eqw3']['full'], mean_recurrence=4, backprop=1))

# L257 (docs/DOT_DIRECT_SHORTCUTS_20261220.md variant A; user, 20 Dec: "train deep like Huginn while the low loops stay
# good"): tr_m4b1 (Poisson-lognormal depth, mean 5, last-pass backprop) plus direct shortcuts - at total depth >= 3 the
# outputs of core block 2 in pass 1 and core block 5 in pass 2 keep their own graph and 0.1 x their mean is added to the
# detached state entering the final pass (training and evaluation), so the final loss also trains those early uses.
SPECS[f'{_P50}tr_m4b1_sc_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, mean_recurrence=4, depth_p1=None, backprop=1,
                                                         shortcut=dict(taps=((1, 2), (2, 5)), alpha=.1, min_depth=3)))
# L258 (user, 20 Dec: "run the original Huginn"): Huginn (2, 4, 2) as the L197b baseline but with the published
# depth recipe - mean recurrence 32 (Poisson-lognormal, mean 33 passes), gradients through the last 8 passes. Local A100
# timing at batch 32: 1.272 s per step versus 0.258 s for mean recurrence 1 (x4.93; the same ratio for mean 5 predicted
# L256's B200 time within 1%). Equal steps (64,000; about 6.6 h on the B200) and equal time with the r = 1 baseline
# (64,000 / 4.93 -> 12,928 steps); peak memory 31.4 GB at batch 32.
_HR1 = SPECS['huginn_p2c4c2_r1_lr28_eqw3']
SPECS['huginn_p2c4c2_r32b8_lr28_eqs'] = dict(_HR1, full=dict(_HR1['full'], mean_recurrence=32, backprop=8))
SPECS['huginn_p2c4c2_r32b8_lr28_eqt'] = dict(SPECS['huginn_p2c4c2_r32b8_lr28_eqs'], steps=12928)
# L258 main arm (user, 20 Dec: "run DOT with the original Huginn depth"): DOT (1, 6, 1) eqw2 with Huginn's published depth
# recipe - Poisson-lognormal mean recurrence 32 (mean 33 passes), gradients through the last 8 passes, no r = 1 tilt;
# same 72,960 steps as eqw2. Local A100 at batch 16: 0.939 s per step versus 0.186 s for mean 5 (x5.05; about 10 h on
# the B200) and about 7.5x eqw2; peak memory 26 GB at batch 16 (about 52 GB at 32).
SPECS[f'{_P50}tr_r32b8_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, mean_recurrence=32, backprop=8, depth_p1=None))
# L260 candidate (prepared 21 Dec; launched only if L258 shows DOT at Huginn depth improving past 4 loops): the same
# Huginn-depth recipe with DOT's one-loop step tilt (21 Dec local diagnosis: at equal time 25% one-loop steps beat plain
# deep training at every depth). Equal time with tr_r32b8 from local A100 step times by depth (batch 16: 0.124 s at
# depth 1, 0.930 s mean for the depth-33 sampler): x0.783 -> 93,184 steps at p1 0.25; x0.567 -> 128,768 at p1 0.5.
for _p, _st in ((.25, 93184), (.5, 128768)):
    SPECS[f'{_P50}tr_r32b8_p1q{round(_p * 100)}_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=_st, dotrec=dict(
        SPECS[f'{_P50}tr_r32b8_eqw2']['dotrec'], depth_p1=_p))
# L263 (22 Dec, after L260: 0% -> 25% -> 50% one-loop steps kept improving r1 with deep loops unchanged): 75% one-loop
# steps (mean depth 9.0). Equal time from the B200 step times of L260 (plain 72,960 steps in 35,750 s -> 0.490 s per deep
# step; 50%: 128,768 in 37,030 s -> 0.0851 s per one-loop step): 0.75 x 0.0851 + 0.25 x 0.490 = 0.1863 s -> 191,872 steps.
SPECS[f'{_P50}tr_r32b8_p1q75_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=191872, dotrec=dict(
    SPECS[f'{_P50}tr_r32b8_eqw2']['dotrec'], depth_p1=.75))
# L275 (user, 23 Dec: "idea 2 is worth more - tilt only at the end, 10-15%, maybe only in the LR anneal"; "and a 5-10%
# one-loop tilt instead of 25 / 50%"): the plain Huginn-depth recipe with the one-loop step tilt (a) only in the last 12.5%
# of the steps (inside Parcae's 50% linear cool-down, LR below 25% of peak), half or all of those steps at one loop, and
# (b) through the whole run at 5% / 10%. Equal time from the B200 step times of L260 (0.490 s per deep step, 0.0851 s per
# one-loop step): N = 35,750 s / (0.490 - 0.4049 x share), rounded down to a multiple of 64.
for _t, _st, _p, _fr in (('lt125h', 76928, .5, .875), ('lt125f', 81344, 1., .875), ('p1q5', 76096, .05, 0.),
                         ('p1q10', 79488, .1, 0.)):
    SPECS[f'{_P50}tr_r32b8_{_t}_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=_st, dotrec=dict(
        SPECS[f'{_P50}tr_r32b8_eqw2']['dotrec'], depth_p1=_p, **({'depth_p1_from': _fr} if _fr else {})))
# L277 (user, 23 Dec: "sct / tinc but with weight 0.1 when combined with T_out, only in the last phase, only 10-20% of the
# steps"): the plain Huginn-depth recipe; the readout branch is off for the first 87.5% of the steps (the same window as
# L275) and on, scaled by 0.1, for the last 12.5% and at evaluation. sct keeps loop 1's own graph while on (+4% per
# step on the A100) -> 72,960 / (1 + 0.04 x 0.125) = 72,576 steps; tinc costs as plain -> 72,960.
SPECS[f'{_P50}tr_r32b8_sctL_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=72576, dotrec=dict(
    SPECS[f'{_P50}tr_r32b8_eqw2']['dotrec'], tout_tap=dict(alpha=.1, min_depth=2, grad=True, **{'from': .875})))
SPECS[f'{_P50}tr_r32b8_tincL_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=72960, dotrec=dict(
    SPECS[f'{_P50}tr_r32b8_eqw2']['dotrec'], tin_coda=True, tin_coda_scale=.1, tin_coda_from=.875))
# L278 (23 Dec, after L275: 5% one-loop steps already cut the 8 -> 32 gain from 0.023 to 0.0035 - find the knee): the
# whole-run one-loop tilt at 1% / 2%; equal time as L275 (N = 35,750 s / (0.490 - 0.4049 p)).
for _p, _st in ((.01, 73536), (.02, 74176)):
    SPECS[f'{_P50}tr_r32b8_p1q{round(_p * 100)}_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=_st, dotrec=dict(
        SPECS[f'{_P50}tr_r32b8_eqw2']['dotrec'], depth_p1=_p))
# L279 (user, 24 Dec: "the lowered-weight sct / tinc must run the full training"; "the 12.5% idea must be tested on its
# own, not merged with the lowered weight"; "for the late tilt try only 5%"): each change on its own, plain Huginn-depth
# recipe, 4x equal time.
_R32D = SPECS[f'{_P50}tr_r32b8_eqw2']['dotrec']
SPECS[f'{_P50}tr_r32b8_sct01_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=70144, dotrec=dict(  # alpha 0.1, whole run
    _R32D, tout_tap=dict(alpha=.1, min_depth=2, grad=True)))
SPECS[f'{_P50}tr_r32b8_tinc01_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=72960, dotrec=dict(  # scale 0.1, whole run
    _R32D, tin_coda=True, tin_coda_scale=.1))
SPECS[f'{_P50}tr_r32b8_sctW_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=72576, dotrec=dict(  # alpha 1, last 12.5%
    _R32D, tout_tap=dict(alpha=1., min_depth=2, grad=True, **{'from': .875})))
SPECS[f'{_P50}tr_r32b8_tincW_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=72960, dotrec=dict(  # scale 1, last 12.5%
    _R32D, tin_coda=True, tin_coda_from=.875))
SPECS[f'{_P50}tr_r32b8_lt125q5_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=73280, dotrec=dict(  # 5% one-loop, last 12.5%
    _R32D, depth_p1=.05, depth_p1_from=.875))
# L280 (24 Dec, after L278: 8 -> 32 gain 0.0227 / 0.013 / 0.0083 / 0.0035 at 0 / 1 / 2 / 5% one-loop steps, r1 6.19 /
# 4.12 / 3.95 / 3.78): the knee - 0.5% one-loop steps through the whole run; equal time as L275.
SPECS[f'{_P50}tr_r32b8_p1q05_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=73216, dotrec=dict(_R32D, depth_p1=.005))
# L281 (idea A): the 5% one-loop tilt, but a one-loop step does not train the loop map (core blocks + T_in); same steps
# as p1q5 (the frozen step is slightly cheaper, ignored).
SPECS[f'{_P50}tr_r32b8_p1q5fz_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_p1q5_eqt'], dotrec=dict(
    SPECS[f'{_P50}tr_r32b8_p1q5_eqt']['dotrec'], p1_freeze_loop=True))
# L281 on the best base (user, 24 Dec: "the 1% tilt is already better but still needs improving"): 1% with the loop map
# frozen on one-loop steps; same steps as p1q1.
SPECS[f'{_P50}tr_r32b8_p1q1fz_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_p1q1_eqt'], dotrec=dict(
    SPECS[f'{_P50}tr_r32b8_p1q1_eqt']['dotrec'], p1_freeze_loop=True))
# L282 (idea B): the 5% one-loop tilt only in the first half of the steps, then plain deep training; 2.5% overall ->
# N = 35,750 / (0.490 - 0.4049 x 0.025) = 74,486 -> 74,432.
SPECS[f'{_P50}tr_r32b8_p1q5e50_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=74432, dotrec=dict(
    _R32D, depth_p1=.05, depth_p1_until=.5))
# L283 (24 Dec; user: "a fancy method, with math, novel, that works"): the depth-orthogonal one-loop update - on a one-loop
# step the gradient is projected, tensor by tensor, off the same batch's gradients at depths 8 and 32 (first-order
# neutral for L_8, L_32 and their gap). A one-loop step then costs a depth-8 and a depth-32 gradient too: estimated
# 0.0851 + 0.25 + 0.46 = 0.80 s -> 1%: N = 35,750 / (0.99 x 0.490 + 0.01 x 0.80) = 72,500 -> 72,448;
# 5%: 35,750 / (0.95 x 0.490 + 0.05 x 0.80) = 70,722 -> 70,656 (the measured times are checked after the run).
SPECS[f'{_P50}tr_r32b8_p1q1pj_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=72448, dotrec=dict(
    _R32D, depth_p1=.01, p1_project=(8, 32)))
SPECS[f'{_P50}tr_r32b8_p1q5pj_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=70656, dotrec=dict(
    _R32D, depth_p1=.05, p1_project=(8, 32)))
# L264 (22 Dec, prior check: ELR 2610.12582 and Dory 2611.03998 mix loop counts within each update, with forced
# one-loop replicas): the within-update form at the same 50% one-loop share as tr_r32b8_p1q50_eqt - every step, half
# the rows at depth 1 and half at the sampled Huginn depth (L259 pack, rows weighted equally). Local A100, batch 16,
# depth 33, backprop 8: 0.369 s vs 0.6165 s for plain (x0.5985); scaled by L260's B200 / A100 gap for the step-level
# 50% tilt (0.5869 / 0.5666) -> x0.620 -> 117,632 steps for equal time with plain tr_r32b8 (72,960).
SPECS[f'{_P50}tr_r32b8_pk50_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=117632, dotrec=dict(
    SPECS[f'{_P50}tr_r32b8_eqw2']['dotrec'], pack_r1=.5, pack_w='rows'))
# L261 (user, 21 Dec: "the one-sequence-two-depths idea was only tried at mean 5 - may help more at r32?"): the fused
# one-loop branch (aux_r1_fused 0.5, every row, one forward) on the Huginn-depth recipe. At depth 33 its extra cost is
# +9.2% per step (A100, batch 16: 1.017 vs 0.931 s) instead of +37% at mean 5 -> equal time with tr_r32b8: 66,816 steps.
SPECS[f'{_P50}tr_r32b8_fx1_eqt'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=66816, dotrec=dict(
    SPECS[f'{_P50}tr_r32b8_eqw2']['dotrec'], aux_r1_fused=.5))
# L261s (user, 21 Dec: "quick screen at 1x or 2x"; "what if every depth gets the same number of steps?"): a 1x screen
# (plain tr_r32b8 1x = 18,240 steps, ~2.5 h on the B200) of the Huginn-depth variants at equal time, backprop 8. Equal
# time from local A100 step times by depth (batch 16: depth 1 0.124 s, 8 0.493 s, 16 0.633 s, 33 0.931 s; mean 0.930 s
# for the depth-33 sampler). Equal steps per depth on a log scale {1, 2, 4, 8, 16, 32} (mean 10.5, 1/6 at one loop,
# x0.470 -> 38,784 steps) and on a linear scale 1..32 (mean 16.5, 3% at one loop, x0.657 -> 27,776 steps).
_R32 = SPECS[f'{_P50}tr_r32b8_eqw2']
SPECS[f'{_P50}s1x_r32'] = dict(_R32, steps=18240)
SPECS[f'{_P50}s1x_r32_p1q25'] = dict(SPECS[f'{_P50}tr_r32b8_p1q25_eqt'], steps=23296)
SPECS[f'{_P50}s1x_r32_p1q50'] = dict(SPECS[f'{_P50}tr_r32b8_p1q50_eqt'], steps=32192)
SPECS[f'{_P50}s1x_r32_fx1'] = dict(SPECS[f'{_P50}tr_r32b8_fx1_eqt'], steps=16704)
SPECS[f'{_P50}s1x_loguni32'] = dict(_R32, steps=38784, dotrec=dict(_R32['dotrec'], mean_recurrence=10, depth_p1=None,
                                    depth_mix=tuple((1 / 6, d) for d in (1, 2, 4, 8, 16, 32))))
SPECS[f'{_P50}s1x_linuni32'] = dict(_R32, steps=27776, dotrec=dict(_R32['dotrec'], mean_recurrence=16, depth_p1=None,
                                    depth_mix=tuple((1 / 32, d) for d in range(1, 33))))
SPECS[f'{_P50}s1x_eqw2'] = dict(SPECS[f'{_P50}eqw2'], steps=18240)
# L265 (22 Dec, after L261s s4: log-uniform depths beat the 50% tilt at 2-32 loops at 1x, r1 slightly worse): the same
# log-uniform mixture at 4x, equal time with plain tr_r32b8 from the B200 1x step times (log-uniform 38,784 steps in
# 8,760 s, plain 18,240 in 8,913 s -> x0.4622 per step) -> 35,750 s / (0.4622 x 0.490 s) = 157,824 steps.
SPECS[f'{_P50}tr_r32b8_loguni_eqt'] = dict(SPECS[f'{_P50}s1x_loguni32'], steps=157824)
# L266 (22 Dec, after L262 / L262b: tinc and sct passed on the plain r32 recipe): stacked on the 50% one-loop tilt at
# 1x (control s1x_r32_p1q50 of L261s, 32,192 steps). sct costs +4% on deep steps only (a one-loop exit adds nothing):
# 0.852 of the tilt's step time is deep -> +3.4% -> 31,104 steps; tinc +0.5% -> equal steps.
_Q50 = SPECS[f'{_P50}s1x_r32_p1q50']
SPECS[f'{_P50}s1x_q50_sct'] = dict(_Q50, steps=31104, dotrec=dict(_Q50['dotrec'], tout_tap=dict(alpha=1., min_depth=2,
                                                                                               grad=True)))
SPECS[f'{_P50}s1x_q50_tinc'] = dict(_Q50, dotrec=dict(_Q50['dotrec'], tin_coda=True))
# L262 (user, 21 Dec): at the Huginn-depth recipe, 1x screen with the same budget as s1x_r32 (equal time; local A100,
# batch 16, depth 33, backprop 8: plain 0.930 s, shortcut with tap gradient 0.945 s (+1.6% -> 17,920 steps), shortcut
# detached 0.934 s, T_in -> coda 0.936 s, no T_out 0.935 s (< 1%: 18,240 steps)).
#  scg / scd: "pass the low loops' outputs into the last loop - no backward into them, or backward only through the added
#    branch": L257's taps (pass 1 block 2, pass 2 block 5; mean added before the final pass, alpha 1, depth >= 3) with
#    keep_s (the 8-pass backprop window stays intact) and the tap gradient on (scg) or off (scd).
#  tinc: "also feed the T_in output to the coda": coda input T_out(s, e) + g * T_in output of the final pass (g zero-init).
#  notout: "have we tried dropping T_out?" (only on the shallow recipe: +0.017 / +0.020 at r = 1 / 2): at Huginn depth.
_SC262 = dict(taps=((1, 2), (2, 5)), alpha=1., min_depth=3, keep_s=True)
SPECS[f'{_P50}s1x_r32_scg'] = dict(_R32, steps=17920, dotrec=dict(_R32['dotrec'], shortcut=dict(_SC262, tap_grad=True)))
SPECS[f'{_P50}s1x_r32_scd'] = dict(_R32, steps=18240, dotrec=dict(_R32['dotrec'], shortcut=dict(_SC262, tap_grad=False)))
SPECS[f'{_P50}s1x_r32_tinc'] = dict(_R32, steps=18240, dotrec=dict(_R32['dotrec'], tin_coda=True))
SPECS[f'{_P50}s1x_r32_notout'] = dict(_R32, steps=18240, dotrec=dict(_R32['dotrec'], final_t=False))
# L262b (user, 21 Dec: "into T_out or into the last loop's input?"): the loop-1 state added (alpha 1) to the state T_out
# reads at every exit depth >= 2, the gradient reaching loop 1 only through this branch (T_out and the coda see a one-loop
# state in every deep step). A100 0.970 s vs 0.9325 s per step (+4.0%) -> 17,536 steps for equal time with s1x_r32.
SPECS[f'{_P50}s1x_r32_sct'] = dict(_R32, steps=17536, dotrec=dict(_R32['dotrec'],
                                                                  tout_tap=dict(alpha=1., min_depth=2, grad=True)))
# L262c (user, 21 Dec: "or every loop adds a weighted mix of the earlier loops' outputs before T_in; or the last loop
# attends to the hidden states of the first loops"): (traj) L226's trajectory readout - every token and head group attends
# over (anchor, s_1, ..., s_R) at T_out, so the readout reads the early loops' states with learned weights (at r = 1 it
# is the base T_out exactly); (s1e) g x the loop-1 state added before every later loop's T_in, g a learned scalar
# (zero-init), loop 1 with its own graph. A100 batch 16 depth 33: 0.974 / 0.977 s vs 0.935 s (+4.3-4.6%) -> 17,472 steps.
SPECS[f'{_P50}s1x_r32_traj'] = dict(_R32, steps=17472, dotrec=dict(_R32['dotrec'], traj_out=True))
SPECS[f'{_P50}s1x_r32_s1e'] = dict(_R32, steps=17472, dotrec=dict(_R32['dotrec'], s1_every=True))
# L262d (22 Dec: s1x_r32_traj OOMed at the long tail of Huginn's depth sampler, both seeds near the end; user's wording:
# "the last loop attends to the hidden states of the first few loops"): attention over (anchor, s_1..s_4, s_R) only.
# A100 batch 16 depth 33: 0.941 s vs 0.932 s (+0.9%), peak 28.7 GB -> equal steps with s1x_r32.
SPECS[f'{_P50}s1x_r32_traj4'] = dict(SPECS[f'{_P50}s1x_r32_traj'], steps=18240, dotrec=dict(
    SPECS[f'{_P50}s1x_r32_traj']['dotrec'], traj_keep=4))
# L267 (22 Dec; THE GOAL: r1 good AND the 8 -> 32 gain kept, on the plain deep recipe). fx1r: the fused one-loop loss
# (as s1x_r32_fx1, which fixed r1 but went flat after 8 loops) with a separate depth-1 T_out (tout_r1) - hypothesis: the
# flat curve came from forcing the shared T_out to read 1-loop states. sctinc: sct + tinc together (both kept the deep
# gain on their own). Equal time: fx1r as fx1 (16,704; the extra translator runs on half the rows, < 1%); sctinc: sct's
# +4% and tinc's +0.6% -> 17,408 steps.
SPECS[f'{_P50}s1x_r32_fx1r'] = dict(SPECS[f'{_P50}s1x_r32_fx1'], dotrec=dict(SPECS[f'{_P50}s1x_r32_fx1']['dotrec'],
                                                                              tout_r1=True))
SPECS[f'{_P50}s1x_r32_sctinc'] = dict(_R32, steps=17408, dotrec=dict(_R32['dotrec'], tin_coda=True,
                                                                     tout_tap=dict(alpha=1., min_depth=2, grad=True)))
# L268 (user, 22 Dec: "run sct or tinc at 4x if needed"): the two readout fixes that kept the 8 -> 32 gain at 1x, at 4x on
# the plain Huginn-depth recipe, equal time with tr_r32b8_eqw2 (72,960 steps): sct +4% per step -> 70,144; tinc +0.6%
# (< 1%) -> 72,960.
SPECS[f'{_P50}tr_r32b8_sct_eqt'] = dict(_R32, steps=70144, dotrec=dict(_R32['dotrec'], tout_tap=dict(alpha=1., min_depth=2,
                                                                                                    grad=True)))
SPECS[f'{_P50}tr_r32b8_tinc_eqt'] = dict(_R32, steps=72960, dotrec=dict(_R32['dotrec'], tin_coda=True))
# L270 (user, 22 Dec): three readout variants on the plain Huginn-depth recipe at 1x (equal time with s1x_r32):
#  tinc1 - tinc switched off at exit depth 1 ("khi R = 1 thì tắt hiệu ứng này đi"); 18,240 steps.
#  tinT  - the final pass's T_in output added inside T_out like sct: T_out(s_R + u_R, e), alpha 1, depth >= 2; 18,240.
#  sctg  - the loop-1 state added after T_out like tinc: T_out(s_R, e) + g * s_1, g per channel, zero-init, every depth,
#          loop 1 with its own graph (sct's +4%) -> 17,536 steps.
SPECS[f'{_P50}s1x_r32_tinc1'] = dict(_R32, steps=18240, dotrec=dict(_R32['dotrec'], tin_coda=True, tin_coda_min_depth=2))
SPECS[f'{_P50}s1x_r32_tinT'] = dict(_R32, steps=18240, dotrec=dict(_R32['dotrec'], tin_tap=dict(alpha=1., min_depth=2)))
SPECS[f'{_P50}s1x_r32_sctg'] = dict(_R32, steps=17536, dotrec=dict(_R32['dotrec'], s1_gate=True))
# L271 (22 Dec, after reading ELR 2610.12582 in full): ELR's adaptive-delta state update on the plain Huginn-depth recipe,
# 1x, equal time with s1x_r32 (steps set from the measured step time)
SPECS[f'{_P50}s1x_r32_elrd'] = dict(_R32, steps=17792, dotrec=dict(_R32['dotrec'], elr_delta=True))
# L274 (23 Dec, mechanism of sct): the same loop-1 tap into T_out, but detached - loop 1 gets no gradient from the tap,
# so only the readout learns to read s_1 (forward path); costs as plain r32 on the A100 (0.936 / 0.941 s vs 0.931 / 0.938)
SPECS[f'{_P50}s1x_r32_sctd'] = dict(_R32, steps=18240, dotrec=dict(_R32['dotrec'],
                                                                   tout_tap=dict(alpha=1., min_depth=2, grad=False)))
# L269 (22 Dec; the goal: low loops good AND the 8 -> 32 gain kept). Training at depth 1 through shared parts made every
# model flat after ~8 loops. Which part carries the conflict? (fx1ri) the fused one-loop loss with a separate depth-1
# T_out whose loss reaches only the readout (r1_iso: the loop-1 state and e detached for that branch) - the core learns
# from deep exits only; (q50_bud) the 50% tilt with ELR-style budget conditioning (offsets on the T_in / T_out anchors
# per bucket of the total depth); (q50_r1t) the 50% tilt with a separate depth-1 T_out. Equal time: fx1ri as fx1
# (16,704); the tilt arms as s1x_r32_p1q50 (32,192; < 1% extra).
SPECS[f'{_P50}s1x_r32_fx1ri'] = dict(SPECS[f'{_P50}s1x_r32_fx1r'], dotrec=dict(SPECS[f'{_P50}s1x_r32_fx1r']['dotrec'],
                                                                                r1_iso=True))
SPECS[f'{_P50}s1x_q50_bud'] = dict(SPECS[f'{_P50}s1x_r32_p1q50'], dotrec=dict(SPECS[f'{_P50}s1x_r32_p1q50']['dotrec'],
                                                                               budget_cond=True))
SPECS[f'{_P50}s1x_q50_r1t'] = dict(SPECS[f'{_P50}s1x_r32_p1q50'], dotrec=dict(SPECS[f'{_P50}s1x_r32_p1q50']['dotrec'],
                                                                               tout_r1=True))
# L258b (user, 20 Dec: "the shortcut / multi-loss ideas are all for deep training"; L257: the shortcut did not keep the
# low loops, the two-pass window was the cheap win): the deep recipe with the two-pass window (tr_m4b2) plus a direct
# loss at one loop on a quarter of the rows (depth_aux_r1 0.5, depth_aux_rows 0.25) - every deep step also trains the
# one-loop prediction. EQUAL TIME with tr_m4b2: local A100, real sampler, 40 steps: x1.138 per step -> 64,128 steps.
SPECS[f'{_P50}tr_m4b2_ex1q_eqw2'] = dict(_b43, steps=64128, dotrec=dict(_b43['dotrec'], **_PG, mean_recurrence=4, backprop=2, depth_p1=None,
                                                           depth_aux_r1=.5, depth_aux_rows=.25))
# L258c (user, 20 Dec: "raise alpha and see"): the L257 shortcut with alpha 1.0 instead of 0.1 (each tapped block gets half
# the gradient entering the final pass instead of 5%; T_in normalises the merged state)
SPECS[f'{_P50}tr_m4b1_sc10_eqw2'] = dict(SPECS[f'{_P50}tr_m4b1_sc_eqw2'], dotrec=dict(
    SPECS[f'{_P50}tr_m4b1_sc_eqw2']['dotrec'], shortcut=dict(SPECS[f'{_P50}tr_m4b1_sc_eqw2']['dotrec']['shortcut'], alpha=1.)))
# Knowledge placement pilot (docs/DOT_KNOWLEDGE_PLACEMENT_20261218.md, user 18 Dec): the DOT recipe (eqw2: (1,6,1),
# L258d (user, 20 Dec: "if truncated backprop trains longer, does it match the two-pass window at both shallow and deep
# loops?"): tr_m4b1 given tr_m4b2's training time - B200 L253 / L257: 8,425 s vs 7,280 s per 72,960 steps (x1.157) ->
# 84,480 steps; compared with tr_m4b2 of the same batch at every depth
SPECS[f'{_P50}tr_m4b1_eqtb2'] = dict(SPECS[f'{_P50}tr_m4b1_eqw2'], steps=84480)
# L259 (docs/DOT_TRAINING_AT_TWO_DEPTHS_20261220.md idea 1; user, 21 Dec): the same objective as L258b (half the weight on
# depth 1, half on the sampled depth) by splitting each deep step's batch - 8 of 32 rows at depth 1, 24 at the sampled
# depth, one shared final pass - instead of re-running 8 rows. Steps (equal time with tr_m4b2) set after the GPU timing.
SPECS[f'{_P50}tr_m4b2_pk_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, mean_recurrence=4, backprop=2, depth_p1=None,
                                                         pack_r1=.25))
SPECS[f'{_P50}tr_m4b2_pk_eqw2']['steps'] = 80512  # equal time with tr_m4b2: local A100, batch 32, 40 steps: x0.907
# L258b diagnosis (21 Dec, local A100 only): the quarter-row one-loop loss ran worse than plain deep training all along.
# Same 4,096-step schedule for four arms: plain, quarter-row loss (L258b), full-row loss (L158 2b style), packed split.
for _tag, _src, _extra in (('b2', 'tr_m4b2', {}), ('ex1q', 'tr_m4b2_ex1q', {}),
                           ('ex1f', 'tr_m4b2_ex1q', dict(depth_aux_rows=1.)), ('pk', 'tr_m4b2_pk', {})):
    SPECS[f'{_P50}diag258_{_tag}_s4k'] = dict(SPECS[f'{_P50}{_src}_eqw2'], steps=4096,
                                             dotrec=dict(SPECS[f'{_P50}{_src}_eqw2']['dotrec'], **_extra))
# L258b diagnosis, round 2 (21 Dec): the 8-row one-loop gradient is twice the 32-row one (mostly noise) and dominates the
# update at weight 0.5. Equal LOCAL training time with diag258_b2 (1,664 s for 4,096 steps): full-row loss (2,444 s ->
# 2,784 steps), 8 rows at weight 0.2 (about 1,862 s -> 3,660 steps), packed split with equal per-row weight (1,500 s ->
# 4,544 steps).
SPECS[f'{_P50}diag258_ex1f_eqt'] = dict(SPECS[f'{_P50}diag258_ex1f_s4k'], steps=2784)
SPECS[f'{_P50}diag258_ex1qw2_eqt'] = dict(SPECS[f'{_P50}diag258_ex1q_s4k'], steps=3660,
                                         dotrec=dict(SPECS[f'{_P50}diag258_ex1q_s4k']['dotrec'], depth_aux_r1=.2))
SPECS[f'{_P50}diag258_pkrows_eqt'] = dict(SPECS[f'{_P50}diag258_pk_s4k'], steps=4544,
                                         dotrec=dict(SPECS[f'{_P50}diag258_pk_s4k']['dotrec'], pack_w='rows'))
# the step-level control: 25% of the steps at depth 1 (the r = 1 tilt) on the same deep recipe, equal local time
# (0.25 x 0.2 s + 0.75 x 0.405 s per step -> x0.873 -> 4,690 steps; checked against train_seconds)
SPECS[f'{_P50}diag258_t25_eqt'] = dict(SPECS[f'{_P50}diag258_b2_s4k'], steps=4690,
                                      dotrec=dict(SPECS[f'{_P50}diag258_b2_s4k']['dotrec'], depth_p1=.25))
# L258e (user, 21 Dec: "run once and reuse the result for a low-loop branch"; L258b rerun done right): the one-loop loss on
# EVERY row from the same forward (loop 1 once, one stacked readout), weight 0.5, on the two-pass deep recipe
SPECS[f'{_P50}tr_m4b2_fx1_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, mean_recurrence=4, backprop=2, depth_p1=None,
                                                          aux_r1_fused=.5))
SPECS[f'{_P50}diag258_fx1_s4k'] = dict(SPECS[f'{_P50}tr_m4b2_fx1_eqw2'], steps=4096)
SPECS[f'{_P50}diag258_fx1_eqt'] = dict(SPECS[f'{_P50}tr_m4b2_fx1_eqw2'], steps=2984)  # x1.373 per step (A100, batch 32) -> equal time with diag258_b2_s4k
# tilted depth sampler, truncated backprop, Muon, Parcae schedule) at d192 (3 heads x 64, FFN 512, a 3,136-token fact
# vocabulary) trained on synthetic random facts by scripts/dot_fact_recall.py (which sets the steps per run). One extra
# budget of 672 hidden units (387,072 weights) placed in the core (6 x 112), the prelude, the coda, or split over the
# prelude and coda; xB = no exit translator (the L243 switch). Unchanged tensors start equal to kp192_base (match_init).
_KP = dict(d=192, heads=3, kv_heads=3, head_dim=64, ff=512, vocab=3136)
_KPC = tuple(f'core{_j}' for _j in range(6))
for _tag, _extra in (('base', {}), ('core624', dict(ffn_wide=dict(width=624, sites=_KPC))),
                     ('pre1184', dict(ffn_wide=dict(width=1184, sites=('prelude',)))),
                     ('coda1184', dict(ffn_wide=dict(width=1184, sites=('coda',)))),
                     ('pc848', dict(ffn_wide=dict(width=848, sites=('prelude', 'coda')))),
                     ('base_xB', dict(final_t=False)),
                     ('core624_xB', dict(ffn_wide=dict(width=624, sites=_KPC), final_t=False)),
                     ('coda1184_xB', dict(ffn_wide=dict(width=1184, sites=('coda',)), final_t=False))):
    SPECS[f'kp192_{_tag}'] = dict(_b43, config=_KP, dotrec=dict(_b43['dotrec'], **_extra),
                                  **({} if _tag == 'base' else dict(match_init='kp192_base')))
# Control for the depth decay of fact recall (18 Dec, 1M-fact calibration: 69% at r1, 62% at r4, 30% at r8 with the
# r1-tilted sampler): the same model trained with the deep L250a sampler (Poisson-lognormal depth with mean 5, no r1
# tilt, last-pass backprop). If recall then holds or rises with depth, the decay comes from the shallow training sampler.
SPECS['kp192_base_m4'] = dict(SPECS['kp192_base'], dotrec=dict(SPECS['kp192_base']['dotrec'], mean_recurrence=4,
                                                                backprop=1, depth_p1=None), match_init='kp192_base')
# Middle depth (user, 19 Dec: "phải thử ở độ sâu trung bình 3 nữa"): the same Poisson-lognormal sampler with mean 3
# (mean_recurrence 2, no r1 tilt, last-pass backprop), between the shallow recipe (about 1.5) and kp192_base_m4 (5).
SPECS['kp192_base_m2'] = dict(SPECS['kp192_base'], dotrec=dict(SPECS['kp192_base']['dotrec'], mean_recurrence=2,
                                                                backprop=1, depth_p1=None), match_init='kp192_base')
# Training-depth schedules (docs/DOT_RESEARCH_IDEAS_20261219.md section 2): separate the mean training depth from the
# share of one-pass steps - mean 3: always 3 / half 1 + half 5 / 80% 2 + 20% 7 (same mean and variance as 1 + 5); mean 5:
# always 5 / half 1 + half 9. Last-pass backprop, the same init (match_init) and data order as every kp192 arm.
for _tag, _mix, _mr in (('fix3', ((1., 3),), 3), ('mix15', ((.5, 1), (.5, 5)), 3), ('mix27', ((.8, 2), (.2, 7)), 3),
                        ('fix5', ((1., 5),), 5), ('mix19', ((.5, 1), (.5, 9)), 5)):
    SPECS[f'kp192_{_tag}'] = dict(SPECS['kp192_base'], dotrec=dict(SPECS['kp192_base']['dotrec'], mean_recurrence=_mr,
                                                                    backprop=1, depth_p1=None, depth_mix=_mix),
                                  match_init='kp192_base')
# Ouro-style control (19 Dec): always 4 loops with gradients through all of them (fixed_r), no random depth - does the
# deep sampler's higher fact recall come from looping deeply per se or from random depth with truncated backprop?
# Non-looped control (19 Dec): the same 8 unique blocks trained only at r = 1 (every step one core pass), i.e. an
# ordinary 8-layer model with the translators - the "non-looped baseline at equal parameters" for the fact-capacity claim.
SPECS['kp192_base_r1'] = dict(SPECS['kp192_base'], dotrec=dict(SPECS['kp192_base']['dotrec'], depth_p1=1.),
                              match_init='kp192_base')
SPECS['kp192_base_fix4'] = dict(SPECS['kp192_base'], dotrec=dict(SPECS['kp192_base']['dotrec'], mean_recurrence=4,
                                                                  fixed_r=True, depth_p1=None), match_init='kp192_base')
_PO = SPECS['parcae_off_p1c6c1_mu2_lr14e4_pbatch_p1q50_eqw2']
for _tag, _extra in (('tr_m4b1', dict(backprop=1)), ('tr_m4b2', dict(backprop=2)), ('tr_m4full', dict(backprop=1, pln_full=True))):
    SPECS[f'parcae_off_p1c6c1_lr14e4_{_tag}_eqw2'] = dict(
        _PO, full=dict(_PO['full'], mean_recurrence=4, depth_p1=None, pln=True, **_extra))
_WIDE = dict(ffn_wide=dict(width=3072, sites=('prelude', 'coda', 'core2', 'core4')))
_TD = dict(t='mlp', t_ff=3072, t_hidden=1)
_TM = dict(e=64, top=8, hidden=384, kind='swiglu', where='both', renorm=True, dispatch='grouped', std2=True)
_BM = dict(e=64, top=8, hidden=384, dispatch='grouped')
for _tag, _extra in (('plA', dict(_TD)), ('plB', dict(t_smoe=dict(_TM, route='e'))),
                     ('plC', dict(_TD, block_moe=dict(_BM, sites=('prelude', 'coda')))),
                     ('plD', dict(_TD, block_moe=dict(_BM, sites=('core2', 'core4')))),
                     ('plE', dict(t_smoe=dict(_TM, route='s')))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b43, dotrec=dict(_b43['dotrec'], **_WIDE, **_extra))
for _tag, _sh in (('tshfull', dict(shared=4608)), ('tshpart', dict(shared=2304, private=1536))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b43, dotrec=dict(_b43['dotrec'], t_share=_sh),
        match_init=f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tffn3072_eqw2')
# follow-up review 3 (15 Dec): the placement arms start from the same backbone - every tensor shared with plA (same name
# and shape: attention, the dense FFNs, norms, embeddings) is copied from plA built with the same seed, so B..E differ
# from A and from each other only in the swapped modules (plB vs plC had 28 differing core-block tensors before)
for _tag in ('plB', 'plC', 'plD', 'plE'):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2']['match_init'] = \
        f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_plA_eqw2'

# L244 (user, 16 Dec; dense line): FFN-T variants that add few or no params, and the param-matched core controls.
#   tffn256 / tffn256o: an FFN-T with the params of W (hidden 256) at both T / at T_out only ("cách 1")
#   tffn{768,1536,3072}o: a SwiGLU FFN-T only at T_out (the loop T keeps W), narrower hidden widths
#   tffn3072o_c1536, tffn1024_c1792, tffn1792_c1536: params moved from the six core FFNs (2048 -> 1536 / 1792) to the
#     FFN-T, total params = the DOT base ("cách 2"); every loop gets cheaper, T runs once
#   c2976 / c2496: the extra params of tffn3072 / tffn3072o put in the core FFNs instead (T keeps W)
# L245 (user, 16 Dec): an MoE in place of the T_out-only FFN (standard MoE: SwiGLU experts of 384, top-4, renormalised,
# LB 0.01 + z 1e-3, fp32 router on AdamW, grouped dispatch), routed from the state that leaves the loop:
#   fgmoe8x384k4sog (params = tffn3072o, active = tffn1536o), fgmoe16x384k4sog (params ~ tffn3072),
#   fgmoe8x384k4sog_c1536 (no added params; = tffn3072o_c1536)
#   fgmoe8x32k2sog / fgmoe8x32k2s ("cách 1" as MoE, user 16 Dec): the W-sized FFN-T 256 split fine-grained into 8 SwiGLU
#     experts of 32, top-2: total expert params = W exactly (+ a 6k router), at T_out only / at both T
#   L245 variants (user 16 Dec: "có thể thêm các biến thể"), all = fgmoe8x384k4sog's params unless noted:
#     fgmoe8x384k4og (router reads n(e), not the state), fgmoe16x192k8sog (fine-grained: same total and active),
#     fgmoe8x384k2sog (top-2, active 768 = tffn768o), fgmoe8x384k1sog (Switch top-1: raw softmax gate, no renorm)
# Every tensor shared with the DOT base starts as the base (match_init).
_b44 = SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2']
_CORE = ('core0', 'core1', 'core2', 'core3', 'core4', 'core5')
_M45 = dict(hidden=384, kind='swiglu', route='s', where='out', renorm=True, dispatch='grouped', std2=True)
for _tag, _extra in (('tffn256', dict(t='mlp', t_ff=256, t_hidden=1)),
                     ('tffn256o', dict(t_out_ff=256)),
                     ('tffn768o', dict(t_out_ff=768)),
                     ('tffn1536o', dict(t_out_ff=1536)),
                     ('tffn3072o', dict(t_out_ff=3072)),
                     ('tffn3072o_c1536', dict(t_out_ff=3072, ffn_wide=dict(width=1536, sites=_CORE))),
                     ('tffn1024_c1792', dict(t='mlp', t_ff=1024, t_hidden=1, ffn_wide=dict(width=1792, sites=_CORE))),
                     ('tffn1792_c1536', dict(t='mlp', t_ff=1792, t_hidden=1, ffn_wide=dict(width=1536, sites=_CORE))),
                     ('c2976', dict(ffn_wide=dict(width=2976, sites=_CORE))),
                     ('c2496', dict(ffn_wide=dict(width=2496, sites=_CORE))),
                     ('fgmoe8x384k4sog', dict(t_smoe=dict(_M45, e=8, top=4))),
                     ('fgmoe16x384k4sog', dict(t_smoe=dict(_M45, e=16, top=4))),
                     ('fgmoe8x384k4sog_c1536', dict(t_smoe=dict(_M45, e=8, top=4), ffn_wide=dict(width=1536, sites=_CORE))),
                     ('fgmoe8x32k2sog', dict(t_smoe=dict(_M45, e=8, top=2, hidden=32))),
                     ('fgmoe8x32k2s', dict(t_smoe=dict(_M45, e=8, top=2, hidden=32, where='both'))),
                     ('fgmoe8x384k4og', dict(t_smoe=dict(_M45, e=8, top=4, route='e'))),
                     ('fgmoe16x192k8sog', dict(t_smoe=dict(_M45, e=16, top=8, hidden=192))),
                     ('fgmoe8x384k2sog', dict(t_smoe=dict(_M45, e=8, top=2))),
                     ('fgmoe8x384k1sog', dict(t_smoe=dict(_M45, e=8, top=1, renorm=False))),
                     # L246 (user 16 Dec): T_out also closes every loop (T_in -> core -> T_out each recurrence)
                     ('toutev', dict(tout_every=True)),
                     ('tffn3072o_toutev', dict(t_out_ff=3072, tout_every=True)),
                     # L246b (user 16 Dec: "then try it as MoE, both s and e - e is cheaper"): the T_out MoE of
                     # fgmoe8x384k4sog / fgmoe8x384k4og closing every loop; route e: the anchor is computed once per
                     # forward (cached) and reused by every loop; route s: re-routed from each loop's state (r calls);
                     # each gradient call adds its own LB + z loss (per application, as for a reused MoE layer)
                     ('fgmoe8x384k4sog_toutev', dict(t_smoe=dict(_M45, e=8, top=4), tout_every=True)),
                     ('fgmoe8x384k4og_toutev', dict(t_smoe=dict(_M45, e=8, top=4, route='e'), tout_every=True)),
                     # L247 (user 16 Dec: "T_out runs once in DOT, so MoE should go to T_in"): the same standard MoE
                     # only at the loop T (T_out keeps W): route s re-routes from each loop's state (r calls), route e is
                     # computed once per forward; dense controls: a SwiGLU FFN 3072 only at T_in (same params) and the
                     # core-FFN widenings c2496 / c2976 (same total params), all in the same batch
                     ('fgmoe8x384k4sig', dict(t_smoe=dict(_M45, e=8, top=4, where='in'))),
                     ('fgmoe8x384k4ig', dict(t_smoe=dict(_M45, e=8, top=4, route='e', where='in'))),
                     ('fgmoe16x384k4sig', dict(t_smoe=dict(_M45, e=16, top=4, where='in'))),
                     ('tffn3072i', dict(t_in_ff=3072)),
                     # L248 (user 16 Dec: "swap the roles: T_in once at the first pass, T_out at every loop and before
                     # the coda (shared or the coda's own T); and drop T_in, keep only T_out")
                     ('swapsh', dict(t_roles=dict(first='in', coda='shared'))),
                     ('swapown', dict(t_roles=dict(first='in', coda='own'))),
                     ('toutonly', dict(t_roles=dict(first='skip', coda='shared'))),
                     ('toutonly_own', dict(t_roles=dict(first='skip', coda='own'))),
                     # control (user 16 Dec: "how to compare with the T_in version"): ONE translator at all three
                     # positions (before pass 1, between passes, before the coda)
                     ('allsh', dict(t_roles=dict(first='in', loop='in', coda='in')))):
    SPECS[f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_{_tag}_eqw2'] = dict(
        _b44, dotrec=dict(_b44['dotrec'], **_extra), match_init=f'{_O7}_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_eqw2')

# L250f (the user's doc DOT_TRANSLATORS_AND_CAPACITY, "most informative next test"): T_in and training fixed, the exit as
# s + e (Bai's exact form), RMSNorm(s + RMSNorm(e)) without parameters, or with learned per-channel scales (T_out, W = I)
for _tag, _alt in (('xs1', 's1'), ('xnorm0', 'norm0'), ('xnormc', 'normc')):
    SPECS[f'{_P50}{_tag}_eqw2'] = dict(_b43, dotrec=dict(_b43['dotrec'], **_PG, final_t=False, tout_alt=_alt))
# L250g (same doc, "compare dense DOT, c2496 and c2976 at a common training time on the same hardware"): steps cut by the
# B200 time ratios measured in batch B s5 (DOT 4,814 s; c2496 4,917 s, x1.021; c2976 4,972 s, x1.033)
for _tag, _steps in (('c2496', 71424), ('c2976', 70656)):
    SPECS[f'{_P50}{_tag}_eqt_eqw2'] = dict(SPECS[f'{_P50}{_tag}_eqw2'], steps=_steps)

for _a in (f'{_O7}_mha128_muon_lr2e3_p1q50_p1c6c1_parsched_d2048_eqt',
           f'{_O7}_mha128_muon_lr2e3_p1q100_p1c6c1_parsched_szinit_d2048_eqt',
           'parcae_off_p1c6c1_mu2_lr2e3_pbatch_p1q50_d2048_eqt', 'parcae_gpt8_lr2e3_d2048_eqt', 'parcae_gpt8_lr28e4_d2048_eqt'):
    SPECS[_a + '4x'] = dict(SPECS[_a], steps=4 * SPECS[_a]['steps'])

def config_for(arm):
    """The model config of an arm: the default Config unless the spec overrides fields (L45 'config')."""
    from .model import Config
    return Config(**SPECS[arm].get('config', {}))

LOOP_ARMS = tuple(a for a, s in SPECS.items() if s['loop'])
# 2x check (24 Dec; user: "measure 2x first", one seed): does a 2x-token run give the same verdicts as 4x? Each arm at half
# of its 4x step count (same rows prefix, the same parsched shape over the shorter run); DOT goc as the r1 reference.
for _t in ('tr_r32b8_eqw2', 'tr_r32b8_sct_eqt', 'tr_r32b8_tinc_eqt', 'tr_r32b8_p1q1_eqt', 'tr_r32b8_p1q5_eqt', 'eqw2',
           'tr_r32b8_p1q05_eqt', 'tr_r32b8_p1q1fz_eqt', 'tr_r32b8_p1q5fz_eqt'):  # + L280 / L281 at 2x (user: 2x first)
    SPECS[f'{_P50}{_t}_2x'] = dict(SPECS[f'{_P50}{_t}'], steps=SPECS[f'{_P50}{_t}']['steps'] // 2 // 64 * 64)
# 3x check (24 Dec; user: "focus on the original sct / tinc at 2x - is 2x enough to see the reversal - or 3x"): plain r32,
# sct and tinc at three quarters of their 4x step counts (same rows prefix, same parsched shape)
for _t in ('tr_r32b8_eqw2', 'tr_r32b8_sct_eqt', 'tr_r32b8_tinc_eqt'):
    SPECS[f'{_P50}{_t}_3x'] = dict(SPECS[f'{_P50}{_t}'], steps=SPECS[f'{_P50}{_t}']['steps'] * 3 // 4 // 64 * 64)
# L285 (24 Dec; Codex / Gemini / Claude discussion of the p1q5fz result): two ways to cut the prelude's learning from the
# one-loop steps of the 5% tilt, 2x, the same steps and one-loop schedule as p1q5fz_2x. 's1': the loop runs without
# gradient (core, T_in and the s0 = e path learn nothing), the prelude learns only through e -> T_out (Codex); 'pre': e
# detached too (Gemini). Head / T_out / coda / final norm learn in both.
for _t, _iso in (('p1q5iso1', 's1'), ('p1q5isop', 'pre')):
    SPECS[f'{_P50}tr_r32b8_{_t}_eqt_2x'] = dict(SPECS[f'{_P50}tr_r32b8_p1q5_eqt_2x'], dotrec=dict(
        SPECS[f'{_P50}tr_r32b8_p1q5_eqt_2x']['dotrec'], p1_iso=_iso))
# L285 E3 / E4 (24 Dec, agreed plan of Codex / Gemini / Claude): train shallower at the SAME TIME as plain r32 2x
# (18,366 s measured): E3 = mean 4 (mean R 5.0, 5.8% one-loop steps), backprop 2 (the tr_m4b2 recipe, 0.1154 s / step
# measured at 4x) -> 159,104 steps; E4 = mean 8 (mean R 9.0, 0.9% one-loop), backprop 8 -> step ~0.245 s (fit
# a + b (n + 3k) on the two measured recipes) -> 74,944 steps (the measured time is reported after the run)
SPECS[f'{_P50}tr_m4b2_eqt_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqw2'], steps=159104)
SPECS[f'{_P50}tr_r8b8_eqt_2x'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=74944, dotrec=dict(_R32D, mean_recurrence=8))
# SCM (25 Dec; agreed by the Codex / Gemini / Claude council): plain r32 2x with signed critical momentum between loops
# (dot_recurrent.hidden: start 3, clip 0.75, fit weight c, floor 1e-4 |s|^2, g = tanh(theta) zero-init); the SAME STEPS
# as plain r32 2x (36,480; the added per-token reductions are cheap) - the measured time per step is reported (rule: <= +3%)
SPECS[f'{_P50}tr_r32b8_scm_2x'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2_2x'], dotrec=dict(_R32D, scm=dict()))
# the same at 4x (user, 25 Dec: "if it looks promising, consider SCM at 4x"), vs plain r32 4x (72,960 steps)
SPECS[f'{_P50}tr_r32b8_scm'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], dotrec=dict(_R32D, scm=dict()))
# M16 (25 Dec; user: "loop 12 or 16 as Parcae suggests - then sct / tinc or the one-loop tilt may help without harm";
# Codex / Gemini agreed on the direction): the plain recipe at mean R 16 (mean_recurrence 15, P(R = 1) 0.06%), backprop 8,
# 2x, EQUAL TIME with plain r32 2x (18,366 s): step ~0.342 s (fit a + b E[n + 3k] on plain / E3, x1.027 as E4 measured)
# -> 53,696 steps; + the 1% tilt with the loop frozen on one-loop steps (cheaper steps: x1.0084) -> 54,144 steps
SPECS[f'{_P50}tr_m16b8_eqt_2x'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=53696, dotrec=dict(_R32D, mean_recurrence=15))
SPECS[f'{_P50}tr_m16b8_p1q1fz_eqt_2x'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=54144, dotrec=dict(
    _R32D, mean_recurrence=15, depth_p1=.01, p1_freeze_loop=True))
# M12 (agreed second step, opened only if E4 shows L8 - L16 >= 0.005): mean R 12 (mean_recurrence 11, P(R = 1) 0.28%),
# backprop 8, equal time: step ~0.294 s (same fit, x1.027) -> 62,464 steps; + 1% tilt with frozen loop -> 62,912 steps
SPECS[f'{_P50}tr_m12b8_eqt_2x'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=62464, dotrec=dict(_R32D, mean_recurrence=11))
SPECS[f'{_P50}tr_m12b8_p1q1fz_eqt_2x'] = dict(SPECS[f'{_P50}tr_r32b8_eqw2'], steps=62912, dotrec=dict(
    _R32D, mean_recurrence=11, depth_p1=.01, p1_freeze_loop=True))
# E3 at EXACT equal time (25 Dec; Codex / Gemini: E3 ran 20,914 s = +13.9% over plain r32 2x's 18,366 s; its own LR
# schedule over the shorter run): measured 0.13145 s / step -> 139,712 steps
SPECS[f'{_P50}tr_m4b2_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqw2'], steps=139712)
# next steps on the E3 base (25 Dec; Codex: a wider window, Gemini: freeze the loop on E3's natural 5.8% one-loop steps),
# both 2x s4 vs E3 at exact equal time: backprop 4 (fit a + b E[n + 3k] refitted on E3 / plain measured times ->
# 0.1586 s / step -> 115,776 steps); natural one-loop steps with the loop map frozen (no extra tilt), E3x's steps
SPECS[f'{_P50}tr_m4b4_eqt_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqw2'], steps=115776, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqw2']['dotrec'], backprop=4))
SPECS[f'{_P50}tr_m4b2fz_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqw2'], steps=139712, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqw2']['dotrec'], p1_freeze_loop=True))
# the training-depth optimum at backprop 2 (25 Dec; Codex: separate depth from the backprop window): mean R 3
# (mean_recurrence 2, 19.9% natural one-loop steps) and mean R 9 (mean_recurrence 8), equal time with E3 exact (18,168 s);
# step times from a + b E[n + 3k] fitted on the five measured recipes (0.1064 / 0.1658 s)
SPECS[f'{_P50}tr_m2b2_eqt_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqw2'], steps=170752, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqw2']['dotrec'], mean_recurrence=2))
SPECS[f'{_P50}tr_m8b2_eqt_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqw2'], steps=109504, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqw2']['dotrec'], mean_recurrence=8))
# DOT goc (eqw2: mean R 1.5, 71% one-loop steps, backprop 1) near equal time with E3 exact (Gemini: the 2x DOT goc ran only
# 2,913 s): 0.0799 s / step -> 227,392 steps for 18,168 s, but the E2X rows cap a seed at 215,008 steps -> 214,976 steps
# (~17,180 s, 5.5% less time than E3 exact; the shortfall is against DOT goc)
SPECS[f'{_P50}eqw2_eqtx_2x'] = dict(SPECS[f'{_P50}eqw2'], steps=214976)
# Depth rotation (25 Dec; depth-extrapolation council, Track 2): E3 exact equal time + the plane-wise state rotation before
# every pass (dot_recurrent 'loop_rot'; omega learned; zero-init = the E3 start, or a RoPE spectrum base 10000); test-time
# angle schemes (absolute / PI / YaRN) are evaluation overrides
SPECS[f'{_P50}tr_m4b2_rot_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], loop_rot=dict(init='zero')))
SPECS[f'{_P50}tr_m4b2_rotr_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], loop_rot=dict(init='rope', base=10000.)))
# the council-agreed forms (25 Dec): theta_i = omega_i delta_i (geometric omega, delta zero-init; Gemini), loop 1 unrotated
# (both), and the one detail they split on: G = 2 groups with a learned decay c_g init 0.99 (Codex) or c = 1 (Gemini)
SPECS[f'{_P50}tr_m4b2_rotg2_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], loop_rot=dict(init='geo', groups=2, **{'from': 2})))
SPECS[f'{_P50}tr_m4b2_rotgeo_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], loop_rot=dict(init='geo', **{'from': 2})))
# G2 / Helical-RoPE (Gemini, 25 Dec; agreed by Codex / Claude): E3 exact + a learned depth phase on the core query RoPE
# (delta zero-init, 6 blocks x 6 heads x 64 pairs = 2,304 parameters); equal time: a local A100 step at depth 5 costs
# 1.049x E3's (202.4 vs 192.9 ms), so 139,712 / 1.049 -> 133,184 steps
SPECS[f'{_P50}tr_m4b2_helix_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], steps=133184, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], helix=dict()))
# Round-7 slate (25 Dec; council-agreed, see docs) on E3 exact at equal time: steps = 139,712 / the local A100 step-cost ratio
# at depth 5 (FLT 1.017, IA-DOT 1.032, RER 1.036, CQP 1.083, SN-BP2 1.010, Lateral 1.078; C1 reweights the loss only).
# SN-BP2 failed its council gate (gradient-check I 0.017 / 0.022 < 0.05) and is replaced by G6 Lateral-DOT
SPECS[f'{_P50}tr_m4b2_flt_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], steps=137344, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], flt=dict()))
SPECS[f'{_P50}tr_m4b2_iadot_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], steps=135360, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], iadot=dict(eta_ref=8)))
SPECS[f'{_P50}tr_m4b2_c1_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], c1=dict(decay=.99, warm=50, lam_max=5., spread=.5)))
SPECS[f'{_P50}tr_m4b2_rer_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], steps=134848, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], rer=dict(rank=32)))
SPECS[f'{_P50}tr_m4b2_cqp_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], steps=129024, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], cqp=dict()))
SPECS[f'{_P50}tr_m4b2_lat_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], steps=129536, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], lateral=dict()))
# R08 fine-tunes (council, 26 Dec; pending the FLT gate for B / C): 3,072 steps on fresh rows (row_offset 139,712), the
# source optimizer state, LR restarted at 5% of the plateau peak (warm-up 64, linear decay over the last 50%), backprop 2
_FT = dict(row_offset=139712, lr_frac=.05, warmup=64, decay=.5)
_FT_MIX = ((.1, 1), (.1, 4), (.1, 8), (.35, 16), (.35, 32))  # R08 decision: low-depth anchors incl. R8, 70% at 16 / 32
_E3X = f'{_P50}tr_m4b2_eqtx_2x'
_FLTX = f'{_P50}tr_m4b2_flt_eqtx_2x'
SPECS[f'{_P50}tr_m4b2_ftS_eqtx_2x'] = dict(SPECS[_E3X], steps=3072, ft=dict(
    _FT, from_arm=_E3X, from_batches=('dot_wbpa_e3x_20261225', 'dot_wbpa_seeds_20261225')))  # S: E3, shallow sampler
SPECS[f'{_P50}tr_m4b2_ftA_eqtx_2x'] = dict(SPECS[_E3X], steps=3072, ft=dict(
    _FT, from_arm=_E3X, from_batches=('dot_wbpa_e3x_20261225', 'dot_wbpa_seeds_20261225')),
    dotrec=dict(SPECS[_E3X]['dotrec'], depth_mix=_FT_MIX))  # A: E3, the deep mix
SPECS[f'{_P50}tr_m4b2_flt_ftB_eqtx_2x'] = dict(SPECS[_FLTX], steps=3072, ft=dict(
    _FT, from_arm=_FLTX, from_batches=('dot_wbpa_slate7_20261225',)),
    dotrec=dict(SPECS[_FLTX]['dotrec'], depth_mix=_FT_MIX))  # B: FLT, the deep mix, its own spectrum
SPECS[f'{_P50}tr_m4b2_flt_ftC_eqtx_2x'] = dict(SPECS[_FLTX], steps=3072, ft=dict(
    _FT, from_arm=_FLTX, from_batches=('dot_wbpa_slate7_20261225',)),
    dotrec=dict(SPECS[_FLTX]['dotrec'], depth_mix=_FT_MIX,
                flt=dict(SPECS[_FLTX]['dotrec']['flt'], dynamic=('yarnamp', 8, .25, 1.))))  # C: + dynamic yarnamp
# R09 (council, 26 Dec; Gemini's tier B, Codex's settings): DOT-Cap2 - the E3 recipe trained ONLY at R 1 / 2 (35 / 65 %),
# backprop 2 (every pass with gradient), never deeper; depth_mix replaces E3's sampler; mean_recurrence stays 4 (scaled
# init). Tested at R 1..32: extrapolation past the training cap on DCLM. Steps set for E3's 18,168 s from the step-time
# model of the B200 runs (below); at most the 214,976-step data cap
CAP2_STEPS = 195904  # 18,168 s / 0.0927 s: step time 0.0447 + 0.0291 x grad passes + 0.0094 x no-grad passes, fitted on E3 / M3 / M9 (DOT goc within 1.7%)
SPECS[f'{_P50}tr_cap2_eqtx_2x'] = dict(SPECS[_E3X], steps=CAP2_STEPS, dotrec=dict(
    SPECS[_E3X]['dotrec'], depth_mix=((.35, 1), (.65, 2))))
# R10 candidates on the Cap2 base (equal steps with it; zero parameters): D2 / CAC-DOT (tau ~ U[0.35, 1] on pass 2 in
# training, max(0.35, sqrt(2 / R)) past R = 2 at test) and D1 / APR-DOT (a quarter-width anchor-free register)
SPECS[f'{_P50}tr_cap2_cac_eqtx_2x'] = dict(SPECS[f'{_P50}tr_cap2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_cap2_eqtx_2x']['dotrec'], cac=dict(tmin=.35, rmax=2)))
SPECS[f'{_P50}tr_cap2_apr_eqtx_2x'] = dict(SPECS[f'{_P50}tr_cap2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_cap2_eqtx_2x']['dotrec'], apr=dict(frac=.25, alpha=.5)))
# R14 candidates (pending council): P1 / Async-DOT on the Cap2 base (sphere T_in + per-token pass skipping 0.4 at pass 2 in
# training; equal steps with Cap2) and its sphere-only control; efficient_llm/warm_order/dot_recurrent.py _recur_p12
SPECS[f'{_P50}tr_cap2_p1_eqtx_2x'] = dict(SPECS[f'{_P50}tr_cap2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_cap2_eqtx_2x']['dotrec'], **{'async': dict(p=.4)}))
SPECS[f'{_P50}tr_cap2_sph_eqtx_2x'] = dict(SPECS[f'{_P50}tr_cap2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_cap2_eqtx_2x']['dotrec'], **{'async': dict(p=0.)}))
# R14 (Codex 01 agreed (b)): the sphere T_in on E3 exact (equal steps with E3; zero parameters)
SPECS[f'{_P50}tr_m4b2_sph_eqtx_2x'] = dict(SPECS[_E3X], dotrec=dict(SPECS[_E3X]['dotrec'], **{'async': dict(p=0.)}))
# R15 (Codex 01 agreed): the closest prior, Chen et al. 2609.19107's whole boundary design (pass 1 reads e, Norm(s) + alpha e
# between passes and before the coda, no T_in / T_out) on the Cap2 and E3 bases (same steps)
# alpha fixed at 1 (Codex R15): their Algorithm 1 reads alpha e at pass 1 while this code reads e, so alpha = 1 is the only
# value at which the two coincide; 1 is also their default (0.707 was tuned for Loop-2)
_BO_ALL1 = dict(final_t=False, tin_off=True, bo=dict(where='all', alpha=1.))
SPECS[f'{_P50}tr_cap2_boall_eqtx_2x'] = dict(SPECS[f'{_P50}tr_cap2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_cap2_eqtx_2x']['dotrec'], **_BO_ALL1))
SPECS[f'{_P50}tr_m4b2_boall_eqtx_2x'] = dict(SPECS[_E3X], dotrec=dict(SPECS[_E3X]['dotrec'], **_BO_ALL1))
# R15 (Gemini Job 1B, pending council): Chen's operator in place of T_in only, DOT's T_out kept (pass 1 reads e, later
# passes Norm(s) + 1.0 e) - differs from the sphere T_in RMSNorm(rms(s) + W n(e)) only by W n(e) -> e and the outer norm
SPECS[f'{_P50}tr_cap2_botin_eqtx_2x'] = dict(SPECS[f'{_P50}tr_cap2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_cap2_eqtx_2x']['dotrec'], tin_off=True, bo=dict(where='tin', alpha=1.)))
# R18 candidates (pending council): pass-1-only normalisation of the prelude output (chain12: carries the sphere gain on
# 3 seeds) on E3 exact and on Cap2; Cap2 with a FIXED training tau 0.675 (R17 item 5 control for D2's randomisation)
SPECS[f'{_P50}tr_m4b2_sph1_eqtx_2x'] = dict(SPECS[_E3X], dotrec=dict(SPECS[_E3X]['dotrec'],
                                                                      **{'async': dict(p=0., sphere='first')}))
SPECS[f'{_P50}tr_cap2_sph1_eqtx_2x'] = dict(SPECS[f'{_P50}tr_cap2_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_cap2_eqtx_2x']['dotrec'], **{'async': dict(p=0., sphere='first')}))
# R30 (user, 28 Dec: "switch to DC-DOT if extrapolation is too hard"): DC-DOT on Cap2 + sph1 at d768 (rank 32), and the
# capacity control (the same LoRA / gains at every pass, no phase); same steps as the base
SPECS[f'{_P50}tr_cap2_sph1_dc_eqtx_2x'] = dict(SPECS[f'{_P50}tr_cap2_sph1_eqtx_2x'], dc=dict(kind='full', rank=32))
SPECS[f'{_P50}tr_cap2_sph1_dcsh_eqtx_2x'] = dict(SPECS[f'{_P50}tr_cap2_sph1_eqtx_2x'], dc=dict(kind='shared', rank=32))
# R30 round 2 (Gemini 02, Codex 01: Cap2 never trains draft -> draft): the M3 base (mean R 3, ~53% steps at R >= 3,
# backprop 2, 170,752 steps) with pass-1 normalisation, and DC-DOT full / shared / exit (coda LoRA, matched count) on it
# R50 B1 (council R50, 31 Dec; docs/DOT_PAPER_NOTES.md "if a reviewer asks: Huginn with a shallow schedule at equal
# time"): Huginn (2, 4, 2) at its tuned r = 1 recipe (lr x 2.8) but with DOT M3's depth schedule - the same
# HuginnLM.sample_steps with mean_recurrence 2 (+1: mean 3 passes, about 20% one-pass steps), backprop 2 - at equal
# training time with DOT M3 2x (tr_m2b2_eqt_2x, 170,752 steps, 18,413-18,586 s on the B200, s4-s6). Steps = 170,752 /
# (same-GPU step-time ratio Huginn / DOT; set below from the timing, checked against the real train time after).
_HM3_STEPS = 189312  # 170,752 / 0.9019 (local A100 r33_timing, 31 Dec: Huginn 294.3 vs DOT 326.3 ms / step)
SPECS['huginn_p2c4c2_m2b2_lr28_eqt_2x'] = dict(SPECS['huginn_p2c4c2_r1_lr28_eqw3'], steps=_HM3_STEPS,
                                              full=dict(SPECS['huginn_p2c4c2_r1_lr28_eqw3']['full'], mean_recurrence=2, backprop=2))
_M3 = f'{_P50}tr_m2b2_eqt_2x'
SPECS[f'{_P50}tr_m2b2_sph1_eqt_2x'] = dict(SPECS[_M3], dotrec=dict(SPECS[_M3]['dotrec'], **{'async': dict(p=0., sphere='first')}))
for _k, _tag in (('full', 'dc'), ('shared', 'dcsh'), ('exit', 'dcex')):
    SPECS[f'{_P50}tr_m2b2_sph1_{_tag}_eqt_2x'] = dict(SPECS[f'{_P50}tr_m2b2_sph1_eqt_2x'], dc=dict(kind=_k, rank=32))
# R34 (council R34, all three agree): PTA-DOT on the M3 + sph1 base, +12,288 params (6 core FFNs x 2,048 neurons)
SPECS[f'{_P50}tr_m2b2_sph1_pta_eqt_2x'] = dict(SPECS[f'{_P50}tr_m2b2_sph1_eqt_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_m2b2_sph1_eqt_2x']['dotrec'], pta=dict(kmax=1.5, eta_max=.65, eta_min=.18)))
# R34 speed gate only: the same PTA arm with the eager element-wise path (timing calibration of the fused path)
SPECS[f'{_P50}tr_m2b2_sph1_ptaeager_eqt_2x'] = dict(SPECS[f'{_P50}tr_m2b2_sph1_eqt_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_m2b2_sph1_eqt_2x']['dotrec'], pta=dict(kmax=1.5, eta_max=.65, eta_min=.18, fuse=False)))
# R35 (council R35, temp/council/R35/08_claude_final.md): continued training of the finished M3 + sph1 fits on fresh
# DCLM rows (row offset 170,752), 16,384 steps, LR restarted at 10% of the plateau peak (warm-up 128, linear decay over
# the last half), the source optimizer state, R ~ U{1..6} with gradient through every pass; M / S: the last 5 of the 32
# rows of each step are lookup tables asking at k ~ U{1..8} (M) or k = 1 (S), the same tables and answers; D: DCLM only
_M3S = f'{_P50}tr_m2b2_sph1_eqt_2x'
for _tag, _mix in (('M', dict(kind='M', n=5)), ('S', dict(kind='S', n=5)), ('D', None)):
    SPECS[f'{_P50}tr_m2b2_sph1_r35{_tag}_ft'] = dict(
        SPECS[_M3S], steps=16384,
        ft=dict(row_offset=170752, lr_frac=.1, warmup=128, decay=.5, from_arm=_M3S, from_batches=('dot_o35g_r30dc_20261228',)),
        dotrec=dict(SPECS[_M3S]['dotrec'], depth_mix=tuple((1 / 6, r) for r in range(1, 7)), backprop=6),
        **({'r35_mix': _mix} if _mix else {}))
# R37 (council R37, temp/council/R37): the same continued training as R35 (16,384 steps from M3 + sph1, U{1..6} full
# gradient, LR 10%) with real code / math rows: CM = 19 DCLM + 6 OpenCoder algorithmic + 2 CodeI/O + 5 FineMath-4+ rows
# per step (DOT_R37_DATA = the scripts/r37_prep.py output); D = 32 DCLM rows (the same recipe as r35D).
# 29 Dec: the prepared CodeI/O train split holds 20,749 rows (< 2 x 16,384), so CM = 19 DCLM + 7 OpenCoder + 1 CodeI/O +
# 5 FineMath (Codex R36: make up with Algorithmic, keep the code share at 25%, no repeated rows)
SPECS[f'{_P50}tr_m2b2_sph1_r37CM_ft'] = dict(SPECS[f'{_P50}tr_m2b2_sph1_r35D_ft'],
                                            r37_mix=(('opc', 7), ('codeio', 1), ('finemath', 5)))
SPECS[f'{_P50}tr_m2b2_sph1_r37D_ft'] = dict(SPECS[f'{_P50}tr_m2b2_sph1_r35D_ft'])
# R39 (council R39, temp/council/R39): two inter-loop links on the R37 CM model, trained with the R38 answer-loss recipe
# (scripts/r38_sft.py --src-arm CM): SBR (Gemini: mid-core minus end-core state, rank 32, 49,152 params) and ASM (Codex:
# antisymmetric merge of two segments whose span doubles each pass, 98,304 params); both zero at initialisation
for _k in ('sbr', 'asm', 'svl'):
    SPECS[f'{_P50}tr_m2b2_sph1_r37CM_{_k}_ft'] = dict(SPECS[f'{_P50}tr_m2b2_sph1_r37CM_ft'], link=dict(kind=_k, rank=32))
# R40 P1 (user 29 Dec: "try all three"; anti-contraction by the depth schedule): the R37 CM continued training with no 1- or
# 2-loop steps, R ~ U{3..8} with gradient through every pass (backprop 8); everything else as R37 CM (paired control)
SPECS[f'{_P50}tr_m2b2_sph1_r37CMdeep_ft'] = dict(SPECS[f'{_P50}tr_m2b2_sph1_r37CM_ft'], dotrec=dict(
    SPECS[f'{_P50}tr_m2b2_sph1_r37CM_ft']['dotrec'], depth_mix=tuple((1 / 6, r) for r in range(3, 9)), backprop=8))
# R40 P2 (user 29 Dec: "try all three"; council R39/05-06): the M3 + sph1 recipe at d1536 (MHA 12 x 128, SwiGLU 4096, the L184
# d1536 config) at Muon peak 2e-3 (the L184 / L185 d1536 bracket), mean R 3 (M3) vs mean R 7 (M7: mean_recurrence 6),
# backprop 2, 2x, equal time 18,600 s each (2 x the d1536 1x budget); steps from the step times measured on o35g GPU 0
# (scripts/r33_timing.py, 29 Dec 09:39 UTC): M3 0.3152 s, M7 0.4600 s -> 59,008 / 40,384 steps (multiples of 64)
_M3S6 = SPECS[f'{_P50}tr_m2b2_sph1_eqt_2x']
_C1536 = dict(d=1536, heads=12, kv_heads=12, head_dim=128, ff=4096)
SPECS[f'{_P50}tr_m2b2_sph1_d1536_eqt_2x'] = dict(_M3S6, steps=59008, config=_C1536, lr_scale=2e-3 / 6e-4)
SPECS[f'{_P50}tr_m6b2_sph1_d1536_eqt_2x'] = dict(_M3S6, steps=40384, config=_C1536, lr_scale=2e-3 / 6e-4, dotrec=dict(
    _M3S6['dotrec'], mean_recurrence=6))
# R41 H2 (the DC-DOT author, 29 Dec: the 10% LR fine-tune may be too weak to undo the pretraining contraction): R40 P1
# CM-deep with the LR re-warmed to 45% of the plateau peak (warm-up 512, hold to half, linear decay); paired with P1
_CMD = SPECS[f'{_P50}tr_m2b2_sph1_r37CMdeep_ft']
SPECS[f'{_P50}tr_m2b2_sph1_r37CMdeep_lr45_ft'] = dict(_CMD, ft=dict(_CMD['ft'], lr_frac=.45, warmup=512))
# its control (council R41: Codex 10, Gemini 11): R37 CM (U{1..6}) with the same re-warmed LR, so deep-vs-shallow is read at LR 45%
_CMC = SPECS[f'{_P50}tr_m2b2_sph1_r37CM_ft']
SPECS[f'{_P50}tr_m2b2_sph1_r37CM_lr45_ft'] = dict(_CMC, ft=dict(_CMC['ft'], lr_frac=.45, warmup=512))
# R41 H1 (the DC-DOT author; council R39/10-11): pretraining FROM SCRATCH on DCLM + code / math (DOT_R37_DATA = the R41 data:
# OpenCoder 650k / FineMath 470k rows; CodeI/O kept unseen as the zero-shot probe), 20 DCLM + 7 OPC + 5 FineMath rows per step,
# 1x (half the M3 2x steps), full pretraining LR; M3 + sph1 vs Deep (R ~ U{3..8}), both backprop 2 (the schedule alone differs),
# equal time: measured on o35g GPU 7 (scripts/r33_timing.py, 29 Dec 13:08 UTC) M3 0.2406 s, Deep 0.3117 s per step ->
# 85,376 x 0.2406 / 0.3117 = 65,900 -> 65,856 steps (multiple of 64)
_M3S7 = SPECS[f'{_P50}tr_m2b2_sph1_eqt_2x']
SPECS[f'{_P50}tr_m2b2_sph1_cmpre_1x'] = dict(_M3S7, steps=85376, r37_mix=(('opc', 7), ('finemath', 5)))
SPECS[f'{_P50}tr_u38b2_sph1_cmpre_1x'] = dict(_M3S7, steps=65856, r37_mix=(('opc', 7), ('finemath', 5)), dotrec=dict(
    _M3S7['dotrec'], depth_mix=tuple((1 / 6, r) for r in range(3, 9)), backprop=2))
# R43 (user 30 Dec: "đã thử dc full với data code math train từ đầu chưa" - never): DC-full (R30 design, rank 32) pretrained
# FROM SCRATCH with the R41 H1 recipe (20 DCLM + 7 OPC + 5 FineMath rows per step, 1x, M3 + sph1, backprop 2); paired with
# H1 M3 (85,376 steps, 16,994 s on o35g); equal time from the R33 same-GPU DC / base step ratio 1.09 -> 78,272 steps
_DCF2 = SPECS[f'{_P50}tr_m2b2_sph1_dc_eqt_2x']
SPECS[f'{_P50}tr_m2b2_sph1_dc_cmpre_1x'] = dict(_DCF2, steps=78272, r37_mix=(('opc', 7), ('finemath', 5)))
# R43 fused (Gemini R43/02): the same DC-full function with the phase gain / gate and commit LoRA folded into the core
# weights (scripts/dc_dot.py _fuse_core) instead of 24 forward hooks; step count set from a same-GPU timing at launch
SPECS[f'{_P50}tr_m2b2_sph1_dcfu_cmpre_1x'] = dict(_DCF2, steps=83840, r37_mix=(('opc', 7), ('finemath', 5)),
                                                  dc=dict(_DCF2['dc'], fused=True))
# R45 (council temp/council/R45/, round 3): two cross-token links between loops inside attention on the H1 recipe (20 DCLM
# + 7 OPC + 5 FineMath rows per step, 1x, M3 + sph1, backprop 2), paired with H1 M3. The launcher (o35g_r45_a01.sh) rewrites
# steps in its source copy to 85,376 / (same-GPU step ratio to H1 M3) before training: equal time, not equal steps
_H1M3 = SPECS[f'{_P50}tr_m2b2_sph1_cmpre_1x']
SPECS[f'{_P50}tr_m2b2_sph1_mvr_cmpre_1x'] = dict(_H1M3, r45='mvr')   # I7 Markov value relay (36 parameters)
SPECS[f'{_P50}tr_m2b2_sph1_pdv_cmpre_1x'] = dict(_H1M3, r45='pdv')   # I4 pair-difference values (4,608 parameters)
# DRA Phase 1 (docs/DOT_ADAPTIVE_REENTRY_ANCHOR_20261231.md; user 31 Dec "chạy ngay"): adaptive re-entry anchor from pass 2
# on the H1 recipe, paired with H1 M3; the launcher rewrites steps to 85,376 / (same-GPU step ratio) before training
# R52 WCA-DOT (temp/council/R52, agreed plan 04 / 03_codex; scripts/wca_links.py): block-budget schedules on the eqw2
# recipe (DCLM, 1x, d768), gradient through the last 2 passes, depth_p1 off (the budget mix replaces the depth sampler).
# M = core block passes: A0 P(6, 12, 18) = .6 / .3 / .1; A1 / A2 / A3' P(6, 9, 12, 18) = .5 / .2 / .2 / .1 (all E[M] = 9).
# M = 9: one full pass, T_in, three blocks along a path. A1 no codec (024 / 135), A2 + rank-32 codec, A3' codec with
# 024 / 204 / 135 / 315. Steps = 72,960 / (same-GPU step-time ratio to eqw2), set by the launcher (sed on _WCA_STEPS).
_WCA_STEPS = {}
_WCA_BASE = SPECS[f'{_P50}eqw2']
for _k, _mix, _paths in (('a0', ((.6, 6), (.3, 12), (.1, 18)), ()),
                         ('a1', ((.5, 6), (.2, 9), (.2, 12), (.1, 18)), ('024', '135')),
                         ('a2', ((.5, 6), (.2, 9), (.2, 12), (.1, 18)), ('024', '135')),
                         ('a3p', ((.5, 6), (.2, 9), (.2, 12), (.1, 18)), ('024', '204', '135', '315'))):
    SPECS[f'{_P50}wca_{_k}_eqw2'] = dict(_WCA_BASE, steps=_WCA_STEPS.get(_k, _WCA_BASE['steps']),
                                         wca=dict(kind=_k, mix=_mix, paths=_paths),
                                         dotrec=dict(_WCA_BASE['dotrec'], depth_p1=None, backprop=2))
_DRA_STEPS = {}  # filled by the launcher (sed) with the equal-time steps of each arm
for _k in ('v0', 'v1', 'v2', 'v4'):
    SPECS[f'{_P50}tr_m2b2_sph1_dra{_k}_cmpre_1x'] = dict(_H1M3, dra=_k, steps=_DRA_STEPS.get(_k, _H1M3['steps']))
# R38b (user 29 Dec: "has code / math data been added to training?" - never for DC-DOT; the DC-DOT author recommended
# code / math data, R34): the R37 CM continued training (16,384 steps, R ~ U{1..6} with gradient through every pass, LR 10%,
# the same CM mix 19 DCLM + 7 OpenCoder + 1 CodeI/O + 5 FineMath rows per step) from the finished DC-full fits (R30); paired
# with R37 CM (the same recipe from the M3 + sph1 base) by seed, equal steps
_DCF = f'{_P50}tr_m2b2_sph1_dc_eqt_2x'
SPECS[f'{_P50}tr_m2b2_sph1_dc_r37CM_ft'] = dict(
    SPECS[_DCF], steps=16384,
    ft=dict(row_offset=170752, lr_frac=.1, warmup=128, decay=.5, from_arm=_DCF, from_batches=('dot_o35g_r30dc_20261228',)),
    dotrec=dict(SPECS[_DCF]['dotrec'], depth_mix=tuple((1 / 6, r) for r in range(1, 7)), backprop=6),
    r37_mix=(('opc', 7), ('codeio', 1), ('finemath', 5)))
# R31 (pending the council): DBF-DOT (dual-bus hand-off / exit sub-layer fork, +18,432 params) and its tied control
for _k, _tag in (('dbf', 'dbf'), ('shared', 'dbfsh')):
    SPECS[f'{_P50}tr_m2b2_sph1_{_tag}_eqt_2x'] = dict(SPECS[f'{_P50}tr_m2b2_sph1_eqt_2x'], dbf=dict(kind=_k))
SPECS[f'{_P50}tr_cap2_cacfix_eqtx_2x'] = dict(SPECS[f'{_P50}tr_cap2_cac_eqtx_2x'], dotrec=dict(
    SPECS[f'{_P50}tr_cap2_cac_eqtx_2x']['dotrec'], cac=dict(SPECS[f'{_P50}tr_cap2_cac_eqtx_2x']['dotrec']['cac'], fixed=.675)))
SPECS[f'{_P50}tr_m4b2_snbp_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], steps=138368, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], snbp=dict()))
# G3 / CLPC-Tin (Gemini, 25 Dec; latent predictive coding, rank 64, eta_R = min(1, 8 / R)) on E3 exact, with the council's
# final form: EMA of the errors, the predictor trained only by its own cosine loss (stop-gradient both ways; the body learns
# from the NLL alone), no error across documents; equal time (steps below; the B200 time is reported against E3 exact's 18,168 s)
# equal time: a local A100 step at depth 5 costs 1.029x E3's (198.5 vs 192.8 ms), so 139,712 / 1.029 -> 135,680 steps
SPECS[f'{_P50}tr_m4b2_clpc_eqtx_2x'] = dict(SPECS[f'{_P50}tr_m4b2_eqtx_2x'], steps=135680, dotrec=dict(
    SPECS[f'{_P50}tr_m4b2_eqtx_2x']['dotrec'], clpc=dict(rank=64, eta_ref=8, accum='ema', pred_loss=1.)))
STEPS = {a: s['steps'] for a, s in SPECS.items()}
VAR_PASSES = (3, 1, 3, 2, 3, 4, 3, 5)  # P(3)=1/2, P(1|2|4|5)=1/8 each, mean 3
NATIVE4 = (0, 1, 2, 3)
SWAP4 = (0, 2, 1, 3)
NATIVE8 = tuple(range(8))


def lr_at(step, total, peak=6e-4, warmup=128, cooldown=0.2):
    """Warmup-stable-decay: linear warm-up, constant, linear decay to 0 over the last 20%."""
    if type(step) is not int or not 0 <= step < total:
        raise ValueError('step outside schedule')
    start = int(total * (1 - cooldown))
    if step < warmup:
        return peak * (step + 1) / warmup
    if step < start:
        return peak
    return peak * (total - step) / (total - start)


def train_passes(arm, step):
    """Sequence-level pass count for a step (token-level arms run up to max(VAR_PASSES))."""
    spec = SPECS[arm]
    if spec['var'] == 'token':
        return max(VAR_PASSES)
    if spec['var']:
        return VAR_PASSES[step % len(VAR_PASSES)]
    return spec.get('passes', 3) if spec['loop'] else None


def token_pass_targets(shape, step, seed, device):
    """Per-token pass counts drawn from the VAR_PASSES distribution, deterministic in (seed, step)."""
    g = torch.Generator().manual_seed(1_000_003 * (seed + 1) + step)
    pick = torch.randint(0, len(VAR_PASSES), shape, generator=g)
    return torch.tensor(VAR_PASSES)[pick].to(device)


def block_applications(arm, passes=3):
    spec = SPECS[arm]
    if spec.get('full'):  # nominal layer applications at inference (MoR: expected under its capacities)
        f = spec['full']
        if f['kind'] in ('huginn', 'huginn_official'):
            return f['prelude'] + f['core'] * f['mean_recurrence'] + f['coda']
        if f['kind'] in ('parcae_official', 'parcae_dot', 'parcae_gate', 'parcae_dotwarm'):  # native = the trained mean depth (r = 1 is a variant)
            return f['prelude'] + f['core'] * f['mean_recurrence'] + f['coda']
        if f['kind'] == 'parcae_gpt_official':
            return f['layers']
        if f['kind'] in ('ouro', 'ouro_official'):
            return f['layers'] * f['steps']
        caps = f.get('capacity') or [(f['recursions'] - i) / f['recursions'] for i in range(f['recursions'])]
        return 2 + f['base_depth'] * sum(caps)
    if spec.get('dotrec'):  # attention-block applications at the native recurrence: prelude + 2 r (cycle3: 2 r + 2)
        r = spec['dotrec']['mean_recurrence']
        if spec['dotrec'].get('full_cycles'):  # L71: r whole M1 M2 M3 passes + the coda
            return 3 * r + 1
        if spec['dotrec'].get('layout') == 'cycle3':
            return 2 * r + 2
        f = spec['dotrec']  # L79: core of n layers; L98: prelude / coda of several layers
        return f.get('prelude_layers', 1) + f.get('core_layers', 2) * r + bool(f.get('coda')) * f.get('coda_layers', 1)
    if spec.get('schedule'):
        return 4 if spec['schedule'] == 'dense' else spec.get('apps') or 2 * spec['depth'] + 1
    if spec.get('dot'):
        return spec['dot']['steps']
    if spec.get('sandwich'):
        return 2 * spec['sandwich']['depth'] + 1
    return 2 + 2 * spec.get('passes', passes) if spec['loop'] else spec['blocks']


def make_model(config, arm):
    """Model for any registered arm: LoopScreen, token-level DOT or DOT sandwich."""
    spec = SPECS[arm]
    if spec.get('full'):  # f19: full published looped methods
        from .full_methods import make_full_model
        return make_full_model(config, arm, spec)
    if spec.get('dotrec'):  # L24: recurrent DOT (fair recurrent-depth counterpart of Huginn); L27: the full cycling DOT
        from .dot_recurrent import DotCycle, DotPair, DotRecurrent
        kind = dict(cycle3=DotCycle, pair=DotPair).get(spec['dotrec'].get('layout'), DotRecurrent)
        model = kind(config, arm, spec)
        if spec.get('dc'):  # R30 (user, 28 Dec): DC-DOT draft / commit phases (scripts/dc_dot.py), installed by hooks here
            # so training and every evaluation stage (make_model + load_state_dict) get the same model.dc parameters
            import torch
            from scripts.dc_dot import install_dc
            probe = torch.arange(32).remainder(97).view(2, 16)
            install_dc(model, spec['dc']['kind'], probe, native_path(arm), rank=int(spec['dc'].get('rank', 32)),
                       fused=bool(spec['dc'].get('fused', False)))
        if spec.get('dbf'):  # R31 (Gemini 02 design 1, pending the council): DBF-DOT dual-bus sub-layer fork
            import torch
            from scripts.dbf_dot import install_dbf
            probe = torch.arange(32).remainder(97).view(2, 16)
            install_dbf(model, spec['dbf']['kind'], probe, native_path(arm))
        if spec.get('link'):  # R39 (council R39): SBR / ASM inter-loop links on the T_in anchor (scripts/r39_links.py)
            from scripts.r39_links import install_link
            install_link(model, spec['link']['kind'], rank=int(spec['link'].get('rank', 32)))
        if spec.get('r45'):  # R45 (council R45): cross-token links between loops inside attention (scripts/r45_links.py)
            from scripts.r45_links import install_r45
            install_r45(model, spec['r45'])
        if spec.get('dra'):  # DRA (docs/DOT_ADAPTIVE_REENTRY_ANCHOR_20261231.md): adaptive re-entry anchor from pass 2
            from scripts.dra_links import install_dra
            install_dra(model, spec['dra'])
        if spec.get('wca'):  # R52 WCA-DOT (scripts/wca_links.py): block-budget schedule, codec, reordered paths
            from scripts.wca_links import install_wca
            install_wca(model, spec['wca'])
        return model
    if spec.get('schedule'):
        if spec.get('shared'):
            from .shared_heads import SharedHeadSchedule
            return SharedHeadSchedule(config, arm, spec)
        from .loop_baselines import BlockSchedule
        return BlockSchedule(config, arm, spec)
    if spec.get('dot'):
        from .dot_token import DotToken
        return DotToken(config, arm, spec)
    if spec.get('sandwich'):
        if spec['sandwich']['mode'] == 'stop':
            from .dot_stop_sandwich import DotSandwichStop
            return DotSandwichStop(config, arm, spec)
        from .dot_sandwich import DotSandwich
        return DotSandwich(config, arm, spec)
    return LoopScreen(config, arm)


def native_path(arm):
    return NATIVE8 if SPECS[arm]['blocks'] == 8 else NATIVE4


class LoopScreen(EmbeddingAnchor):
    def __init__(self, config, arm):
        super().__init__(config)  # identical base init (embed, B0..B3, head) for every arm
        if arm not in SPECS:
            raise ValueError('Unknown screen arm')
        self.arm = arm
        self.spec = SPECS[arm]
        self.passes = 3
        self.memory_enabled = True
        self.token_passes = None  # per-token pass targets (token-var arms, training only)
        d = config.d
        if self.spec['blocks'] == 8:
            bc = BlockConfig(d=d, heads=config.heads, kv_heads=config.kv_heads,
                             head_dim=config.head_dim, ff=config.ff)
            extra = [Block(bc, True) for _ in range(4)]
            for block in extra:
                for module in block.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.normal_(module.weight, std=.02)
            self.blocks.extend(extra)
        self.huginn_block = bool(self.spec.get('huginn_block')) and self.spec['mix'] == 'residual'
        if self.huginn_block:  # f23: Huginn's sandwich norms in every block (+ sqrt(d) embedding scale); DOT arms
            from efficient_llm.dot_pool.model import enable_sandwich  # (mix 'sandwich') apply it in their own class
            if self.spec['loop']:
                raise ValueError('huginn_block is defined for the plain residual stack')
            for block in self.blocks:
                enable_sandwich(block, d)
        if self.spec.get('ff'):  # f16 control: a wider FFN in every block (fresh init), to match a compute budget
            from efficient_llm.dot_pool.model import MLP as _MLP
            for block in self.blocks:
                block.mlp = _MLP(d, self.spec['ff'])
                for module in block.mlp.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.normal_(module.weight, std=.02)
        if self.spec['loop'] == 'memory':
            self.memory_query = nn.Parameter(torch.zeros(2, d))
            self.memory_gain = nn.Parameter(torch.zeros(2, d))
        if self.spec['loop'] == 'gated':
            self.message_gate = nn.Parameter(torch.zeros(d))  # closed at init: every pass = one pass
        if self.spec['mix'] == 'attnres':
            # one pseudo-query per stored (block, sublayer), shared across loop passes, plus readout
            self.attnres_query = nn.Parameter(torch.zeros(2 * self.spec['blocks'] + 1, d))
        if self.spec.get('attnres_t'):  # f18: DOT's narrow MLP-only T as an extra AttnRes sublayer at every step
            from efficient_llm.dot_pool.model import MLP, RMSNorm
            if self.spec['mix'] != 'attnres':
                raise ValueError('attnres_t is an option of the AttnRes arms')
            n_t = len(self.application_order(NATIVE8 if self.spec['blocks'] == 8 else NATIVE4)) + 1
            self.t_norm, self.t_mlp = RMSNorm(d), MLP(d, self.spec['attnres_t'])
            for module in self.t_mlp.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=.02)
            self.t_query = nn.Parameter(torch.zeros(n_t, d))  # one AttnRes query per T position (later reuse last)
        if self.spec.get('dyn'):
            # q_l(t) = w_l + B_l A_l RMSNorm(latest source at t); B zero-init, so training starts as AttnRes
            n = 2 * self.spec['blocks'] + 1
            self.attnres_dyn_a = nn.Parameter(torch.randn(n, d, DYN_RANK) / math.sqrt(d))
            self.attnres_dyn_b = nn.Parameter(torch.zeros(n, DYN_RANK, d))
        self.aux = None
        self.moe_trace = None  # set to {} to record top-k expert indices per (block, application)
        if self.spec.get('moe'):
            from efficient_llm.dot_pool.model import MLP
            k, ff = self.moe_k, config.ff // self.spec.get('moe_ffdiv', MOE_FF_DIV)
            self.moe_experts = nn.ModuleDict({str(i): nn.ModuleList(MLP(d, ff) for _ in range(k)) for i in self.spec['moe']})
            for module in self.moe_experts.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=.02)
            # small random router init: no exact top-k ties (CPU/GPU tie-breaking could differ)
            self.moe_router = nn.ParameterDict({str(i): nn.Parameter(torch.randn(k, d) * .02) for i in self.spec['moe']})
            for i in self.spec['moe']:
                self.register_buffer(f'moe_usage_{i}', torch.full((k,), 1. / k))
            # extra parameters are created after the base MoE ones, so base MoE arms keep their init
            for i in self.spec['moe']:
                for p in range(1, self.spec.get('moe_pass', 1)):
                    self.moe_router[f'{i}_p{p}'] = nn.Parameter(torch.randn(k, d) * .02)
            if self.spec.get('moe_shared'):
                self.moe_shared = nn.ModuleDict({str(i): MLP(d, config.ff // 2) for i in self.spec['moe']})
                for module in self.moe_shared.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.normal_(module.weight, std=.02)

    @property
    def moe_k(self):
        return self.spec.get('moe_k', MOE_EXPERTS)

    @property
    def moe_top(self):
        return self.spec.get('moe_top', MOE_TOP)

    # ---- shared helpers -------------------------------------------------
    def _guard(self, x):
        from .embedding_anchor_runtime import anchor_device
        if x.device.type != anchor_device() or self.embed.weight.device.type != anchor_device():
            raise RuntimeError('Explicit matching anchor device scope required')
        if x.ndim != 2 or not 1 <= x.shape[1] <= self.c.length:
            raise ValueError('Invalid token matrix')

    def _check_path(self, path):
        path = tuple(path)
        expected = set(range(self.spec['blocks']))
        if set(path) != expected or len(path) != len(expected):
            raise ValueError('Path must be a permutation of all stored blocks')
        if self.spec['loop'] and (path[0], path[3]) != (0, 3):
            raise ValueError('Loop arms keep prelude 0 and coda 3 fixed')
        if self.spec['loop'] and not 1 <= self.passes <= 16:
            raise ValueError('Pass count outside supported range')
        return path

    def read_memory(self, h, sources, identity):
        # Identical to anchor_loop.LoopAnchor.read_memory (completed long-loop study).
        values = torch.stack([F.rms_norm(v.float(), (self.c.d,), eps=1e-6) for v in sources], dim=-2)
        q = self.memory_query[identity - 1]
        weights = torch.softmax((values * q).sum(dim=-1) / math.sqrt(self.c.d), dim=-1)
        message = (values * weights.unsqueeze(-1)).sum(dim=-2)
        scale = (h.float().square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        return h + scale * self.memory_gain[identity - 1].tanh() * message

    def _attnres_mix(self, sources, index, query=None):
        """Kimi AttnRes: softmax over depth of w^T RMSNorm(v_i), w zero-init -> uniform mean."""
        values = torch.stack(sources, dim=0)
        keys = F.rms_norm(values.float(), (self.c.d,), eps=1e-6)
        if query is not None:  # an explicit query (the f18 T sublayer), no dynamic part
            weights = torch.softmax((keys * query.float()).sum(-1), dim=0).to(values.dtype)
            return (weights.unsqueeze(-1) * values).sum(0)
        query = self.attnres_query[index].float()
        if self.spec.get('dyn'):
            state = keys[-1]  # RMSNorm of the latest source at each token
            delta = (state @ self.attnres_dyn_a[index].float()) @ self.attnres_dyn_b[index].float()
            query = query + (DYN_BOUND * torch.tanh(delta) if self.spec['dyn'] == 'tanh' else delta)
        logits = (keys * query).sum(-1)
        weights = torch.softmax(logits, dim=0).to(values.dtype)
        return (weights.unsqueeze(-1) * values).sum(0)

    def _mlp(self, identity, u, application=0):
        if not self.spec.get('moe') or identity not in self.spec['moe']:
            return self.blocks[identity].mlp(u)
        experts, k, top = self.moe_experts[str(identity)], self.moe_k, self.moe_top
        key = str(identity)
        if self.spec.get('moe_pass') and application:  # per-pass router; extra eval passes reuse the last one
            key = f"{identity}_p{min(application, self.spec['moe_pass'] - 1)}"
        probs = torch.softmax(F.rms_norm(u.float(), (self.c.d,), eps=1e-6) @ self.moe_router[key].float().t(), -1)
        value, index = probs.topk(top, -1)
        value = value / value.sum(-1, keepdim=True)  # Mixtral: renormalized over the chosen experts
        weights = sum(F.one_hot(index[..., j], k).to(probs.dtype) * value[..., j:j + 1] for j in range(top))
        out = sum(weights[..., i:i + 1].to(u.dtype) * experts[i](u) for i in range(k))  # exact top-k
        if self.spec.get('moe_shared'):
            out = out + self.moe_shared[str(identity)](u)
        if self.moe_trace is not None:
            self.moe_trace.setdefault(identity, []).append(index.detach())
        if self.training and torch.is_grad_enabled():
            frac = sum(F.one_hot(index[..., j], k).float() for j in range(top)).reshape(-1, k).mean(0) / top
            with torch.no_grad():
                usage = getattr(self, f'moe_usage_{identity}')
                usage.mul_(.95).add_(.05 * frac)
            balance = MOE_BALANCE * k * (frac.detach() * probs.reshape(-1, k).mean(0)).sum()
            self.aux = balance if self.aux is None else self.aux + balance
        return out

    def _block(self, identity, h, pos, seg):
        if not self.spec.get('moe') or identity not in self.spec['moe']:
            return self.blocks[identity](h, pos, seg)
        block = self.blocks[identity]
        h = block.attention(h, pos, seg)
        return h + self._mlp(identity, block.post_attention_layernorm(h))

    def application_order(self, path):
        """Stored block identities in execution order (loops unrolled)."""
        if not self.spec['loop']:
            return tuple(path)
        return (path[0], *(path[1:3] * self.passes), path[3])

    # ---- forward ----------------------------------------------------------
    def hidden(self, x, path, *, alpha=1., donor=None, skip=None):
        if alpha != 1. or donor is not None or skip is not None:
            raise ValueError('Screen arms take no anchor, donor or skip options')
        if self.token_passes is not None:
            from .loop_stop import halted_hidden
            targets = self.token_passes
            if targets.shape != x.shape:
                raise ValueError('token_passes must match the token matrix')
            return halted_hidden(self, x, path, int(targets.max()), lambda k, s: targets <= k)[0]
        self._guard(x)
        path = self._check_path(path)
        self.aux = None
        pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
        seg = None  # one sequence per row (no packed documents in this input)
        e = self.embed(x)
        if self.huginn_block or (self.spec.get('emb_sqrt_d') and self.spec['mix'] == 'residual' and not self.spec['loop']):
            e = e * math.sqrt(self.c.d)  # L18: dense8 + sqrt(d) alone, the fair dense control for the DOT-native arms
        if self.spec['mix'] == 'attnres':
            return self._attnres_hidden(e, self.application_order(path), pos, seg)
        if not self.spec['loop']:
            h = e
            for identity in path:
                h = self._block(identity, h, pos, seg)
            return h
        prelude = self.blocks[path[0]](e, pos, seg)
        core = path[1:3]
        if self.spec['loop'] == 'gated':
            message = None
            for _ in range(self.passes):
                h = prelude if message is None else prelude + self.message_gate * (message - prelude)
                for identity in core:
                    h = self.blocks[identity](h, pos, seg)
                message = h
            return self.blocks[path[3]](message, pos, seg)
        h = prelude
        previous = ()
        for _ in range(self.passes):
            current = []
            for identity in core:
                if self.spec['loop'] == 'memory' and self.memory_enabled:
                    h = self.read_memory(h, (e, prelude, *previous), identity)
                h = self.blocks[identity](h, pos, seg)
                current.append(h)
            previous = tuple(current)
        return self.blocks[path[3]](h, pos, seg)

    def _attnres_hidden(self, e, order, pos, seg):
        sources = [e]
        seen = {}
        t_on = self.spec.get('attnres_t')

        def t_step(i):  # DOT T: x = mix(sources), then the narrow MLP's output becomes a new source
            x = self._attnres_mix(sources, None, self.t_query[min(i, self.t_query.shape[0] - 1)])
            sources.append(self.t_mlp(self.t_norm(x)))

        for i, identity in enumerate(order):
            if t_on:
                t_step(i)
            block = self.blocks[identity]
            x = self._attnres_mix(sources, 2 * identity)
            sources.append(block.self_attn(block.input_layernorm(x), pos, seg))
            x = self._attnres_mix(sources, 2 * identity + 1)
            application = seen.get(identity, 0)
            seen[identity] = application + 1
            sources.append(self._mlp(identity, block.post_attention_layernorm(x), application))
        if t_on:
            t_step(len(order))
        return self._attnres_mix(sources, 2 * self.spec['blocks'])

# every spec must be in STEPS / LOOP_ARMS (L148 lesson, 5 Dec: specs appended after these tables crashed every fit)
if set(STEPS) != set(SPECS):
    raise RuntimeError(f'specs defined after STEPS: {sorted(set(SPECS) - set(STEPS))[:5]}')

