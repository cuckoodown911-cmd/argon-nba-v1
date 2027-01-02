"""Phase 1.5 凍結超參數（僅由 2023-24 校準集推導，經 2024-25 + 2025-26 共 2,643 場樣本外盲測驗證）.

實盤紙上巡邏直接載入本模組之凍結參數，無需每次巡邏重跑三季網格校準。
"""

from __future__ import annotations

from argon_nba.layer3_simulator import SimulatorCalibration
from argon_nba.layer4_decision import Layer4Config

# Layer 1 凍結設定
FROZEN_L1_HALF_LIFE_DAYS: float = 40.0
FROZEN_L1_BASELINE_HALF_LIFE_DAYS: float = 11.0
FROZEN_L1_RIDGE_EFF: float = 4.0
FROZEN_L1_RIDGE_PACE: float = 6.0

# Layer 2 凍結設定
FROZEN_L2_PLAYER_HALF_LIFE_DAYS: float = 38.0

# Layer 3 凍結校準參數（來源：2023-24 賽季 1,069 場驗證殘差）
FROZEN_SIMULATOR_CALIBRATION = SimulatorCalibration(
    ridge_eff_selected=4.0,
    margin_alpha=-0.5787,
    margin_beta=1.1384,
    total_reg_alpha=0.474,
    sigma_margin_base=14.09,
    sigma_total_reg_base=17.56,
    pace_sigma_exp=0.30,
    win_sigma_scale=0.92,
    corr_margin_total=-0.014,
    playoff_pace_delta=-3.75,
    playoff_ortg_delta=-2.02,
    playin_pace_delta=-0.64,
    playin_ortg_delta=-2.44,
    close_game_threshold=3.5,
    tie_concentration_close=1.97,
    second_ot_cond_prob=0.146,
)

# Layer 4 凍結決策與護盾參數
FROZEN_LAYER4_CONFIG = Layer4Config(
    hkjc_decimal_odds=1.88,
    us_benchmark_odds=1.909091,
    model_weight_spread=0.02,
    model_weight_total=0.16,
    steam_logit_per_pt_spread=0.018,
    steam_logit_per_pt_total=0.014,
    min_ev_threshold=0.02,
    solo_model_ev_cap=0.08,
    ev_cap_max=0.12,
    injury_steam_ev_cap_max=0.18,
    normal_max_div_spread=6.5,
    normal_max_div_total=9.0,
    injury_max_div_spread=12.0,
    injury_max_div_total=15.0,
    drift_against_veto_pts=0.5,
    require_steam_resonance=False,
)
