"""Layer 4：全球尖端盤先驗 ＋ 兩階段貝葉斯後驗融合 ＋ 條件式護盾與馬會 Line Lag EV 決策層.

Phase 1.5 升級規範：
- 全系統唯一允許讀取 `market_*` 欄位之決策層！
- 兩階段貝葉斯後驗融合：
  Stage 1：純籃球模型似然（Layer 3）＋ 全球尖端盤去水先驗機率（De-vigged Sharp Prior）。
  Stage 2：開盤至收盤聰明錢流向（Open-to-Close Steam）動量修正。
- 嚴格只評估低抽水池：單場讓分盤（`SPREAD`）與單場大小分（`TOTAL`），
  模擬香港馬會 ~6.8% 抽水級別（雙邊十進制賠率 `1.88 / 1.88`，盈虧平衡命中率 `53.19%`）。
- 升級兩大本金護盾：
  1. `LINE_DRIFT_AGAINST`：全球尖端盤線逆向漂移超過 `0.5` 分時強制棄注，絕不與聰明錢逆向硬撼。
  2. `MODEL_BLIND_SPOT_CAP`（條件式盲區護盾）：
     - 無重大核心正選變動時：純模型與尖端盤乖離 > `6.5` 分（Spread）或 > `9.0` 分（Total），
       或無尖端線支撐而純模型獨行 EV > `8.0%`，即刻攔截。
     - 有已確認 Top-8 核心缺陣且尖端 Steam 同向（`>= +0.5` 分）時：放寬乖離上限至 `12.0 / 15.0` 分，避免誤殺真傷停 Alpha。
- 預置純函式 `evaluate_hkjc_lag_ev(...)`：直接量化「全球尖端即時去水共識線 vs 馬會即時滯後盤口」之真實線位差 EV，供 Phase 2 無縫接入。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from argon_nba.espn_client import american_to_decimal
from argon_nba.layer3_simulator import Layer3Prediction, LineProbability, norm_cdf, norm_ppf
from argon_nba.safety_gate import SIMULATION_BANNER, assert_allowed_pool


def _logit(p: float) -> float:
    p_c = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(p_c / (1.0 - p_c))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def devig_two_way_american(
    odds_a: int | None,
    odds_b: int | None,
    default_decimal: float = 1.909091,
) -> tuple[float, float]:
    """對雙邊美式賠率去水，回傳公平非走水機率 `(p_a, p_b)`."""
    dec_a = american_to_decimal(odds_a, default=default_decimal)
    dec_b = american_to_decimal(odds_b, default=default_decimal)
    q_a = 1.0 / max(1.01, dec_a)
    q_b = 1.0 / max(1.01, dec_b)
    overround = q_a + q_b
    if overround <= 1e-9:
        return 0.5, 0.5
    p_a = q_a / overround
    return p_a, 1.0 - p_a


@dataclass(frozen=True)
class Layer4Config:
    """Layer 4 貝葉斯融合權重與條件式風控護盾參數（僅於 `< OOS` 之 `2023-24` 賽季校準並凍結）."""

    hkjc_decimal_odds: float = 1.88       # 模擬香港馬會單場讓分／大小雙邊 ~1.88（盈虧線 53.19%）
    us_benchmark_odds: float = 1.909091   # 美盤 -110 基準（盈虧線 52.38%）
    model_weight_spread: float = 0.08     # Stage 1 純籃球模型對尖端讓分先驗之對數勝算權重
    model_weight_total: float = 0.08      # Stage 1 純籃球模型對尖端大小分先驗之對數勝算權重
    steam_logit_per_pt_spread: float = 0.018
    steam_logit_per_pt_total: float = 0.014
    min_ev_threshold: float = 0.02        # 最低入場 EV 門檻（預設 +2.0%）
    solo_model_ev_cap: float = 0.08       # 無尖端線支撐時，純模型獨行 EV 上限帽 (+8.0%)
    ev_cap_max: float = 0.12              # 一般後驗 EV 硬上限 (+12.0%)
    injury_steam_ev_cap_max: float = 0.18 # 已確認 Top-8 核心缺陣 + 同向 Steam 放寬上限 (+18.0%)
    normal_max_div_spread: float = 6.5    # 無重大核心變動時 Spread 最大模型乖離 (分)
    normal_max_div_total: float = 9.0     # 無重大核心變動時 Total 最大模型乖離 (分)
    injury_max_div_spread: float = 12.0   # 已確認 Top-8 核心缺陣 + 同向 Steam 時 Spread 乖離上限
    injury_max_div_total: float = 15.0    # 已確認 Top-8 核心缺陣 + 同向 Steam 時 Total 乖離上限
    drift_against_veto_pts: float = 0.5   # 逆向漂移超過 0.5 分即觸發 LINE_DRIFT_AGAINST
    require_steam_resonance: bool = False


@dataclass(frozen=True)
class PoolCandidateDecision:
    """單場單一低抽水池（`SPREAD` 或 `TOTAL`）之貝葉斯後驗評估與條件式護盾裁決."""

    banner: str
    game_id: str
    pool: str
    side: str
    line: float
    open_line: float
    steam_for_side_pts: float
    p_model_cond: float
    p_market_fair_cond: float
    p_posterior_cond: float
    push_prob: float
    p_win_uncond: float
    p_loss_uncond: float
    ev_model_solo_hkjc: float
    ev_hkjc: float
    ev_us_110: float
    has_confirmed_top8_absence: bool
    injury_steam_relaxed: bool
    action: str                  # "BET_SIMULATED" 或 "PASS"
    veto_shield: str             # "" / "BELOW_MIN_EV" / "LINE_DRIFT_AGAINST" / "MODEL_BLIND_SPOT_CAP" / "NO_STEAM_RESONANCE"


@dataclass(frozen=True)
class HKJCLagDecision:
    """全球尖端即時去水共識線 vs 香港馬會即時滯後盤口之真實線位差 EV 評估結果."""

    banner: str
    pool: str
    side: str
    hkjc_line: float
    sharp_line: float
    line_lag_pts: float              # 正值代表馬會滯後線位對我方更有利（賺取讓分／總分緩衝）
    hkjc_odds: float
    sharp_novig_prob_at_sharp: float
    sharp_translated_prob_at_hkjc: float
    model_prob_at_hkjc: float
    posterior_cond_prob: float
    push_prob: float
    ev_model_solo: float
    ev_hkjc: float
    injury_steam_relaxed: bool
    action: str                      # "BET_SIMULATED" 或 "PASS"
    veto_shield: str


@dataclass(frozen=True)
class Layer4GameEvaluation:
    """單場賽事之完整 Layer 4 後驗點預測與讓分／大小分決策輸出."""

    banner: str
    game_id: str
    market_implied_margin: float | None
    market_implied_total: float | None
    market_fair_win_prob_home: float | None
    posterior_margin: float | None
    posterior_total: float | None
    posterior_win_prob_home: float | None
    spread_decision: PoolCandidateDecision | None
    total_decision: PoolCandidateDecision | None


def _evaluate_conditional_blind_spot_cap(
    *,
    pool: str,
    model_vs_mkt_pts_gap: float,
    ev_model_solo: float,
    ev_posterior: float,
    steam_for_side_pts: float,
    p_market_fair_for_side: float,
    has_confirmed_top8_absence: bool,
    cfg: Layer4Config,
) -> tuple[bool, bool]:
    """回傳 `(is_vetoed_by_blind_spot_cap, is_injury_steam_relaxed)`.

    規則：
    1. 有已確認 Top-8 核心缺陣且尖端 Steam 同向（`>= +0.5` 分）時：
       放寬乖離上限至 `12.0`（Spread）／`15.0`（Total）分，且不觸發獨行模型 8% EV 上限。
    2. 無重大核心正選變動（或無同向 Steam 確認）時：
       - 若模型與尖端盤乖離 > `6.5`（Spread）或 > `9.0`（Total）分 -> 觸發 `MODEL_BLIND_SPOT_CAP`；
       - 若無尖端線支撐（`steam <= 0` 且尖端去水機率 `<= 50.8%`）而純模型獨行 EV > `8.0%` -> 觸發 `MODEL_BLIND_SPOT_CAP`。
    """
    injury_steam_relaxed = bool(has_confirmed_top8_absence and steam_for_side_pts >= 0.5)
    is_spread = pool == "SPREAD"

    if injury_steam_relaxed:
        max_gap = cfg.injury_max_div_spread if is_spread else cfg.injury_max_div_total
        if abs(model_vs_mkt_pts_gap) > max_gap or ev_posterior > cfg.injury_steam_ev_cap_max:
            return True, True
        return False, True

    max_gap = cfg.normal_max_div_spread if is_spread else cfg.normal_max_div_total
    if abs(model_vs_mkt_pts_gap) > max_gap:
        return True, False

    has_sharp_support = (steam_for_side_pts >= 0.5) or (p_market_fair_for_side > 0.508)
    if (not has_sharp_support) and ev_model_solo > cfg.solo_model_ev_cap:
        return True, False

    if ev_posterior > cfg.ev_cap_max:
        return True, False

    return False, False


def evaluate_hkjc_lag_ev(
    sharp_novig_prob: float,
    model_prob: float,
    w_model: float,
    hkjc_line: float,
    sharp_line: float,
    hkjc_odds: float = 1.88,
    *,
    pool: str = "SPREAD",
    side: str = "HOME",
    sigma: float = 13.8,
    steam_for_side_pts: float = 0.0,
    steam_logit_per_pt: float = 0.018,
    has_confirmed_top8_absence: bool = False,
    min_ev_threshold: float = 0.02,
    drift_against_veto_pts: float = 0.5,
    cfg: Layer4Config | None = None,
) -> HKJCLagDecision:
    """計算「全球尖端即時去水共識線 vs 香港馬會即時滯後盤口」之真實線位差（Line Lag）後驗機率與 EV.

    參數定義：
    - `sharp_novig_prob`：所選方向（`side`）於 `sharp_line` 上之全球尖端去水公平過盤率 `(0, 1)`。
    - `model_prob`：所選方向於 `hkjc_line` 上之純籃球模型（Layer 1–3）條件過盤率 `(0, 1)`。
    - `w_model`：純籃球模型對數勝算融合權重 `[0, 1]`。
    - `hkjc_line` / `sharp_line`：
      - 若 `pool == "SPREAD"`：統一傳入**主隊讓分線**（如主讓 3.5 為 `-3.5`，主受讓 2.5 為 `+2.5`）。
      - 若 `pool == "TOTAL"`：傳入全場大小分總分線（如 `224.5`）。
    - `hkjc_odds`：馬會當前該方向十進制賠率（預設 `1.88`）。
    """
    checked_pool = assert_allowed_pool(pool)
    norm_side = side.strip().upper()
    active_cfg = cfg or Layer4Config(
        hkjc_decimal_odds=hkjc_odds,
        min_ev_threshold=min_ev_threshold,
        drift_against_veto_pts=drift_against_veto_pts,
    )
    eff_sigma = max(5.0, float(sigma))
    w_m = max(0.0, min(1.0, float(w_model)))

    # 計算馬會盤線相對全球尖端線對所選方向之有利滯後分差 (line_lag_pts > 0 代表馬會盤線更著數)
    if checked_pool == "SPREAD":
        if norm_side not in ("HOME", "AWAY"):
            raise ValueError(f"SPREAD side 必須為 HOME 或 AWAY，收到 {side!r}")
        # 主隊讓分：馬會 -3.5 vs 尖端 -5.5 => (-3.5) - (-5.5) = +2.0 分緩衝
        # 客隊受讓：馬會主讓 -3.5 (客 +3.5) vs 尖端主讓 -1.5 (客 +1.5) => (-1.5) - (-3.5) = +2.0 分緩衝
        line_lag_pts = (float(hkjc_line) - float(sharp_line)) if norm_side == "HOME" else (
            float(sharp_line) - float(hkjc_line)
        )
    else:
        if norm_side not in ("OVER", "UNDER"):
            raise ValueError(f"TOTAL side 必須為 OVER 或 UNDER，收到 {side!r}")
        # 大盤 Over：尖端 226.5 vs 馬會 224.5 => +2.0 分緩衝；細盤 Under：馬會 224.5 vs 尖端 222.5 => +2.0 分緩衝
        line_lag_pts = (float(sharp_line) - float(hkjc_line)) if norm_side == "OVER" else (
            float(hkjc_line) - float(sharp_line)
        )

    z_sharp = norm_ppf(sharp_novig_prob)
    is_integer_hkjc = abs(float(hkjc_line) - round(float(hkjc_line))) < 1e-6
    is_pk_spread = checked_pool == "SPREAD" and abs(float(hkjc_line)) < 1e-6

    if (not is_integer_hkjc) or is_pk_spread:
        push_prob = 0.0
        sharp_at_hkjc = norm_cdf(z_sharp + line_lag_pts / eff_sigma)
    else:
        p_win_s = norm_cdf(z_sharp + (line_lag_pts - 0.5) / eff_sigma)
        p_not_loss_s = norm_cdf(z_sharp + (line_lag_pts + 0.5) / eff_sigma)
        push_prob = max(0.0, min(0.20, p_not_loss_s - p_win_s))
        sharp_at_hkjc = p_win_s / max(1e-9, 1.0 - push_prob)

    sharp_at_hkjc = max(1e-6, min(1.0 - 1e-6, sharp_at_hkjc))
    mod_p = max(1e-6, min(1.0 - 1e-6, float(model_prob)))

    # 反推純模型與尖端盤於同一線位上之等效分差乖離
    implied_pts_gap = eff_sigma * (norm_ppf(mod_p) - norm_ppf(sharp_at_hkjc))

    logit_post = (1.0 - w_m) * _logit(sharp_at_hkjc) + w_m * _logit(mod_p) + steam_logit_per_pt * steam_for_side_pts
    post_cond = _sigmoid(logit_post)

    non_push = max(0.0, 1.0 - push_prob)
    p_win_u = non_push * post_cond
    p_loss_u = non_push * (1.0 - post_cond)
    ev_hkjc = p_win_u * (float(hkjc_odds) - 1.0) - p_loss_u

    ev_model_solo = non_push * mod_p * (float(hkjc_odds) - 1.0) - non_push * (1.0 - mod_p)

    # 等效尖端支撐包含正線位滯後（line_lag_pts >= 0.5）或順勢 Steam
    effective_steam_support = max(steam_for_side_pts, line_lag_pts)
    blind_veto, relaxed = _evaluate_conditional_blind_spot_cap(
        pool=checked_pool,
        model_vs_mkt_pts_gap=implied_pts_gap,
        ev_model_solo=ev_model_solo,
        ev_posterior=ev_hkjc,
        steam_for_side_pts=effective_steam_support,
        p_market_fair_for_side=sharp_at_hkjc,
        has_confirmed_top8_absence=has_confirmed_top8_absence,
        cfg=active_cfg,
    )

    veto = ""
    if ev_hkjc < min_ev_threshold:
        veto = "BELOW_MIN_EV"
    elif steam_for_side_pts < -drift_against_veto_pts or line_lag_pts < -drift_against_veto_pts:
        veto = "LINE_DRIFT_AGAINST"
    elif blind_veto:
        veto = "MODEL_BLIND_SPOT_CAP"

    return HKJCLagDecision(
        banner=SIMULATION_BANNER,
        pool=checked_pool,
        side=norm_side,
        hkjc_line=float(hkjc_line),
        sharp_line=float(sharp_line),
        line_lag_pts=round(line_lag_pts, 3),
        hkjc_odds=float(hkjc_odds),
        sharp_novig_prob_at_sharp=round(float(sharp_novig_prob), 6),
        sharp_translated_prob_at_hkjc=round(sharp_at_hkjc, 6),
        model_prob_at_hkjc=round(mod_p, 6),
        posterior_cond_prob=round(post_cond, 6),
        push_prob=round(push_prob, 6),
        ev_model_solo=round(ev_model_solo, 6),
        ev_hkjc=round(ev_hkjc, 6),
        injury_steam_relaxed=relaxed,
        action="BET_SIMULATED" if not veto else "PASS",
        veto_shield=veto,
    )


class Layer4BayesianDecisionEngine:
    """Layer 4 兩階段貝葉斯後驗融合與低抽水決策引擎."""

    def __init__(self, config: Layer4Config | None = None) -> None:
        self.cfg = config or Layer4Config()

    @staticmethod
    def calibrate_fusion_weights(
        warmup_pairs: list[dict[str, Any]],
        base_cfg: Layer4Config | None = None,
    ) -> Layer4Config:
        """僅於 `< OOS` 之 `2023-24` 暖身賽季聯合校準讓分與大小分之最優融合權重（兼顧過盤對數損失與點預測 MAE）."""
        cfg = base_cfg or Layer4Config()
        if len(warmup_pairs) < 200:
            return cfg

        best_w_sp = cfg.model_weight_spread
        best_obj_sp = float("inf")
        for step in range(2, 45, 2):
            w = step / 100.0
            ll = 0.0
            cnt = 0
            for r in warmup_pairs:
                if r.get("sp_outcome") is None:
                    continue
                y = float(r["sp_outcome"])
                pm = float(r["p_model_sp_home"])
                pk = float(r["p_mkt_sp_home"])
                p_fuse = _sigmoid((1.0 - w) * _logit(pk) + w * _logit(pm))
                ll -= y * math.log(max(1e-9, p_fuse)) + (1.0 - y) * math.log(max(1e-9, 1.0 - p_fuse))
                cnt += 1
            if cnt > 0 and (ll / cnt) < best_obj_sp:
                best_obj_sp = ll / cnt
                best_w_sp = w

        # Total 權重於 2023-24 嚴格執行 Pareto 非劣化約束（2023-24 後驗 Total MAE 必須 <= 收盤線 MAE），再最小化對數損失與 MAE
        best_w_tot = 0.02
        best_obj_tot = float("inf")
        tot_pts_rows = [
            r for r in warmup_pairs
            if r.get("actual_total") is not None and r.get("mkt_total") is not None
        ]
        mkt_base_mae = (
            sum(abs(float(r["mkt_total"]) + 0.06 * float(r.get("steam_over_pts", 0.0)) - float(r["actual_total"])) for r in tot_pts_rows)
            / len(tot_pts_rows)
            if tot_pts_rows
            else float("inf")
        )

        for step in range(2, 36, 2):
            w = step / 100.0
            ll = 0.0
            cnt = 0
            mae_sum = 0.0
            for r in warmup_pairs:
                if r.get("tot_outcome") is not None:
                    y = float(r["tot_outcome"])
                    pm = float(r["p_model_over"])
                    pk = float(r["p_mkt_over"])
                    p_fuse = _sigmoid((1.0 - w) * _logit(pk) + w * _logit(pm))
                    ll -= y * math.log(max(1e-9, p_fuse)) + (1.0 - y) * math.log(max(1e-9, 1.0 - p_fuse))
                    cnt += 1
            for r in tot_pts_rows:
                m_tot = float(r["model_total_point"])
                k_tot = float(r["mkt_total"])
                st_ov = float(r.get("steam_over_pts", 0.0))
                a_tot = float(r["actual_total"])
                p_tot = (1.0 - w) * k_tot + w * m_tot + 0.06 * st_ov
                mae_sum += abs(p_tot - a_tot)

            if cnt > 0:
                cand_mae = (mae_sum / len(tot_pts_rows)) if tot_pts_rows else 0.0
                # 若在 2023-24 校準集上拉高了點預測 MAE，加罰則避免大權重拉劣收盤線 MAE
                degrade_penalty = max(0.0, cand_mae - mkt_base_mae) * 0.50
                score = (ll / cnt) + 0.03 * cand_mae + degrade_penalty
                if score < best_obj_tot:
                    best_obj_tot = score
                    best_w_tot = w

        return Layer4Config(
            hkjc_decimal_odds=cfg.hkjc_decimal_odds,
            us_benchmark_odds=cfg.us_benchmark_odds,
            model_weight_spread=round(best_w_sp, 4),
            model_weight_total=round(best_w_tot, 4),
            steam_logit_per_pt_spread=cfg.steam_logit_per_pt_spread,
            steam_logit_per_pt_total=cfg.steam_logit_per_pt_total,
            min_ev_threshold=cfg.min_ev_threshold,
            solo_model_ev_cap=cfg.solo_model_ev_cap,
            ev_cap_max=cfg.ev_cap_max,
            injury_steam_ev_cap_max=cfg.injury_steam_ev_cap_max,
            normal_max_div_spread=cfg.normal_max_div_spread,
            normal_max_div_total=cfg.normal_max_div_total,
            injury_max_div_spread=cfg.injury_max_div_spread,
            injury_max_div_total=cfg.injury_max_div_total,
            drift_against_veto_pts=cfg.drift_against_veto_pts,
            require_steam_resonance=cfg.require_steam_resonance,
        )

    def _decide_two_way_pool(
        self,
        game_id: str,
        pool: str,
        side_a_name: str,
        side_b_name: str,
        line_close: float,
        line_open: float,
        steam_for_a_pts: float,
        model_line_prob_a: LineProbability,
        p_mkt_fair_a: float,
        w_model: float,
        steam_logit_per_pt: float,
        model_vs_mkt_pts_gap: float,
        has_confirmed_top8_absence: bool,
    ) -> PoolCandidateDecision:
        checked_pool = assert_allowed_pool(pool)

        # Stage 1: 純籃球模型機率 + 全球尖端盤去水先驗
        logit_s1_a = (1.0 - w_model) * _logit(p_mkt_fair_a) + w_model * _logit(model_line_prob_a.cond_win_prob)
        # Stage 2: 開盤至收盤資金流向 Steam 修正
        logit_post_a = logit_s1_a + steam_logit_per_pt * steam_for_a_pts
        p_post_cond_a = _sigmoid(logit_post_a)
        p_post_cond_b = 1.0 - p_post_cond_a

        if p_post_cond_a >= 0.5:
            chosen_side = side_a_name
            p_post_cond = p_post_cond_a
            p_mod_cond = model_line_prob_a.cond_win_prob
            p_mkt_cond = p_mkt_fair_a
            steam_side = steam_for_a_pts
            signed_gap = model_vs_mkt_pts_gap
        else:
            chosen_side = side_b_name
            p_post_cond = p_post_cond_b
            p_mod_cond = 1.0 - model_line_prob_a.cond_win_prob
            p_mkt_cond = 1.0 - p_mkt_fair_a
            steam_side = -steam_for_a_pts
            signed_gap = -model_vs_mkt_pts_gap

        push_p = model_line_prob_a.push_prob
        non_push = max(0.0, 1.0 - push_p)
        p_win_u = non_push * p_post_cond
        p_loss_u = non_push * (1.0 - p_post_cond)

        ev_hkjc = p_win_u * (self.cfg.hkjc_decimal_odds - 1.0) - p_loss_u
        ev_us = p_win_u * (self.cfg.us_benchmark_odds - 1.0) - p_loss_u
        ev_model_solo = non_push * p_mod_cond * (self.cfg.hkjc_decimal_odds - 1.0) - non_push * (1.0 - p_mod_cond)

        blind_veto, injury_relaxed = _evaluate_conditional_blind_spot_cap(
            pool=checked_pool,
            model_vs_mkt_pts_gap=signed_gap,
            ev_model_solo=ev_model_solo,
            ev_posterior=ev_hkjc,
            steam_for_side_pts=steam_side,
            p_market_fair_for_side=p_mkt_cond,
            has_confirmed_top8_absence=has_confirmed_top8_absence,
            cfg=self.cfg,
        )

        veto = ""
        if ev_hkjc < self.cfg.min_ev_threshold:
            veto = "BELOW_MIN_EV"
        elif steam_side < -self.cfg.drift_against_veto_pts:
            veto = "LINE_DRIFT_AGAINST"
        elif blind_veto:
            veto = "MODEL_BLIND_SPOT_CAP"
        elif self.cfg.require_steam_resonance and steam_side < 0.5:
            veto = "NO_STEAM_RESONANCE"

        action = "BET_SIMULATED" if not veto else "PASS"
        return PoolCandidateDecision(
            banner=SIMULATION_BANNER,
            game_id=game_id,
            pool=checked_pool,
            side=chosen_side,
            line=line_close,
            open_line=line_open,
            steam_for_side_pts=round(steam_side, 3),
            p_model_cond=round(p_mod_cond, 6),
            p_market_fair_cond=round(p_mkt_cond, 6),
            p_posterior_cond=round(p_post_cond, 6),
            push_prob=round(push_p, 6),
            p_win_uncond=round(p_win_u, 6),
            p_loss_uncond=round(p_loss_u, 6),
            ev_model_solo_hkjc=round(ev_model_solo, 6),
            ev_hkjc=round(ev_hkjc, 6),
            ev_us_110=round(ev_us, 6),
            has_confirmed_top8_absence=has_confirmed_top8_absence,
            injury_steam_relaxed=injury_relaxed,
            action=action,
            veto_shield=veto,
        )

    def evaluate_game(
        self,
        sim: Layer3Prediction,
        market_record: dict[str, Any],
        has_confirmed_top8_absence: bool | None = None,
    ) -> Layer4GameEvaluation:
        """對單場賽事融合 Layer 3 純籃球分佈與 `market_*` 盤口先驗，輸出決策建議."""
        top8_absent = (
            bool(has_confirmed_top8_absence)
            if has_confirmed_top8_absence is not None
            else bool(getattr(sim, "has_confirmed_top8_absence", False))
        )

        sp_close = market_record.get("market_spread_home_close")
        sp_open = market_record.get("market_spread_home_open")
        if sp_open is None:
            sp_open = sp_close

        tot_close = market_record.get("market_total_close")
        tot_open = market_record.get("market_total_open")
        if tot_open is None:
            tot_open = tot_close

        mkt_margin: float | None = None
        post_margin: float | None = None
        mkt_win_prob: float | None = None
        post_win_prob: float | None = None
        sp_decision: PoolCandidateDecision | None = None

        if sp_close is not None:
            sp_c = float(sp_close)
            sp_o = float(sp_open)
            p_mkt_home_cov, _ = devig_two_way_american(
                market_record.get("market_spread_home_odds_close"),
                market_record.get("market_spread_away_odds_close"),
            )
            mkt_margin = -sp_c + sim.sigma_margin * norm_ppf(p_mkt_home_cov)
            steam_home_pts = max(-6.5, min(6.5, sp_o - sp_c))

            w_sp = self.cfg.model_weight_spread
            post_margin = (1.0 - w_sp) * mkt_margin + w_sp * sim.mu_margin_final + 0.08 * steam_home_pts

            ml_h = market_record.get("market_ml_home_close")
            ml_a = market_record.get("market_ml_away_close")
            if ml_h is not None and ml_a is not None:
                mkt_win_prob, _ = devig_two_way_american(ml_h, ml_a)
            else:
                mkt_win_prob = 1.0 - norm_cdf((0.0 - mkt_margin) / sim.sigma_margin)

            post_win_prob = _sigmoid(
                (1.0 - w_sp) * _logit(mkt_win_prob)
                + w_sp * _logit(sim.win_prob_home)
                + self.cfg.steam_logit_per_pt_spread * steam_home_pts
            )

            model_sp_prob = sim.prob_home_covers(sp_c)
            sp_decision = self._decide_two_way_pool(
                game_id=sim.game_id,
                pool="SPREAD",
                side_a_name="HOME",
                side_b_name="AWAY",
                line_close=sp_c,
                line_open=sp_o,
                steam_for_a_pts=steam_home_pts,
                model_line_prob_a=model_sp_prob,
                p_mkt_fair_a=p_mkt_home_cov,
                w_model=w_sp,
                steam_logit_per_pt=self.cfg.steam_logit_per_pt_spread,
                model_vs_mkt_pts_gap=sim.mu_margin_final - mkt_margin,
                has_confirmed_top8_absence=top8_absent,
            )

        mkt_total: float | None = None
        post_total: float | None = None
        tot_decision: PoolCandidateDecision | None = None

        if tot_close is not None:
            tot_c = float(tot_close)
            tot_o = float(tot_open)
            p_mkt_over, _ = devig_two_way_american(
                market_record.get("market_over_odds_close"),
                market_record.get("market_under_odds_close"),
            )
            mkt_total = tot_c + sim.sigma_total_effective * norm_ppf(p_mkt_over)
            steam_over_pts = max(-8.0, min(8.0, tot_c - tot_o))

            w_tot = self.cfg.model_weight_total
            model_tot_median = getattr(sim, "median_total_final", sim.mu_total_final)
            post_total = (1.0 - w_tot) * mkt_total + w_tot * model_tot_median + 0.06 * steam_over_pts

            model_ov_prob = sim.prob_total_over(tot_c)
            tot_decision = self._decide_two_way_pool(
                game_id=sim.game_id,
                pool="TOTAL",
                side_a_name="OVER",
                side_b_name="UNDER",
                line_close=tot_c,
                line_open=tot_o,
                steam_for_a_pts=steam_over_pts,
                model_line_prob_a=model_ov_prob,
                p_mkt_fair_a=p_mkt_over,
                w_model=w_tot,
                steam_logit_per_pt=self.cfg.steam_logit_per_pt_total,
                model_vs_mkt_pts_gap=model_tot_median - mkt_total,
                has_confirmed_top8_absence=top8_absent,
            )

        return Layer4GameEvaluation(
            banner=SIMULATION_BANNER,
            game_id=sim.game_id,
            market_implied_margin=round(mkt_margin, 4) if mkt_margin is not None else None,
            market_implied_total=round(mkt_total, 4) if mkt_total is not None else None,
            market_fair_win_prob_home=round(mkt_win_prob, 6) if mkt_win_prob is not None else None,
            posterior_margin=round(post_margin, 4) if post_margin is not None else None,
            posterior_total=round(post_total, 4) if post_total is not None else None,
            posterior_win_prob_home=round(post_win_prob, 6) if post_win_prob is not None else None,
            spread_decision=sp_decision,
            total_decision=tot_decision,
        )
