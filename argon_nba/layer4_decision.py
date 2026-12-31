"""Layer 4：全球尖端盤先驗 ＋ 兩階段貝葉斯後驗融合 ＋ 馬會低抽水決策護盾層.

嚴格規範：
- 全系統唯一允許讀取 `market_*` 欄位之決策層！
- 兩階段貝葉斯後驗融合：
  Stage 1：純籃球模型似然（Layer 3）＋ 全球尖端盤去水先驗機率（De-vigged Sharp Prior）。
  Stage 2：開盤至收盤聰明錢流向（Open-to-Close Steam）動量修正。
- 嚴格只評估低抽水池：單場讓分盤（`SPREAD`）與單場大小分（`TOTAL`），
  模擬香港馬會 ~6.8% 抽水級別（雙邊十進制賠率 `1.88 / 1.88`，盈虧平衡命中率 `53.19%`；對照美盤 `-110` `52.38%`）。
- 永不買串關、永不買高抽水低水獨贏（由 `safety_gate.assert_allowed_pool` 硬性把關）。
- 內置兩大本金護盾：
  1. `LINE_DRIFT_AGAINST`：當全球尖端盤線逆向漂移超過容忍值時強制棄注，絕不與聰明錢逆向硬撼。
  2. `EV_CAP_WINNERS_CURSE`：設定 EV 上限帽與模型／市場最大乖離鎖，防範未公開更衣室傷停／擺爛之盲區偏差。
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
    """對雙邊美式賠率去水（Multiplicative / Power De-vig），回傳公平非走水機率 `(p_a, p_b)`."""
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
    """Layer 4 貝葉斯融合權重與風控護盾參數（僅於 `< OOS 測試期` 之 `2023-24` 賽季校準並凍結）."""

    hkjc_decimal_odds: float = 1.88       # 模擬香港馬會單場讓分／大小雙邊 ~1.88（盈虧線 53.19%）
    us_benchmark_odds: float = 1.909091   # 美盤 -110 基準（盈虧線 52.38%）
    model_weight_spread: float = 0.24     # Stage 1 純籃球模型對尖端讓分先驗之對數勝算權重
    model_weight_total: float = 0.26      # Stage 1 純籃球模型對尖端大小分先驗之對數勝算權重
    steam_logit_per_pt_spread: float = 0.018
    steam_logit_per_pt_total: float = 0.014
    min_ev_threshold: float = 0.02        # 最低入場 EV 門檻（預設 +2.0%）
    ev_cap_max: float = 0.10              # Winner's Curse EV 上限帽（高於 +10.0% 視為模型盲區異常棄注）
    max_line_divergence_spread: float = 8.5
    max_line_divergence_total: float = 12.0
    drift_against_veto_pts: float = 0.5   # 逆向漂移超過 0.5 分（即 >= 1.0 分逆風）即觸發 LINE_DRIFT_AGAINST
    require_steam_resonance: bool = False # 若啟用順勢 Steam 共振，要求 steam_pts >= +0.5 分同向支持


@dataclass(frozen=True)
class PoolCandidateDecision:
    """單場單一低抽水池（`SPREAD` 或 `TOTAL`）之貝葉斯後驗評估與護盾裁決."""

    banner: str
    game_id: str
    pool: str                    # "SPREAD" 或 "TOTAL"
    side: str                    # "HOME" / "AWAY" 或 "OVER" / "UNDER"
    line: float                  # 主隊讓分線（若選 AWAY 則實際受讓為 -line）或總分線
    open_line: float
    steam_for_side_pts: float    # 正值 = 全球聰明錢順勢流向我方；負值 = 逆向漂移
    p_model_cond: float          # 純籃球模型條件過盤率
    p_market_fair_cond: float    # 尖端盤去水公平過盤率
    p_posterior_cond: float      # 兩階段貝葉斯融合後條件過盤率
    push_prob: float
    p_win_uncond: float
    p_loss_uncond: float
    ev_hkjc: float               # 於馬會 1.88 賠率下之期望回報率
    ev_us_110: float             # 於美盤 1.909 (-110) 下之期望回報率
    action: str                  # "BET_SIMULATED" 或 "PASS"
    veto_shield: str             # "" / "BELOW_MIN_EV" / "LINE_DRIFT_AGAINST" / "EV_CAP_WINNERS_CURSE" / "NO_STEAM_RESONANCE"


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


class Layer4BayesianDecisionEngine:
    """Layer 4 兩階段貝葉斯後驗融合與低抽水決策引擎."""

    def __init__(self, config: Layer4Config | None = None) -> None:
        self.cfg = config or Layer4Config()

    @staticmethod
    def calibrate_fusion_weights(
        warmup_pairs: list[dict[str, Any]],
        base_cfg: Layer4Config | None = None,
    ) -> Layer4Config:
        """僅於 `< OOS 測試期` 之 `2023-24` 暖身賽季網格校準純模型與尖端盤之最優對數損失融合權重."""
        cfg = base_cfg or Layer4Config()
        if len(warmup_pairs) < 200:
            return cfg

        best_w_sp = cfg.model_weight_spread
        best_loss_sp = float("inf")
        for step in range(5, 55, 3):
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
            if cnt > 0 and (ll / cnt) < best_loss_sp:
                best_loss_sp = ll / cnt
                best_w_sp = w

        best_w_tot = cfg.model_weight_total
        best_loss_tot = float("inf")
        for step in range(5, 55, 3):
            w = step / 100.0
            ll = 0.0
            cnt = 0
            for r in warmup_pairs:
                if r.get("tot_outcome") is None:
                    continue
                y = float(r["tot_outcome"])
                pm = float(r["p_model_over"])
                pk = float(r["p_mkt_over"])
                p_fuse = _sigmoid((1.0 - w) * _logit(pk) + w * _logit(pm))
                ll -= y * math.log(max(1e-9, p_fuse)) + (1.0 - y) * math.log(max(1e-9, 1.0 - p_fuse))
                cnt += 1
            if cnt > 0 and (ll / cnt) < best_loss_tot:
                best_loss_tot = ll / cnt
                best_w_tot = w

        return Layer4Config(
            hkjc_decimal_odds=cfg.hkjc_decimal_odds,
            us_benchmark_odds=cfg.us_benchmark_odds,
            model_weight_spread=round(best_w_sp, 4),
            model_weight_total=round(best_w_tot, 4),
            steam_logit_per_pt_spread=cfg.steam_logit_per_pt_spread,
            steam_logit_per_pt_total=cfg.steam_logit_per_pt_total,
            min_ev_threshold=cfg.min_ev_threshold,
            ev_cap_max=cfg.ev_cap_max,
            max_line_divergence_spread=cfg.max_line_divergence_spread,
            max_line_divergence_total=cfg.max_line_divergence_total,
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
        max_pts_gap: float,
    ) -> PoolCandidateDecision:
        checked_pool = assert_allowed_pool(pool)

        # Stage 1: 純籃球模型機率 + 全球尖端盤去水先驗
        logit_s1_a = (1.0 - w_model) * _logit(p_mkt_fair_a) + w_model * _logit(model_line_prob_a.cond_win_prob)
        # Stage 2: 開盤至收盤資金流向 Steam 修正
        logit_post_a = logit_s1_a + steam_logit_per_pt * steam_for_a_pts
        p_post_cond_a = _sigmoid(logit_post_a)
        p_post_cond_b = 1.0 - p_post_cond_a

        # 選擇後驗勝率較高之一方評估單場注項
        if p_post_cond_a >= 0.5:
            chosen_side = side_a_name
            p_post_cond = p_post_cond_a
            p_mod_cond = model_line_prob_a.cond_win_prob
            p_mkt_cond = p_mkt_fair_a
            steam_side = steam_for_a_pts
        else:
            chosen_side = side_b_name
            p_post_cond = p_post_cond_b
            p_mod_cond = 1.0 - model_line_prob_a.cond_win_prob
            p_mkt_cond = 1.0 - p_mkt_fair_a
            steam_side = -steam_for_a_pts

        push_p = model_line_prob_a.push_prob
        non_push = max(0.0, 1.0 - push_p)
        p_win_u = non_push * p_post_cond
        p_loss_u = non_push * (1.0 - p_post_cond)

        ev_hkjc = p_win_u * (self.cfg.hkjc_decimal_odds - 1.0) - p_loss_u * 1.0
        ev_us = p_win_u * (self.cfg.us_benchmark_odds - 1.0) - p_loss_u * 1.0

        # 風控護盾順序裁決
        veto = ""
        if ev_hkjc < self.cfg.min_ev_threshold:
            veto = "BELOW_MIN_EV"
        elif steam_side < -self.cfg.drift_against_veto_pts:
            # 護盾 1：絕不與全球尖端聰明錢逆向硬撼
            veto = "LINE_DRIFT_AGAINST"
        elif ev_hkjc > self.cfg.ev_cap_max or abs(model_vs_mkt_pts_gap) > max_pts_gap:
            # 護盾 2：Winner's Curse EV 上限帽與極端乖離盲區攔截
            veto = "EV_CAP_WINNERS_CURSE"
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
            ev_hkjc=round(ev_hkjc, 6),
            ev_us_110=round(ev_us, 6),
            action=action,
            veto_shield=veto,
        )

    def evaluate_game(
        self,
        sim: Layer3Prediction,
        market_record: dict[str, Any],
    ) -> Layer4GameEvaluation:
        """對單場賽事融合 Layer 3 純籃球分佈與 `market_*` 盤口先驗，輸出決策建議."""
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
            # 由收盤讓分與水錢反推市場隱含預期主勝分差
            mkt_margin = -sp_c + sim.sigma_margin * norm_ppf(p_mkt_home_cov)

            # Steam（主隊方向分數移動：主讓由 -2.5 變 -4.5 => (-2.5) - (-4.5) = +2.0 分流向主隊）
            steam_home_pts = max(-6.5, min(6.5, sp_o - sp_c))

            w_sp = self.cfg.model_weight_spread
            post_margin = (1.0 - w_sp) * mkt_margin + w_sp * sim.mu_margin_final + 0.12 * steam_home_pts

            # 市場隱含勝率（僅用於報告 LogLoss / Brier 對照，絕不買獨贏）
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
                max_pts_gap=self.cfg.max_line_divergence_spread,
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

            # Steam（大盤方向分數移動：總分由 222.5 升至 225.5 => +3.0 分流向大盤 Over）
            steam_over_pts = max(-8.0, min(8.0, tot_c - tot_o))

            w_tot = self.cfg.model_weight_total
            post_total = (1.0 - w_tot) * mkt_total + w_tot * sim.mu_total_final + 0.10 * steam_over_pts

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
                model_vs_mkt_pts_gap=sim.mu_total_final - mkt_total,
                max_pts_gap=self.cfg.max_line_divergence_total,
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
