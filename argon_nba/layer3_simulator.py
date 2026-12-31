"""Layer 3：雙變量常態分佈模擬器（Bivariate Gaussian ＋ 加時 OT 尾部混合修正）.

嚴格規範：
- 嚴禁使用足球泊松（Poisson）模型！
- 100% 零莊家資訊：只接收 `PregameContext`、`Layer1Snapshot`、`Layer2Adjustment` 及於過去驗證集校準之標準差參數。
- 以 `對賽節奏 Pace × 攻守效率 + Four Factors 對位微調 + Layer 2 體能／球員修正` 推導常規時間預期分差與總分。
- 為接近賽事（`|μ_margin_reg| <= 3.5`）顯式啟動加時（OT）犯規追平機率加成與多節加時右尾得分混合分佈，
  消除最終平手（`Margin = 0`）機率質量，精確輸出任意讓分線過盤率與任意大小分線過盤率。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from argon_nba.layer1_ratings import Layer1Snapshot
from argon_nba.layer2_situational import Layer2Adjustment
from argon_nba.schema import PregameContext


def norm_cdf(z: float) -> float:
    """標準常態累積分佈函數 Φ(z)（純 math.erfc 實作，雙精度精確至 1e-16）."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """標準常態分位數反函數 Φ^-1(p)（Acklam 有理逼近法，全區間誤差 < 1.15e-9）."""
    p_clamped = max(1e-12, min(1.0 - 1e-12, p))
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow

    if p_clamped < plow:
        q = math.sqrt(-2.0 * math.log(p_clamped))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p_clamped <= phigh:
        q = p_clamped - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p_clamped))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


@dataclass(frozen=True)
class SimulatorCalibration:
    """於歷史訓練／驗證集（嚴格 `< OOS 測試期`）校準之雙變量常態與加時尾部參數."""

    sigma_margin_base: float = 12.85
    sigma_total_reg_base: float = 18.10
    corr_margin_total: float = 0.04
    close_game_threshold: float = 3.5
    tie_concentration_close: float = 1.85   # |μ_margin| <= 3.5 時末節戰術犯規／三分追平加成
    second_ot_cond_prob: float = 0.125      # 進入 1OT 後再進入 2OT+ 之條件機率
    sigma_ot_margin: float = 4.85
    sigma_ot_total: float = 5.75


@dataclass(frozen=True)
class LineProbability:
    """特定讓分線或大小分線下之完整三態機率（Win / Push / Loss）與條件去走水勝率."""

    win_prob: float
    push_prob: float
    loss_prob: float
    cond_win_prob: float  # win_prob / (win_prob + loss_prob)


def _conditioned_non_tie_cdf_gt(threshold: float, mu: float, sigma: float) -> float:
    """計算條件於非平手（`|X| > 0.5`，因平手已進入下一節 OT）下 `P(X > threshold | |X| > 0.5)`."""
    p_pos = 1.0 - norm_cdf((0.5 - mu) / sigma)
    p_neg = norm_cdf((-0.5 - mu) / sigma)
    denom = max(1e-12, p_pos + p_neg)

    if threshold >= 0.5:
        num = 1.0 - norm_cdf((threshold - mu) / sigma)
        return max(0.0, min(1.0, num / denom))
    if threshold <= -0.5:
        # 區間 (threshold, -0.5) 加上整個正半軸 (0.5, +inf)
        in_neg = max(0.0, p_neg - norm_cdf((threshold - mu) / sigma))
        return max(0.0, min(1.0, (in_neg + p_pos) / denom))
    # threshold 介乎 (-0.5, 0.5)（例如勝率 threshold = 0.0）
    return max(0.0, min(1.0, p_pos / denom))


@dataclass(frozen=True)
class Layer3Prediction:
    """Layer 3 純籃球雙變量常態 ＋ 加時尾部模擬輸出（100% 零賠率）."""

    game_id: str
    expected_pace_48: float
    mu_margin_reg: float
    mu_total_reg: float
    is_close_game_ot_regime: bool
    ot_prob: float
    expected_ot_periods: float
    ot_total_tail_boost: float
    mu_margin_final: float
    mu_total_final: float
    sigma_margin: float
    sigma_total_reg: float
    sigma_total_effective: float
    corr_margin_total: float
    win_prob_home: float
    calib: SimulatorCalibration

    def prob_home_covers(self, home_handicap_line: float) -> LineProbability:
        """計算主隊於讓分線 `home_handicap_line`（如主讓 4.5 傳入 `-4.5`，主受讓 3.5 傳入 `+3.5`）之過盤機率.

        過盤條件：`(HomeScore - AwayScore) + home_handicap_line > 0`，即 `Margin > -home_handicap_line`。
        支援半盤（`.5`，無走水）與整數盤（`.0`，連續性修正計算精確走水率 `push_prob`）。
        """
        target = -float(home_handicap_line)
        is_integer_line = abs(target - round(target)) < 1e-6

        w_reg = 1.0 - self.ot_prob
        w_1ot = self.ot_prob * (1.0 - self.calib.second_ot_cond_prob)
        w_2ot = self.ot_prob * self.calib.second_ot_cond_prob

        mu_ot1 = (5.0 / 48.0) * self.mu_margin_reg
        sig_ot1 = self.calib.sigma_ot_margin
        mu_ot2 = (10.0 / 48.0) * self.mu_margin_reg
        sig_ot2 = self.calib.sigma_ot_margin * math.sqrt(1.85)

        components = (
            (w_reg, self.mu_margin_reg, self.sigma_margin),
            (w_1ot, mu_ot1, sig_ot1),
            (w_2ot, mu_ot2, sig_ot2),
        )

        if not is_integer_line:
            p_win = sum(
                w * _conditioned_non_tie_cdf_gt(target, m, s)
                for w, m, s in components
            )
            p_win = max(1e-6, min(1.0 - 1e-6, p_win))
            return LineProbability(
                win_prob=p_win,
                push_prob=0.0,
                loss_prob=1.0 - p_win,
                cond_win_prob=p_win,
            )

        k = round(target)
        if k == 0:
            # PK 盤（0.0）：籃球完場無平手，無走水
            p_win = sum(
                w * _conditioned_non_tie_cdf_gt(0.0, m, s)
                for w, m, s in components
            )
            p_win = max(1e-6, min(1.0 - 1e-6, p_win))
            return LineProbability(
                win_prob=p_win,
                push_prob=0.0,
                loss_prob=1.0 - p_win,
                cond_win_prob=p_win,
            )

        p_gt_hi = sum(
            w * _conditioned_non_tie_cdf_gt(k + 0.5, m, s)
            for w, m, s in components
        )
        p_gt_lo = sum(
            w * _conditioned_non_tie_cdf_gt(k - 0.5, m, s)
            for w, m, s in components
        )
        p_win = max(1e-6, min(1.0 - 1e-6, p_gt_hi))
        p_push = max(0.0, min(0.25, p_gt_lo - p_gt_hi))
        p_loss = max(1e-6, 1.0 - p_win - p_push)
        tot_non_push = max(1e-9, p_win + p_loss)
        return LineProbability(
            win_prob=p_win,
            push_prob=p_push,
            loss_prob=p_loss,
            cond_win_prob=p_win / tot_non_push,
        )

    def prob_away_covers(self, home_handicap_line: float) -> LineProbability:
        """計算客隊於主隊讓分線 `home_handicap_line` 下之過盤機率（嚴格與主隊三態互補守恆）."""
        h = self.prob_home_covers(home_handicap_line)
        return LineProbability(
            win_prob=h.loss_prob,
            push_prob=h.push_prob,
            loss_prob=h.win_prob,
            cond_win_prob=1.0 - h.cond_win_prob,
        )

    def prob_total_over(self, total_line: float) -> LineProbability:
        """計算全場總分高於 `total_line`（大盤 Over）之機率（含常規時間 ＋ 1OT ＋ 2OT+ 右偏混合分佈）."""
        line = float(total_line)
        is_integer_line = abs(line - round(line)) < 1e-6

        w_reg = 1.0 - self.ot_prob
        w_1ot = self.ot_prob * (1.0 - self.calib.second_ot_cond_prob)
        w_2ot = self.ot_prob * self.calib.second_ot_cond_prob

        ot_pts_per_period = (5.0 / 48.0) * self.mu_total_reg
        var_reg = self.sigma_total_reg ** 2
        var_ot = self.calib.sigma_ot_total ** 2

        components = (
            (w_reg, self.mu_total_reg, self.sigma_total_reg),
            (w_1ot, self.mu_total_reg + 1.0 * ot_pts_per_period, math.sqrt(var_reg + 1.0 * var_ot)),
            (w_2ot, self.mu_total_reg + 2.14 * ot_pts_per_period, math.sqrt(var_reg + 2.14 * var_ot)),
        )

        if not is_integer_line:
            p_over = sum(
                w * (1.0 - norm_cdf((line - m) / s))
                for w, m, s in components
            )
            p_over = max(1e-6, min(1.0 - 1e-6, p_over))
            return LineProbability(
                win_prob=p_over,
                push_prob=0.0,
                loss_prob=1.0 - p_over,
                cond_win_prob=p_over,
            )

        k = round(line)
        p_gt_hi = sum(
            w * (1.0 - norm_cdf((k + 0.5 - m) / s))
            for w, m, s in components
        )
        p_gt_lo = sum(
            w * (1.0 - norm_cdf((k - 0.5 - m) / s))
            for w, m, s in components
        )
        p_over = max(1e-6, min(1.0 - 1e-6, p_gt_hi))
        p_push = max(0.0, min(0.20, p_gt_lo - p_gt_hi))
        p_under = max(1e-6, 1.0 - p_over - p_push)
        return LineProbability(
            win_prob=p_over,
            push_prob=p_push,
            loss_prob=p_under,
            cond_win_prob=p_over / max(1e-9, p_over + p_under),
        )

    def prob_total_under(self, total_line: float) -> LineProbability:
        """計算全場總分低於 `total_line`（細盤 Under）之機率."""
        ov = self.prob_total_over(total_line)
        return LineProbability(
            win_prob=ov.loss_prob,
            push_prob=ov.push_prob,
            loss_prob=ov.win_prob,
            cond_win_prob=1.0 - ov.cond_win_prob,
        )


class Layer3GaussianSimulator:
    """Layer 3 雙變量常態分佈 ＋ 加時尾部修正模擬器."""

    def __init__(self, calibration: SimulatorCalibration | None = None) -> None:
        self.calib = calibration or SimulatorCalibration()

    @staticmethod
    def calibrate_from_residuals(
        past_records: list[dict[str, Any]],
    ) -> SimulatorCalibration:
        """僅利用歷史驗證集（嚴格 `< OOS 測試期`）之殘差與實際加時率校準 σ_margin、σ_total 與加時係數.

        每個元素格式：`{"mu_margin_reg": float, "mu_total_reg": float, "actual_margin": float,
                        "actual_total": float, "is_overtime": bool, "ot_periods": int}`
        """
        if len(past_records) < 100:
            return SimulatorCalibration()

        margin_errs: list[float] = []
        reg_total_errs: list[float] = []
        close_games_n = 0
        close_games_ot = 0
        close_gauss_sum = 0.0
        ot_total_games = 0
        multi_ot_games = 0

        for r in past_records:
            m_err = float(r["actual_margin"]) - float(r["mu_margin_reg"])
            margin_errs.append(m_err)
            is_ot = bool(r.get("is_overtime", False))
            ot_p = int(r.get("ot_periods", 0) or 0)
            if not is_ot:
                reg_total_errs.append(float(r["actual_total"]) - float(r["mu_total_reg"]))
            else:
                ot_total_games += 1
                if ot_p >= 2:
                    multi_ot_games += 1

        n_m = len(margin_errs)
        mean_m = sum(margin_errs) / n_m
        var_m = sum((e - mean_m) ** 2 for e in margin_errs) / max(1, n_m - 1)
        sigma_margin = max(10.5, min(16.0, math.sqrt(var_m)))

        n_t = max(1, len(reg_total_errs))
        mean_t = sum(reg_total_errs) / n_t
        var_t = sum((e - mean_t) ** 2 for e in reg_total_errs) / max(1, n_t - 1)
        sigma_total_reg = max(14.5, min(23.0, math.sqrt(var_t)))

        # 計算分差與總分殘差相關係數 ρ
        cov_sum = 0.0
        cnt_cov = 0
        for r in past_records:
            if not bool(r.get("is_overtime", False)):
                em = float(r["actual_margin"]) - float(r["mu_margin_reg"]) - mean_m
                et = float(r["actual_total"]) - float(r["mu_total_reg"]) - mean_t
                cov_sum += em * et
                cnt_cov += 1
        corr = 0.0
        if cnt_cov > 30:
            corr = max(-0.25, min(0.25, (cov_sum / (cnt_cov - 1)) / (sigma_margin * sigma_total_reg)))

        # 於接近賽事（|μ_margin_reg| <= 3.5）校準真實 OT 發生率相對常態 [-0.5, 0.5] 密度之集中倍數
        for r in past_records:
            mu_m = float(r["mu_margin_reg"])
            if abs(mu_m) <= 3.5:
                close_games_n += 1
                if bool(r.get("is_overtime", False)):
                    close_games_ot += 1
                p_g = norm_cdf((0.5 - mu_m) / sigma_margin) - norm_cdf((-0.5 - mu_m) / sigma_margin)
                close_gauss_sum += p_g

        tie_mult = 1.85
        if close_games_n >= 50 and close_gauss_sum > 1e-6:
            emp_ot_rate = close_games_ot / close_games_n
            avg_gauss = close_gauss_sum / close_games_n
            tie_mult = max(1.15, min(2.60, emp_ot_rate / avg_gauss))

        second_ot_prob = 0.125
        if ot_total_games >= 20:
            second_ot_prob = max(0.06, min(0.25, multi_ot_games / ot_total_games))

        return SimulatorCalibration(
            sigma_margin_base=round(sigma_margin, 4),
            sigma_total_reg_base=round(sigma_total_reg, 4),
            corr_margin_total=round(corr, 4),
            close_game_threshold=3.5,
            tie_concentration_close=round(tie_mult, 4),
            second_ot_cond_prob=round(second_ot_prob, 4),
        )

    def simulate(
        self,
        ctx: PregameContext,
        l1: Layer1Snapshot,
        l2: Layer2Adjustment,
    ) -> Layer3Prediction:
        """執行雙變量常態 ＋ 加時尾部修正推導，輸出預期分差、總分與完整機率分佈."""
        h_snap = l1.get_team(ctx.home_team)
        a_snap = l1.get_team(ctx.away_team)

        lg_ortg = l1.league_ortg
        lg_pace = l1.league_pace

        # 對賽 48 分鐘預期節奏
        raw_pace = lg_pace + (h_snap.pace_adj - lg_pace) + (a_snap.pace_adj - lg_pace) + l2.net_pace_delta
        pace_48 = max(89.0, min(109.0, raw_pace))

        # Four Factors 非線性對位微調（進攻籃板壓制 + 失誤壓迫）
        h_ff = h_snap.four_factors
        a_ff = a_snap.four_factors
        h_reb_edge = max(-1.2, min(1.2, 7.5 * ((h_ff.orb_pct - 0.245) - (a_ff.drb_pct - 0.755))))
        a_reb_edge = max(-1.2, min(1.2, 7.5 * ((a_ff.orb_pct - 0.245) - (h_ff.drb_pct - 0.755))))
        h_tov_edge = max(-1.0, min(1.0, -5.5 * ((h_ff.tov_pct - 0.135) + (a_ff.opp_tov_pct - 0.135))))
        a_tov_edge = max(-1.0, min(1.0, -5.5 * ((a_ff.tov_pct - 0.135) + (h_ff.opp_tov_pct - 0.135))))

        loc_100 = 0.0 if ctx.neutral_site else 0.5 * l1.hca_per100

        # 對賽每百回合預期得分（對手修正 ORtg + 對手修正 DRtg 偏離量 + 主場 + Four Factors 微調）
        exp_h_ortg = (
            lg_ortg
            + (h_snap.ortg_adj - lg_ortg)
            + (a_snap.drtg_adj - lg_ortg)
            + loc_100
            + 0.25 * (h_reb_edge + h_tov_edge)
        )
        exp_a_ortg = (
            lg_ortg
            + (a_snap.ortg_adj - lg_ortg)
            + (h_snap.drtg_adj - lg_ortg)
            - loc_100
            + 0.25 * (a_reb_edge + a_tov_edge)
        )

        base_h_pts = (pace_48 / 100.0) * exp_h_ortg
        base_a_pts = (pace_48 / 100.0) * exp_a_ortg

        mu_margin_reg = (base_h_pts - base_a_pts) + l2.net_margin_delta_home
        mu_total_reg = (base_h_pts + base_a_pts) + l2.net_total_delta

        # 節奏縮放標準差（回合數愈多，方差按 √(Pace/lg_pace) 微幅擴張）
        pace_scale = math.sqrt(pace_48 / max(90.0, lg_pace))
        sigma_margin = self.calib.sigma_margin_base * pace_scale
        sigma_total_reg = self.calib.sigma_total_reg_base * pace_scale

        # 加時（OT）尾部機率與接近賽事（|μ_margin_reg| <= 3.5）顯式戰術追平修正
        is_close_regime = abs(mu_margin_reg) <= self.calib.close_game_threshold
        p_tie_gauss = norm_cdf((0.5 - mu_margin_reg) / sigma_margin) - norm_cdf(
            (-0.5 - mu_margin_reg) / sigma_margin
        )
        if is_close_regime:
            tie_boost = self.calib.tie_concentration_close
        else:
            excess = abs(mu_margin_reg) - self.calib.close_game_threshold
            tie_boost = 1.0 + (self.calib.tie_concentration_close - 1.0) * math.exp(-(excess ** 2) / 18.0)

        ot_prob = max(0.002, min(0.125, tie_boost * p_tie_gauss))
        expected_ot_periods = ot_prob * (
            (1.0 - self.calib.second_ot_cond_prob) * 1.0 + self.calib.second_ot_cond_prob * 2.14
        )
        ot_pts_per_period = (5.0 / 48.0) * mu_total_reg
        ot_total_tail_boost = expected_ot_periods * ot_pts_per_period
        mu_total_final = mu_total_reg + ot_total_tail_boost

        # 常規時間條件於非平手後之期望分差 + 加時期間期望分差
        z_hi = (0.5 - mu_margin_reg) / sigma_margin
        z_lo = (-0.5 - mu_margin_reg) / sigma_margin
        pdf_hi = math.exp(-0.5 * z_hi * z_hi) / math.sqrt(2.0 * math.pi)
        pdf_lo = math.exp(-0.5 * z_lo * z_lo) / math.sqrt(2.0 * math.pi)
        p_non_tie = max(1e-9, (1.0 - norm_cdf(z_hi)) + norm_cdf(z_lo))
        # E[X | X > 0.5 or X < -0.5] = μ + σ * (φ(z_hi) - φ(z_lo)) / P(|X| > 0.5)
        e_margin_reg_non_tie = mu_margin_reg + sigma_margin * (pdf_hi - pdf_lo) / p_non_tie
        mu_margin_final = (1.0 - ot_prob) * e_margin_reg_non_tie + ot_prob * ((5.0 / 48.0) * mu_margin_reg)

        # 混合分佈有效總分標準差（包含 OT 右偏跳躍方差 Var(Total) = E[Var(T|OT)] + Var(E[T|OT])）
        w_reg = 1.0 - ot_prob
        w_1ot = ot_prob * (1.0 - self.calib.second_ot_cond_prob)
        w_2ot = ot_prob * self.calib.second_ot_cond_prob
        m0 = mu_total_reg
        m1 = mu_total_reg + 1.0 * ot_pts_per_period
        m2 = mu_total_reg + 2.14 * ot_pts_per_period
        v_reg = sigma_total_reg ** 2
        v_ot = self.calib.sigma_ot_total ** 2
        total_var = (
            w_reg * (v_reg + (m0 - mu_total_final) ** 2)
            + w_1ot * (v_reg + 1.0 * v_ot + (m1 - mu_total_final) ** 2)
            + w_2ot * (v_reg + 2.14 * v_ot + (m2 - mu_total_final) ** 2)
        )
        sigma_total_eff = math.sqrt(max(1.0, total_var))

        pred = Layer3Prediction(
            game_id=ctx.game_id,
            expected_pace_48=round(pace_48, 4),
            mu_margin_reg=round(mu_margin_reg, 4),
            mu_total_reg=round(mu_total_reg, 4),
            is_close_game_ot_regime=is_close_regime,
            ot_prob=round(ot_prob, 6),
            expected_ot_periods=round(expected_ot_periods, 6),
            ot_total_tail_boost=round(ot_total_tail_boost, 4),
            mu_margin_final=round(mu_margin_final, 4),
            mu_total_final=round(mu_total_final, 4),
            sigma_margin=round(sigma_margin, 4),
            sigma_total_reg=round(sigma_total_reg, 4),
            sigma_total_effective=round(sigma_total_eff, 4),
            corr_margin_total=self.calib.corr_margin_total,
            win_prob_home=0.5,  # 下方由 PK 0.0 條件分佈精確填入
            calib=self.calib,
        )
        win_p = pred.prob_home_covers(0.0).win_prob
        return Layer3Prediction(
            game_id=pred.game_id,
            expected_pace_48=pred.expected_pace_48,
            mu_margin_reg=pred.mu_margin_reg,
            mu_total_reg=pred.mu_total_reg,
            is_close_game_ot_regime=pred.is_close_game_ot_regime,
            ot_prob=pred.ot_prob,
            expected_ot_periods=pred.expected_ot_periods,
            ot_total_tail_boost=pred.ot_total_tail_boost,
            mu_margin_final=pred.mu_margin_final,
            mu_total_final=pred.mu_total_final,
            sigma_margin=pred.sigma_margin,
            sigma_total_reg=pred.sigma_total_reg,
            sigma_total_effective=pred.sigma_total_effective,
            corr_margin_total=pred.corr_margin_total,
            win_prob_home=round(win_p, 6),
            calib=pred.calib,
        )
