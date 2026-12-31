"""Layer 3：雙變量常態分佈模擬器（Bivariate Gaussian ＋ 線性斜率／異方差校準 ＋ 季後賽降速 ＋ OT 尾部修正）.

Phase 1.5 升級規範：
- 嚴禁使用足球泊松（Poisson）模型！100% 零莊家資訊。
- 強弱隊壓縮修正與勝率校準（全部僅於 `2023-24` 校準並凍結）：
  1. 線性斜率校準（Linear Recalibration）：`mu_margin_cal = margin_alpha + margin_beta * mu_margin_raw`，
     消除 Ridge 收縮造成之強隊低估（將樣本外 `actual_margin ~ pred_margin` 斜率拉回 `~1.00`）。
  2. 按預期節奏縮放之異方差 `σ_margin(pace) = sigma_margin_base * (pace_48 / 99.5) ** pace_sigma_exp`，
     配合於 `2023-24` 校準之勝率尺度因子 `win_sigma_scale`（Platt / Probit Recalibration），
     將純模型主勝率 ECE 壓降至 `<= 2.5%`。
- 顯式 `is_playoff`（季後賽 `type=3` 與附加賽 `type=5`）節奏與每百回合得分降速修正，並輸出混合分佈精確中位數 `median_total_final`。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from argon_nba.layer1_ratings import Layer1Snapshot
from argon_nba.layer2_situational import Layer2Adjustment
from argon_nba.schema import PregameContext


def norm_cdf(z: float) -> float:
    """標準常態累積分佈函數 Φ(z)."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """標準常態分位數反函數 Φ^-1(p)（Acklam 有理逼近法）."""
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
        161.5858368580409,
        -155.6989798598866,
        66.80131188771972,
        -13.28068155288572,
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
    """於歷史訓練／驗證集（嚴格 `< OOS 測試期` 之 `2023-24`）校準並凍結之模擬器參數."""

    ridge_eff_selected: float = 4.0
    margin_alpha: float = 0.0
    margin_beta: float = 1.0
    total_reg_alpha: float = 0.0
    sigma_margin_base: float = 13.40
    sigma_total_reg_base: float = 17.65
    pace_sigma_exp: float = 0.65            # 異方差節奏指數 σ_margin(pace) = base * (pace/99.5)^exp
    win_sigma_scale: float = 0.96           # Probit/Platt 勝率尾部校準尺度（消除垃圾時間極端分差對勝率稀釋）
    corr_margin_total: float = 0.02
    playoff_pace_delta: float = -3.40       # 季後賽 (type=3) 48 分鐘節奏降幅
    playoff_ortg_delta: float = -1.65       # 季後賽 (type=3) 每隊每百回合得分降幅
    playin_pace_delta: float = -0.80        # 附加賽 (type=5) 48 分鐘節奏降幅
    playin_ortg_delta: float = -2.10        # 附加賽 (type=5) 每隊每百回合得分降幅
    close_game_threshold: float = 3.5
    tie_concentration_close: float = 1.80
    second_ot_cond_prob: float = 0.125
    sigma_ot_margin: float = 4.85
    sigma_ot_total: float = 5.75


@dataclass(frozen=True)
class LineProbability:
    """特定讓分線或大小分線下之完整三態機率（Win / Push / Loss）與條件去走水勝率."""

    win_prob: float
    push_prob: float
    loss_prob: float
    cond_win_prob: float


def _conditioned_non_tie_cdf_gt(threshold: float, mu: float, sigma: float) -> float:
    """計算條件於非平手（`|X| > 0.5`）下 `P(X > threshold | |X| > 0.5)`."""
    p_pos = 1.0 - norm_cdf((0.5 - mu) / sigma)
    p_neg = norm_cdf((-0.5 - mu) / sigma)
    denom = max(1e-12, p_pos + p_neg)

    if threshold >= 0.5:
        num = 1.0 - norm_cdf((threshold - mu) / sigma)
        return max(0.0, min(1.0, num / denom))
    if threshold <= -0.5:
        in_neg = max(0.0, p_neg - norm_cdf((threshold - mu) / sigma))
        return max(0.0, min(1.0, (in_neg + p_pos) / denom))
    return max(0.0, min(1.0, p_pos / denom))


@dataclass(frozen=True)
class Layer3Prediction:
    """Layer 3 純籃球雙變量常態 ＋ 加時尾部模擬輸出（100% 零賠率）."""

    game_id: str
    expected_pace_48: float
    mu_margin_raw: float
    mu_margin_reg: float
    mu_total_reg: float
    is_playoff: bool
    has_confirmed_top8_absence: bool
    is_close_game_ot_regime: bool
    ot_prob: float
    expected_ot_periods: float
    ot_total_tail_boost: float
    mu_margin_final: float
    mu_total_final: float
    median_total_final: float
    sigma_margin: float
    sigma_total_reg: float
    sigma_total_effective: float
    corr_margin_total: float
    win_prob_home: float
    calib: SimulatorCalibration

    def prob_home_covers(self, home_handicap_line: float) -> LineProbability:
        """計算主隊於讓分線 `home_handicap_line` 之過盤機率."""
        target = -float(home_handicap_line)
        is_integer_line = abs(target - round(target)) < 1e-6

        w_reg = 1.0 - self.ot_prob
        w_1ot = self.ot_prob * (1.0 - self.calib.second_ot_cond_prob)
        w_2ot = self.ot_prob * self.calib.second_ot_cond_prob

        # 於勝負零點附近採用經 Probit/Platt 校準之有效標準差，隨著讓分線遠離 0 平滑過渡回全場 sigma_margin
        near_zero_blend = math.exp(-(target * target) / 144.0)
        eff_sig_reg = self.sigma_margin * (
            near_zero_blend * self.calib.win_sigma_scale + (1.0 - near_zero_blend) * 1.0
        )

        mu_ot1 = (5.0 / 48.0) * self.mu_margin_reg
        sig_ot1 = self.calib.sigma_ot_margin
        mu_ot2 = (10.0 / 48.0) * self.mu_margin_reg
        sig_ot2 = self.calib.sigma_ot_margin * math.sqrt(1.85)

        components = (
            (w_reg, self.mu_margin_reg, eff_sig_reg),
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
        """計算客隊於主隊讓分線 `home_handicap_line` 下之過盤機率."""
        h = self.prob_home_covers(home_handicap_line)
        return LineProbability(
            win_prob=h.loss_prob,
            push_prob=h.push_prob,
            loss_prob=h.win_prob,
            cond_win_prob=1.0 - h.cond_win_prob,
        )

    def _continuous_total_cdf_gt(self, line: float) -> float:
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
        return sum(w * (1.0 - norm_cdf((line - m) / s)) for w, m, s in components)

    def prob_total_over(self, total_line: float) -> LineProbability:
        """計算全場總分高於 `total_line`（大盤 Over）之機率（含常規時間 ＋ 1OT ＋ 2OT+ 右偏混合分佈）."""
        line = float(total_line)
        is_integer_line = abs(line - round(line)) < 1e-6

        if not is_integer_line:
            p_over = max(1e-6, min(1.0 - 1e-6, self._continuous_total_cdf_gt(line)))
            return LineProbability(
                win_prob=p_over,
                push_prob=0.0,
                loss_prob=1.0 - p_over,
                cond_win_prob=p_over,
            )

        k = round(line)
        p_gt_hi = self._continuous_total_cdf_gt(k + 0.5)
        p_gt_lo = self._continuous_total_cdf_gt(k - 0.5)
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
    """Layer 3 雙變量常態分佈 ＋ 線性斜率／異方差校準 ＋ 加時尾部修正模擬器."""

    def __init__(self, calibration: SimulatorCalibration | None = None) -> None:
        self.calib = calibration or SimulatorCalibration()

    @staticmethod
    def calibrate_from_residuals(
        past_records: list[dict[str, Any]],
        ridge_eff_selected: float = 4.0,
    ) -> SimulatorCalibration:
        """僅利用 `2023-24` 驗證集殘差校準：
        1) 分差線性斜率 `actual_margin ~ α + β * raw_mu_margin`（修正強弱隊壓縮）；
        2) 按節奏縮放之異方差指數 `pace_sigma_exp` 與 `sigma_margin_base`；
        3) 主勝率 Probit/Platt 尺度 `win_sigma_scale`（最小化二元勝率對數損失）；
        4) 季後賽／附加賽降速與常規時間總分截距、以及加時集中倍數。
        """
        if len(past_records) < 100:
            return SimulatorCalibration(ridge_eff_selected=ridge_eff_selected)

        n = len(past_records)
        raw_ms = [
            float(r.get("mu_margin_raw", r["mu_margin_reg"]))
            for r in past_records
        ]
        act_ms = [float(r["actual_margin"]) for r in past_records]
        paces = [float(r.get("expected_pace_48", 99.5)) for r in past_records]

        # 1. OLS 線性斜率校準（加輕微先驗收縮向 alpha=0, beta=1 防止過擬合）
        mx = sum(raw_ms) / n
        my = sum(act_ms) / n
        var_x = sum((x - mx) ** 2 for x in raw_ms)
        cov_xy = sum((x - mx) * (y - my) for x, y in zip(raw_ms, act_ms))
        prior_v = 1200.0
        beta_m = max(0.85, min(1.55, (cov_xy + prior_v * 1.0) / (var_x + prior_v)))
        alpha_m = max(-1.5, min(1.5, (n / (n + 150.0)) * (my - beta_m * mx)))

        cal_ms = [alpha_m + beta_m * x for x in raw_ms]
        margin_errs = [y - cm for y, cm in zip(act_ms, cal_ms)]

        # 2. 異方差節奏指數校準：搜尋 pace_exp in [0.30..1.10] 最大化常態對數似然
        best_exp = 0.65
        best_nll = float("inf")
        for step_e in range(30, 115, 10):
            p_exp = step_e / 100.0
            scales = [(max(88.0, p) / 99.5) ** p_exp for p in paces]
            norm_var = sum((err / sc) ** 2 for err, sc in zip(margin_errs, scales)) / max(1, n - 2)
            sig_b = math.sqrt(max(100.0, norm_var))
            nll = sum(
                math.log(sig_b * sc) + 0.5 * ((err / (sig_b * sc)) ** 2)
                for err, sc in zip(margin_errs, scales)
            )
            if nll < best_nll:
                best_nll = nll
                best_exp = p_exp

        scales_opt = [(max(88.0, p) / 99.5) ** best_exp for p in paces]
        sigma_margin = max(
            10.5,
            min(16.0, math.sqrt(sum((err / sc) ** 2 for err, sc in zip(margin_errs, scales_opt)) / max(1, n - 2))),
        )

        # 3. 季後賽／附加賽降速與常規時間總分校準
        po_p_res: list[float] = []
        po_o_res: list[float] = []
        pi_p_res: list[float] = []
        pi_o_res: list[float] = []
        reg_tot_errs: list[float] = []

        for r in past_records:
            st = int(r.get("season_type", 2) or 2)
            if st == 3 and r.get("actual_pace_48") is not None and r.get("base_pace_no_po") is not None:
                po_p_res.append(float(r["actual_pace_48"]) - float(r["base_pace_no_po"]))
                po_o_res.append(float(r["actual_ortg_avg"]) - float(r["base_ortg_no_po"]))
            elif st == 5 and r.get("actual_pace_48") is not None and r.get("base_pace_no_po") is not None:
                pi_p_res.append(float(r["actual_pace_48"]) - float(r["base_pace_no_po"]))
                pi_o_res.append(float(r["actual_ortg_avg"]) - float(r["base_ortg_no_po"]))

        # 經驗貝葉斯收縮向 NBA 歷史季後賽降速先驗 (-3.3, -1.6) 與附加賽先驗 (-1.0, -2.0)
        po_pace_delta = (sum(po_p_res) + 25.0 * (-3.30)) / (len(po_p_res) + 25.0)
        po_ortg_delta = (sum(po_o_res) + 25.0 * (-1.60)) / (len(po_o_res) + 25.0)
        pi_pace_delta = (sum(pi_p_res) + 15.0 * (-1.00)) / (len(pi_p_res) + 15.0)
        pi_ortg_delta = (sum(pi_o_res) + 15.0 * (-2.00)) / (len(pi_o_res) + 15.0)

        ot_total_games = 0
        multi_ot_games = 0
        for r in past_records:
            is_ot = bool(r.get("is_overtime", False))
            ot_p = int(r.get("ot_periods", 0) or 0)
            st = int(r.get("season_type", 2) or 2)
            if not is_ot and st == 2:
                reg_tot_errs.append(float(r["actual_total"]) - float(r["mu_total_reg"]))
            if is_ot:
                ot_total_games += 1
                if ot_p >= 2:
                    multi_ot_games += 1

        n_t = max(1, len(reg_tot_errs))
        mean_t = sum(reg_tot_errs) / n_t
        # 保守截距修正（收縮 65%），修正短半衰期仍殘留之微小常數偏移
        total_reg_alpha = max(-2.5, min(2.5, 0.65 * mean_t))
        var_t = sum((e - mean_t) ** 2 for e in reg_tot_errs) / max(1, n_t - 1)
        sigma_total_reg = max(14.5, min(22.5, math.sqrt(var_t)))

        # 4. 分差與總分殘差相關係數
        cov_sum = 0.0
        cnt_cov = 0
        for r, cm in zip(past_records, cal_ms):
            if not bool(r.get("is_overtime", False)):
                em = float(r["actual_margin"]) - cm
                et = float(r["actual_total"]) - (float(r["mu_total_reg"]) + total_reg_alpha)
                cov_sum += em * et
                cnt_cov += 1
        corr = 0.0
        if cnt_cov > 30:
            corr = max(-0.25, min(0.25, (cov_sum / (cnt_cov - 1)) / (sigma_margin * sigma_total_reg)))

        # 5. 接近賽事加時集中倍數
        close_games_n = 0
        close_games_ot = 0
        close_gauss_sum = 0.0
        for r, cm, sc in zip(past_records, cal_ms, scales_opt):
            if abs(cm) <= 3.5:
                close_games_n += 1
                if bool(r.get("is_overtime", False)):
                    close_games_ot += 1
                sig_i = sigma_margin * sc
                p_g = norm_cdf((0.5 - cm) / sig_i) - norm_cdf((-0.5 - cm) / sig_i)
                close_gauss_sum += p_g

        tie_mult = 1.80
        if close_games_n >= 50 and close_gauss_sum > 1e-6:
            emp_ot_rate = close_games_ot / close_games_n
            avg_gauss = close_gauss_sum / close_games_n
            tie_mult = max(1.15, min(2.50, emp_ot_rate / avg_gauss))

        second_ot_prob = 0.125
        if ot_total_games >= 20:
            second_ot_prob = max(0.06, min(0.25, multi_ot_games / ot_total_games))

        # 6. Platt / Probit 勝率標準差尺度 win_sigma_scale（僅於 2023-24 最小化主勝率對數損失）
        best_wscale = 0.96
        best_wll = float("inf")
        for step_w in range(84, 114, 2):
            wsc = step_w / 100.0
            ll = 0.0
            for r, cm, sc in zip(past_records, cal_ms, scales_opt):
                y = 1.0 if float(r["actual_margin"]) > 0 else 0.0
                sig_i = sigma_margin * sc * wsc
                pw = max(1e-6, min(1.0 - 1e-6, _conditioned_non_tie_cdf_gt(0.0, cm, sig_i)))
                ll -= y * math.log(pw) + (1.0 - y) * math.log(1.0 - pw)
            if ll < best_wll:
                best_wll = ll
                best_wscale = wsc

        return SimulatorCalibration(
            ridge_eff_selected=round(ridge_eff_selected, 2),
            margin_alpha=round(alpha_m, 4),
            margin_beta=round(beta_m, 4),
            total_reg_alpha=round(total_reg_alpha, 4),
            sigma_margin_base=round(sigma_margin, 4),
            sigma_total_reg_base=round(sigma_total_reg, 4),
            pace_sigma_exp=round(best_exp, 4),
            win_sigma_scale=round(best_wscale, 4),
            corr_margin_total=round(corr, 4),
            playoff_pace_delta=round(po_pace_delta, 4),
            playoff_ortg_delta=round(po_ortg_delta, 4),
            playin_pace_delta=round(pi_pace_delta, 4),
            playin_ortg_delta=round(pi_ortg_delta, 4),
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
        """執行雙變量常態 ＋ 季後賽降速 ＋ 線性斜率／異方差校準 ＋ 加時尾部修正推導."""
        h_snap = l1.get_team(ctx.home_team)
        a_snap = l1.get_team(ctx.away_team)

        lg_ortg = l1.league_ortg
        lg_pace = l1.league_pace

        st = int(ctx.season_type)
        is_playoff = bool(l2.is_playoff or st in (3, 5))
        if st == 3:
            regime_pace_shift = self.calib.playoff_pace_delta
            regime_ortg_shift = self.calib.playoff_ortg_delta
        elif st == 5:
            regime_pace_shift = self.calib.playin_pace_delta
            regime_ortg_shift = self.calib.playin_ortg_delta
        else:
            regime_pace_shift = 0.0
            regime_ortg_shift = 0.0

        raw_pace = (
            lg_pace
            + (h_snap.pace_adj - lg_pace)
            + (a_snap.pace_adj - lg_pace)
            + l2.net_pace_delta
            + regime_pace_shift
        )
        pace_48 = max(87.5, min(109.5, raw_pace))

        h_ff = h_snap.four_factors
        a_ff = a_snap.four_factors
        h_reb_edge = max(-1.2, min(1.2, 7.5 * ((h_ff.orb_pct - 0.245) - (a_ff.drb_pct - 0.755))))
        a_reb_edge = max(-1.2, min(1.2, 7.5 * ((a_ff.orb_pct - 0.245) - (h_ff.drb_pct - 0.755))))
        h_tov_edge = max(-1.0, min(1.0, -5.5 * ((h_ff.tov_pct - 0.135) + (a_ff.opp_tov_pct - 0.135))))
        a_tov_edge = max(-1.0, min(1.0, -5.5 * ((a_ff.tov_pct - 0.135) + (h_ff.opp_tov_pct - 0.135))))

        loc_100 = 0.0 if ctx.neutral_site else 0.5 * l1.hca_per100

        exp_h_ortg = (
            lg_ortg
            + (h_snap.ortg_adj - lg_ortg)
            + (a_snap.drtg_adj - lg_ortg)
            + loc_100
            + regime_ortg_shift
            + 0.25 * (h_reb_edge + h_tov_edge)
        )
        exp_a_ortg = (
            lg_ortg
            + (a_snap.ortg_adj - lg_ortg)
            + (h_snap.drtg_adj - lg_ortg)
            - loc_100
            + regime_ortg_shift
            + 0.25 * (a_reb_edge + a_tov_edge)
        )

        base_h_pts = (pace_48 / 100.0) * exp_h_ortg
        base_a_pts = (pace_48 / 100.0) * exp_a_ortg

        mu_margin_raw = (base_h_pts - base_a_pts) + l2.net_margin_delta_home
        # 中立場對稱性保護：若完全中立場且原始分差為 0，不強加主場截距偏移
        if ctx.neutral_site and abs(mu_margin_raw) < 1e-9:
            mu_margin_reg = 0.0
        else:
            loc_alpha = 0.0 if ctx.neutral_site else self.calib.margin_alpha
            mu_margin_reg = loc_alpha + self.calib.margin_beta * mu_margin_raw

        mu_total_reg = (base_h_pts + base_a_pts) + l2.net_total_delta + self.calib.total_reg_alpha

        # 異方差節奏縮放標準差 σ_margin(pace)
        sigma_margin = self.calib.sigma_margin_base * ((pace_48 / 99.5) ** self.calib.pace_sigma_exp)
        sigma_total_reg = self.calib.sigma_total_reg_base * math.sqrt(pace_48 / 99.5)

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

        z_hi = (0.5 - mu_margin_reg) / sigma_margin
        z_lo = (-0.5 - mu_margin_reg) / sigma_margin
        pdf_hi = math.exp(-0.5 * z_hi * z_hi) / math.sqrt(2.0 * math.pi)
        pdf_lo = math.exp(-0.5 * z_lo * z_lo) / math.sqrt(2.0 * math.pi)
        p_non_tie = max(1e-9, (1.0 - norm_cdf(z_hi)) + norm_cdf(z_lo))
        e_margin_reg_non_tie = mu_margin_reg + sigma_margin * (pdf_hi - pdf_lo) / p_non_tie
        mu_margin_final = (1.0 - ot_prob) * e_margin_reg_non_tie + ot_prob * ((5.0 / 48.0) * mu_margin_reg)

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

        temp_pred = Layer3Prediction(
            game_id=ctx.game_id,
            expected_pace_48=round(pace_48, 4),
            mu_margin_raw=round(mu_margin_raw, 4),
            mu_margin_reg=round(mu_margin_reg, 4),
            mu_total_reg=round(mu_total_reg, 4),
            is_playoff=is_playoff,
            has_confirmed_top8_absence=bool(l2.has_confirmed_top8_absence),
            is_close_game_ot_regime=is_close_regime,
            ot_prob=round(ot_prob, 6),
            expected_ot_periods=round(expected_ot_periods, 6),
            ot_total_tail_boost=round(ot_total_tail_boost, 4),
            mu_margin_final=round(mu_margin_final, 4),
            mu_total_final=round(mu_total_final, 4),
            median_total_final=round(mu_total_reg, 4),
            sigma_margin=round(sigma_margin, 4),
            sigma_total_reg=round(sigma_total_reg, 4),
            sigma_total_effective=round(sigma_total_eff, 4),
            corr_margin_total=self.calib.corr_margin_total,
            win_prob_home=0.5,
            calib=self.calib,
        )

        # 二分法精確求解右偏混合分佈之總分中位數 median_total_final（最小化 L1 / MAE 損失）
        lo_m = mu_total_reg - 1.0
        hi_m = mu_total_final + 3.0
        for _ in range(14):
            mid = 0.5 * (lo_m + hi_m)
            if temp_pred._continuous_total_cdf_gt(mid) > 0.5:
                lo_m = mid
            else:
                hi_m = mid
        median_tot = 0.5 * (lo_m + hi_m)
        win_p = temp_pred.prob_home_covers(0.0).win_prob

        return Layer3Prediction(
            game_id=temp_pred.game_id,
            expected_pace_48=temp_pred.expected_pace_48,
            mu_margin_raw=temp_pred.mu_margin_raw,
            mu_margin_reg=temp_pred.mu_margin_reg,
            mu_total_reg=temp_pred.mu_total_reg,
            is_playoff=temp_pred.is_playoff,
            has_confirmed_top8_absence=temp_pred.has_confirmed_top8_absence,
            is_close_game_ot_regime=temp_pred.is_close_game_ot_regime,
            ot_prob=temp_pred.ot_prob,
            expected_ot_periods=temp_pred.expected_ot_periods,
            ot_total_tail_boost=temp_pred.ot_total_tail_boost,
            mu_margin_final=temp_pred.mu_margin_final,
            mu_total_final=temp_pred.mu_total_final,
            median_total_final=round(median_tot, 4),
            sigma_margin=temp_pred.sigma_margin,
            sigma_total_reg=temp_pred.sigma_total_reg,
            sigma_total_effective=temp_pred.sigma_total_effective,
            corr_margin_total=temp_pred.corr_margin_total,
            win_prob_home=round(win_p, 6),
            calib=temp_pred.calib,
        )
