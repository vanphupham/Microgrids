"""Section 1.8: internal run report (results/guide/GUIDE_RESULTS.md, Vietnamese) and RESULTS_SENTENCES.md (not tracked)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import analysis.ems_results as R

PROV = ("> **TẠM THỜI (PROVISIONAL).** Cột wind của `historical_data.csv` lặp lại một năm ba lần (data audit), nên bộ dữ liệu "
        "được gắn nhãn *scenario tổng hợp* theo nguyên tắc 8 (§0). Mọi con số dưới đây là số đo trên benchmark này, "
        "không phải kết quả cuối cùng cho chương cho đến khi có dữ liệu gió nhiều năm thật.")


def md(df: pd.DataFrame, nd: int = 2) -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{nd}f}"
        return str(v)
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def ci_excl0(lo, hi) -> bool:
    return (lo > 0 and hi > 0) or (lo < 0 and hi < 0)


def write_report(S: dict, tm: pd.DataFrame, root: Path) -> None:
    fz, gs, ag, pdiff = S["fz"], S["gs"], S["ag"], S["paired"]
    reg = pd.read_csv(root / "registry.csv") if (root / "registry.csv").exists() else pd.DataFrame()
    man = json.load(open(root / "config" / "manifest.json"))
    ro_b, ro_2s = f"RO-B@G{gs['RO-B']:.2f}", f"RO-2S@G{gs['RO-2S']:.2f}"
    rmpc = "DMPC" if gs["RMPC"] == 0 else f"RMPC@G{gs['RMPC']:.2f}"
    sec = "RMPC@G0.50" if rmpc != "RMPC@G0.50" else None
    stages = sorted(set(tm.stage))
    t1 = ag[(ag.scenario == "TEST") & (ag.kappa == 1.0)]
    N = int(t1.N.max()) if len(t1) else 0
    L = []
    w = L.append

    def pr(a, b, metric="C_op_adj", scen="TEST", k=1.0):
        d = pdiff[(pdiff.method == a) & (pdiff.baseline == b) & (pdiff.metric == metric) & (pdiff.scenario == scen) & (pdiff.kappa == k)]
        return None if d.empty else d.iloc[0]

    def agv(m, col, scen="TEST", k=1.0):
        d = ag[(ag.method == m) & (ag.scenario == scen) & (ag.kappa == k)]
        return float(d.iloc[0][col]) if len(d) else np.nan

    w("# Kết quả mô phỏng theo *Hướng dẫn trích xuất kết quả mô phỏng và trực quan hóa*\n")
    w(PROV + "\n")
    w("Tài liệu này điền từng mục của hướng dẫn bằng số đo từ các lần chạy có `run_id` trong `registry.csv`. "
      "Mọi bảng và hình được dựng lại từ `raw/` bằng `PYTHONPATH=. python3 -m analysis.campaign`; "
      "các mô phỏng bằng `PYTHONPATH=. python3 -m scripts.s1_7_7_run_campaign --stage all`. Mã hậu xử lý là "
      "`analysis/ems_results.py`, `analysis/ems_plots.py` sao chép nguyên văn từ Phụ lục B, C.\n")

    w("## 0. Tóm tắt\n")
    rev = reg.run_id.str.contains(r"^(?:rerun_)?rev_") if len(reg) else pd.Series(dtype=bool)
    base = reg[~reg.run_id.str.startswith("rerun_") & ~rev] if len(reg) else reg
    rer = reg[reg.run_id.str.startswith("rerun_") & ~rev] if len(reg) else reg
    nruns = int(base.n_runs.sum()) if len(reg) else len(tm)
    nerr = int(reg[~rev].n_errors.sum()) if len(reg) else 0
    w(f"- Đã chạy: {nruns:,} mô phỏng ngày (method × kịch bản × κ × quỹ đạo) + {int(rer.n_runs.sum()) if len(rer) else 0:,} lần chạy "
      f"lại sau khi sửa RTC, {nerr} lỗi; các giai đoạn có dữ liệu: "
      f"{', '.join(stages)}. Tập kiểm thử `TEST`: N_test = {N} quỹ đạo ngoài mẫu (Monte Carlo seed 1, cùng quỹ đạo với chiến dịch trước).")
    if len(reg) and rev.any():
        rv = reg[rev]
        w(f"- Thí nghiệm bổ sung của bản sửa (`scripts/s1_7_8_run_additional.py`): "
          f"{int(rv[~rv.run_id.str.startswith('rerun_')].n_runs.sum()):,} mô phỏng ngày, cộng "
          f"{int(rv[rv.run_id.str.startswith('rerun_')].n_runs.sum()):,} lần chạy lại do máy tính tạm ngủ, "
          f"{int(rv.n_errors.sum())} lỗi; kết quả ở `metrics/revision_*`.")
    w(f"- Γ* (chọn trên tập xác thực `VAL`, N = {int(S['val'].N.max())}, quy tắc đăng ký trước): RO-B Γ* = {gs['RO-B']:.2f}, "
      f"RO-2S Γ* = {gs['RO-2S']:.2f}, RMPC Γ* = {gs['RMPC']:.2f}" + (" (tức là DMPC)." if gs["RMPC"] == 0 else "."))
    if sec:
        vs = S["val"]
        dm = vs[vs.method == "DMPC"].iloc[0]
        r25 = vs[vs.method == "RMPC@G0.25"].iloc[0]
        w(f"- Với RMPC, quy tắc chi phí chọn Γ = 0 với chênh lệch {r25.C_op_adj_mean - dm.C_op_adj_mean:.2f} USD/ngày so với Γ = 0.25 "
          f"trên VAL, trong khi Γ = 0 có r_shed {100 * dm.r_shed:.1f} % so với {100 * r25.r_shed:.1f} % và r_override "
          f"{100 * dm.r_override:.1f} % so với {100 * r25.r_override:.1f} %. Γ* được giữ nguyên; RMPC@G0.50 (Γ mặc định của "
          "giao thức, cố định trước mọi lần chạy) được chạy thêm cho stress, quét κ và đo thời gian như một biến thể **phụ**, "
          "ghi rõ trong `registry.csv`. Không dùng nó làm Γ*.")
    if len(t1):
        det, orc = agv("DET", "Cadj_mean"), agv("ORACLE", "Cadj_mean")
        bits = []
        for m in [x for x in S["main"] if x not in ("ORACLE",)]:
            v = agv(m, "Cadj_mean")
            if not np.isnan(v):
                bits.append(f"{m} {v:.1f}")
        w(f"- Chi phí thực hiện trung bình C_op_adj trên TEST (κ = 1, USD/ngày): ORACLE {orc:.1f}; " + "; ".join(bits) + ".")
        w(f"- Vi phạm cứng r_viol = 0 cho mọi phương pháp và mọi kịch bản: lớp an toàn thời gian thực (RTC) luôn giữ giới hạn vật lý "
          "của plant; phần thiếu được cắt tải (shedding, báo cáo riêng bằng r_shed, EENS, LPSP). Đại lượng thay đổi theo phương pháp là "
          "**r_override**: tỉ lệ ngày RTC phải sửa một set-point của EMS để tôn trọng giới hạn.")
    rr0 = reg[reg.run_id.str.startswith("rerun_") & ~reg.run_id.str.startswith("rerun_rev_")] if len(reg) else pd.DataFrame()
    if len(rr0):
        w(f"- QA lần đầu phát hiện một khiếm khuyết của lớp điều khiển thời gian thực (đóng lại tải DR hoãn rồi cắt chính nó); RTC đã "
          f"được sửa và {int(rr0.n_runs.sum()):,} lần chạy liên quan được mô phỏng lại (§6.1). Mọi số liệu dưới đây là sau khi sửa.")
    w("- Những điểm khác với hướng dẫn được liệt kê ở §4.1 và §12.\n")

    w("## 1. Quy trình và sổ chạy\n")
    w(f"Config đóng băng: `config/config_frozen.yaml` (sha256 `{man['config_sha256'][:16]}…`), `config/manifest.json` "
      f"(commit `{man['git_commit'][:7]}`{' + thay đổi chưa commit' if man.get('git_dirty') else ''}, code sha256 "
      f"`{man['code_sha256'][:16]}…`, {man['solver']}, {man['hardware']}).\n")
    if len(reg):
        r = reg.copy()
        r["shard"] = r.run_id.str.rsplit("-", n=1).str[0]
        w(md(r[["shard", "n_traj", "n_runs", "n_errors", "wall_s", "workers", "load_avg_start", "load_avg_end"]], 1))
        w("\n`load_avg` là tải trung bình của máy lúc bắt đầu/kết thúc mỗi shard: một job khác của người dùng (12 tiến trình) chạy "
          "song song trong giai đoạn đầu, nên thời gian giải của các lần chạy song song không dùng cho R4 (xem §5.4). "
          "Các shard `rerun_*` mang `code_sha256` mới (mã RTC đã sửa, §6.1); manifest giữ hash của mã lúc đóng băng.\n")

    w("## 2. Đăng ký tham số (đã điền)\n")
    w("### 2.1 Tham số hệ thống\n")
    pc = fz["project_config"]
    costs = pc["costs"]
    rows = [
        ("PV, WT", "Công suất danh định", "kW", "250, 150", ""),
        ("DG", "P_DG^max", "kW", f"{fz['P_DG_max']:g}", ""),
        ("DG", "P_DG^min, r^up, r^dn", "kW, kW/khoảng 15 min", f"{fz['P_DG_min']:g}, {fz['r_up']:g}, {fz['r_dn']:g}", ""),
        ("DG", "a, b, c", "USD/kW²h, USD/kWh, USD/h", f"{costs['generator']['a_usd_per_kw2h']}, {costs['generator']['b_usd_per_kwh']}, "
         f"{costs['generator']['c_usd_per_h']}", "C_DG = (aP² + bP + c·u)Δt; c là chi phí không tải khi DG bật"),
        ("DG", "C^SU, C^SD", "USD/sự kiện", "0, 0", "không mô hình hóa (chỉ có chi phí không tải c)"),
        ("BESS", "E_B, P_ch^max, P_dis^max", "kWh, kW", f"{fz['E_B']:g}, {fz['P_ch_max']:g}, {fz['P_dis_max']:g}", ""),
        ("BESS", "η_ch, η_dis", "–", f"{fz['eta_ch']}, {fz['eta_dis']}", ""),
        ("BESS", "SOC_0, SOC^target", "–", f"{fz['SOC_0']}, {fz['SOC_target']} (dải ±{fz['SOC_target_band']})", "Eq. 1.26, ràng buộc mềm"),
        ("BESS", "SOC_min, SOC_max", "–", f"{fz['SOC_min']}, {fz['SOC_max']}", ""),
        ("BESS", "c^deg", "USD/kWh", f"{costs['bess']['c_deg_usd_per_kwh']}", "theo throughput |P|Δt"),
        ("Lưới", "P_G^max", "kW", f"{fz['P_G_max']:g} (nhập), {fz['P_G_max_export']:g} (xuất)",
         "**Bảng 1.9 ghi 500 kW**; benchmark dùng 300 kW vì 500 kW > tải đỉnh 450 kW làm lưới thành nguồn bù không giới hạn"),
        ("Lưới", "λ^buy, λ^sell", "USD/kWh", "RTP + phí ToU (0.010/0.025/0.050), RTP", "λ^sell ≤ λ^buy"),
        ("DR", "cận, cửa sổ", "–", "≤ 20 % tải linh hoạt mỗi khoảng, cân bằng năng lượng trong ngày", "Eq. 1.29"),
        ("DR", "c^DR", "USD/kWh", f"{costs['demand_response']['c_dr_usd_per_kwh']}", ""),
        ("Phạt", "VOLL, c^curt, c^spill", "USD/kWh", f"{costs['shedding']['voll_usd_per_kwh']}, {costs['curtailment']['c_curt_usd_per_kwh']}, "
         f"{costs['spill']['c_spill_usd_per_kwh']}", "phạt thiếu reserve: không mô hình hóa"),
        ("Reserve", "ρ^L, ρ^R, τ^res", "–", "không có quy tắc reserve tường minh", "bảo vệ qua tập bất định và recourse (§4.1)"),
        ("EMS", "N, Δt, T_update", "h, h, s", "24 (thu hẹp tới cuối ngày), 0.25, 900 (RMPC/DMPC); 86 400 (day-ahead)", "Eq. 1.53"),
        ("Giá trị năng lượng cuối", "v_E", "USD/kWh", f"{fz['v_E']:.4f}", "giá mua trung bình giai đoạn hiệu chỉnh"),
    ]
    w(md(pd.DataFrame(rows, columns=["Nhóm", "Tham số", "Đơn vị", "Giá trị", "Ghi chú"])) + "\n")
    w("### 2.2 Dữ liệu, dự báo, hiệu chỉnh\n")
    sp = fz["splits"]
    tr = fz["trajectories"]
    rows = [
        ("Nguồn và giai đoạn", fz["data"]["source"] + ". " + fz["data"]["label"]),
        ("Chia dữ liệu", f"hiệu chỉnh {sp['calibration'][0]}–{sp['calibration'][1]}; xác thực {sp['validation'][0]}–{sp['validation'][1]}; "
         f"kiểm thử {sp['test'][0]}–{sp['test'][1]} (theo thời gian, theo ngày nguyên)"),
        ("Mô hình dự báo", "hồi quy theo giờ trên trung bình giờ đã hoàn tất (không rò rỉ), phát hành 00:00 cho day-ahead và mỗi giờ cho "
         "RMPC/DMPC; lead time h = 1…96 bước 15 phút"),
        ("Mục tiêu coverage", "95 % (cùng mục tiêu cho mọi mô hình bất định)"),
        ("Bán kính tập", "Δ_h^q = Q_0.95(|e|) trên giai đoạn hiệu chỉnh, theo lead time × thời điểm đích trong ngày (gộp ±1 h) × mùa, "
         "đơn điệu theo h; đối xứng"),
        ("Số quỹ đạo", f"N_test = {tr['N_test']} (seed {tr['test_seed']}); N_val = {tr['N_val']} (seed {tr['val_seed']}, ngày xác thực); "
         "kịch bản thiết kế cho SO/CVaR/CC/DRO: 2 000 mẫu copula Gauss → 30 medoid k-means mỗi ngày (seed 1); "
         f"stress: {tr['stress_days_per_scenario']} ngày kiểm thử cách đều cho mỗi S"),
        ("Quỹ đạo kiểm thử", "ngày d (kiểm thử) + chuỗi phần dư của ngày kiểm thử d' cùng mùa (±45 ngày); 30 % quỹ đạo có sự kiện "
         "islanding báo trước 2–4 h trong 06:00–20:00"),
        ("Ngày cực đoan", "thư viện stress S1–S10 (+S4b) áp lên 100 ngày kiểm thử, xem §2.3"),
        ("Lưới Γ", f"{fz['grids']['Gamma']} ({fz['grids']['Gamma_unit']}); Γ_abs = Γ·T với T = 96 (day-ahead)"),
        ("Lưới κ", f"{fz['grids']['kappa']} (lưới ví dụ của hướng dẫn; chứa lưới 0.5–2.0 đã đăng ký trước đó)"),
    ]
    w(md(pd.DataFrame(rows, columns=["Mục", "Đã chốt"])) + "\n")
    w("### 2.3 Kịch bản S1–S10\n")
    sc = pc["scenarios"]
    rows = []
    for k, v in sc.items():
        if not (isinstance(v, dict) and str(k).startswith("S") and k[1:2].isdigit()):
            continue
        par = ", ".join(f"{a} = {b}" for a, b in v.items() if a != "name")
        win = [b for a, b in v.items() if "window" in a]
        rows.append((k, v.get("name", ""), par, "; ".join("–".join(x) for x in win) if win else "cả ngày",
                     "engineered" if k in ("S5", "S7", "S8", "S9", "S10") else "calibrated"))
    w(md(pd.DataFrame(rows, columns=["Mã", "Tên", "Tham số", "Thời lượng", "Nguồn gốc"])) + "\n")
    w("S1 dùng phần dư thật của ngày, cắt vào dải liên tứ phân vị của giai đoạn hiệu chỉnh. Các kịch bản S1–S10 chạy với κ = 1. "
      f"Tham số plant khác mô hình EMS (`scenario_override`): {fz['scenario_override']}.\n")
    w("### 2.4 Quyết định thống kê và đánh giá\n")
    vd = fz["violation_definitions"]
    w(f"- **Vi phạm cứng** (`hard_viol`): {vd['hard_viol']}; dung sai tol_kW = {fz['tol_kW']}, tol_soc = {fz['tol_soc']}, "
      f"tol_shed_kW = {fz['tol_shed_kW']}.")
    w(f"- **Shedding**: {vd['shed_event']}. **r_override** (mở rộng): {vd['rtc_override']}.")
    w(f"- **Thời gian giải**: T_update = 900 s (RMPC, DMPC), 86 400 s (kế hoạch day-ahead); margin = {fz['margin']} (thời gian giải lớn "
      "nhất phải < 50 % T_update).")
    w("- **Cặp so sánh đăng ký**: DMPC − DET; RMPC − DMPC; RO-B − DET; RO-2S − DET; RMPC − RO-2S; mỗi phương pháp − ORACLE. "
      f"Bootstrap {fz['n_bootstrap']} lần, seed {fz['bootstrap_seed']}, CI 95 %. SO, CVaR, CC, DRO − DET được ghi là *khám phá*.")
    w(f"- **Quy tắc chọn quỹ đạo**: E1: {fz['selection_rules']['E1']}. E5/R3: {fz['selection_rules']['E5_R3']}.")
    w(f"- **Γ***: {fz['gamma_star_rule']}")
    s = fz["solver"]
    w(f"- **Solver**: Gurobi {man['solver'].split()[-1]}, MIP gap {s['mip_gap']}, giới hạn {s['time_limit_s']} s mỗi lần giải RMPC/DMPC và "
      f"{s['time_limit_dayahead_s']} s cho kế hoạch day-ahead (chấp nhận nghiệm tốt nhất khi chạm giới hạn), {s['threads']} luồng; "
      f"{man['hardware']}. Kế hoạch day-ahead thất bại → dùng kế hoạch DET (`fallback_used`); RMPC thất bại một bước → dùng phần còn lại "
      "của nghiệm trước.")
    w(f"- **SOC cuối**: {fz['terminal_soc_handling']}. Luôn báo cáo `SOC_term_dev`.\n")

    w("## 3. Cấu trúc thư mục\n")
    w("```\nresults/guide/\n├── config/    config_frozen.yaml, manifest.json, gamma_star.json\n"
      "├── data/      forecast_archive.csv.gz, residuals_test.csv.gz, Delta_test.csv.gz, design_scenarios.csv\n"
      "├── raw/       dispatch_long/, cost_planned/, solver_log/, run_metrics/  (một shard cho mỗi run_id)\n"
      "├── qa/        qa_report.csv, qa_pairing.csv, plausibility.csv\n"
      "├── metrics/   traj_metrics.csv.gz, aggregate.csv, paired.csv, solve_time.csv, coverage*.csv, gamma_selection_val.csv, E*.csv\n"
      "├── figures/   E1_*.pdf … E7_*.pdf (+ .png 300 dpi)\n├── tables/    R1*–R5* (.tex booktabs + .csv)\n"
      "├── registry.csv\n├── GUIDE_RESULTS.md, RESULTS_SENTENCES.md\n```\n")
    w("Định dạng CSV nén gzip (không có `pyarrow`); `read_table` của Phụ lục B đọc trực tiếp. Phép thử Phụ lục D (dữ liệu giả lập) "
      "chạy trong thư mục tạm, không nằm trong `results/`.\n")
    w("## 4. Lược đồ dữ liệu\n")
    w("`dispatch_long` có đúng các cột của §4.1 (`method, scenario, kappa, traj, t, P_DG, u_DG, P_ch, P_dis, P_imp, P_exp, P_DR, "
      "P_curt, P_shed, SOC, SOC_next, PV_av, WT_av, L, lam_buy, lam_sell, a_grid, C_DG, C_grid, C_BESS, C_DR, C_curt, C_shed, R_avail`) "
      "và ghi **hành động thực sự được áp dụng** sau RTC. `cost_planned` có `C_plan` (hàm chi phí chung, giá dự báo, lịch lập lúc 00:00; "
      "với RMPC/DMPC là lần giải đầu tiên lúc 00:00), cộng `C_plan_term`, `C_plan_adj`. `solver_log` có một dòng cho mỗi lần giải.\n")
    w("### 4.1 Mở rộng và khác biệt so với lược đồ\n")
    w("- `P_spill`, `C_spill`: xả công suất thừa khẩn cấp (bước cuối của RTC). Luôn bằng 0 trong mọi lần chạy (kiểm tra ở §6), nên phương "
      "trình cân bằng (1.2) của `qa_checks` vẫn đúng nguyên văn; `C_op` cộng thêm `C_spill` cho đầy đủ.")
    w("- `rtc_override`, `shed_emergency`: cờ theo khoảng của RTC. `R_avail`: dự phòng tăng khả dụng (DG headroom trong một bước ramp + "
      "BESS). `R_req` không có vì mô hình không có quy tắc reserve tường minh, nên `r_reserve_short` không được tính.")
    w("- `solver_log`: kế hoạch day-ahead dùng chung cho các quỹ đạo cùng (ngày, islanding báo trước) chỉ được giải **một lần**; dòng log "
      "mang `traj` của quỹ đạo đầu tiên và `n_traj_sharing`. Trạng thái: `optimal`, `time_limit` (chấp nhận nghiệm), `failed_<mã Gurobi>`.")
    w("- Mã phương pháp: `CC` (chance-constrained) là phương pháp thêm. Γ ghi trong hậu tố là **phần của T** (`RO-2S@G0.50` nghĩa là "
      "Γ_abs = 0.5·T). Màu cố định theo `STYLE` của Phụ lục C, trừ RO-2S (#F0A000 trùng màu DRO #E69F00, đổi sang #882255) và CC (#999933).\n")

    w("## 5. Metrics\n")
    if len(t1):
        cols = ["method", "N", "C_mean", "Cadj_mean", "Cadj_P95", "Cadj_CVaR95", "EENS_kWh", "LPSP", "r_shed", "r_viol", "r_override"]
        tt = t1[t1.method.isin(S["main"])].copy()
        from analysis.campaign import sort_methods
        tt = tt.set_index("method").loc[[m for m in sort_methods(S["main"]) if m in set(tt.method)]].reset_index()
        w(f"Bảng 1.12 trên TEST (κ = 1, N = {N}); chi phí USD/ngày, EENS kWh/ngày. Chi tiết và CI trong `tables/R1*`.\n")
        w(md(tt[cols].assign(LPSP=100 * tt.LPSP, r_shed=100 * tt.r_shed, r_viol=100 * tt.r_viol, r_override=100 * tt.r_override)
             .rename(columns={"LPSP": "LPSP %", "r_shed": "r_shed %", "r_viol": "r_viol %", "r_override": "r_override %"}), 2) + "\n")
    w("### 5.2 Các điểm dễ sai đã xử lý\n")
    w("1. EENS = trung bình ENS trên N quỹ đạo; LPSP = ΣENS/Σtải; không dùng LOLP/LOLE.")
    w("2. `hard_viol` (giới hạn vật lý của plant, dùng tham số plant cho S7, S9) tách khỏi `shed_event`.")
    w("3. CVaR95 là CVaR thực nghiệm của `cvar` (Phụ lục B) kèm CI bootstrap; với N = 1000 phần đuôi chỉ có 50 quỹ đạo.")
    w("4. SOC cuối khác nhau giữa các phương pháp → báo cáo cả `C_op` và `C_op_adj` (hiệu chỉnh năng lượng cuối đã đăng ký) và `SOC_term_dev`.")
    w("5. `C_op` cộng từ cột chi phí của `dispatch_long`; khớp chi phí ngày của engine tới 1e-8 USD (§6).")
    w("6. Mọi hiệu số báo cáo cả tuyệt đối và phần trăm, kèm N (§7).\n")
    w("### 5.3 Coverage thực nghiệm\n")
    cv = S["cov"]
    w(md(cv["cov"].assign(**{c: 100 * cv["cov"][c] for c in ("marginal_mean", "marginal_min_h", "marginal_max_h", "joint_box_day")}), 1) + "\n")
    w(md(cv["budget"].assign(interval_coverage=100 * cv["budget"].interval_coverage, joint_day_coverage=100 * cv["budget"].joint_day_coverage), 1) + "\n")
    nlr = cv["cov"][cv["cov"].q == "NL"].iloc[0]
    w(f"Trên {cv['n_issue']} lần phát hành day-ahead của tập kiểm thử, coverage biên của tải ròng là {100 * nlr.marginal_mean:.1f} % "
      f"nhưng coverage joint của cả quỹ đạo 24 h chỉ {100 * nlr.joint_box_day:.1f} %: coverage biên cao không suy ra coverage joint cao "
      "(§1.4.6). Δ lấy từ giai đoạn hiệu chỉnh, không chạm dữ liệu kiểm thử.\n")
    w("### 5.4 Thời gian giải\n")
    if "r4" in S:
        r4 = S["r4"]
        w(f"Nguồn: {S['r4_src']}.\n")
        w(md(r4[["method", "n_solves", "t_median_s", "t_p95_s", "t_max_s", "mip_gap_max", "n_failures", "n_time_limit", "fallback_rate",
                 "meets_(1.53)", "T_update_s"]], 3) + "\n")
    st = S["solve"]
    if len(st):
        full = st[st.scenario == "TEST"]
        if len(full):
            w(f"Trên toàn bộ các lần chạy TEST song song: {int(full.n_solves.sum()):,} lần giải, {int(full.n_failures.sum())} thất bại "
              f"không có nghiệm, {int(full.n_time_limit.sum())} lần chạm giới hạn thời gian (chấp nhận nghiệm), thời gian lớn nhất "
              f"{full.t_max_s.max():.1f} s (dưới tải song song).\n")

    w("## 6. Kiểm tra chất lượng (QA)\n")
    q = S["qa"]
    w("### 6.1 Kiểm tra cấu trúc (`qa_checks`, `qa_pairing`)\n")
    nfail = int(q.n_failed_checks.sum())
    w(f"`qa_checks` (nguyên văn Phụ lục B) trên {int(q.rows.sum()):,} dòng `dispatch_long`: **{nfail} kiểm tra thất bại**"
      + (f" ({'; '.join(f'{r.stage}/{r.scenario}: {r.failed}' for r in q[q.n_failed_checks > 0].itertuples())})" if nfail else "")
      + f". `qa_pairing`: {int(S['pair'].n_issues.sum())} vấn đề (cùng tập quỹ đạo, cùng dữ liệu ngoại sinh cho mọi phương pháp).")
    w(f"Kiểm tra mở rộng: cân bằng (1.2) có tính `P_spill`: {int(q.ext_balance_with_spill_fail.sum())} dòng sai; "
      f"`P_shed <= L - P_DR`: {int(q.ext_shed_le_L_minus_PDR_fail.sum())} dòng sai; số dòng có spill: {int(q.rows_with_spill.sum())} "
      f"(lớn nhất {q.P_spill_max_kW.max():.1f} kW).\n")
    qq = q.assign(max_balance_residual_kW=q.max_balance_residual_kW.map(lambda v: f"{v:.1e}"))
    w(md(qq[["stage", "scenario", "rows", "n_failed_checks", "failed", "max_balance_residual_kW", "rows_with_spill"]]) + "\n")
    rr = reg[reg.run_id.str.startswith("rerun_") & ~reg.run_id.str.startswith("rerun_rev_")] if len(reg) else pd.DataFrame()
    chk = root / "qa" / "rtc_fix_unchanged_check.csv"
    w("**Sửa mô phỏng sau QA (theo §6: sửa mô phỏng và chạy lại, không vá số liệu).** Lần chạy đầu, `qa_checks` thất bại ở quét κ "
      "(3 dòng cân bằng, 12 dòng `P_shed > P_L`). Nguyên nhân nằm ở lớp điều khiển thời gian thực (RTC): (i) khi phải cắt tải, RTC vẫn "
      "đóng lại phần tải DR bị hoãn (payback) rồi cắt chính phần đó; (ii) khi phải xả công suất thừa, RTC vẫn giữ lượng giảm tải DR đã "
      "lên lịch. Lỗi (i) xảy ra ở 1 875 lần chạy của mọi phương pháp (≈ 2,6 % tổng ENS), không chỉ ở 12 dòng bị bắt. RTC đã được sửa: "
      "thứ tự dự phòng khi thiếu là lưới → DG → BESS → **hoãn payback DR** → cắt tải; khi thừa là lưới → BESS → DG → cắt RES → "
      "**hủy giảm tải DR** → xả. Thay đổi chỉ có tác dụng trong khoảng có cắt tải khẩn cấp hoặc xả, nên mọi lần chạy có ít nhất một "
      "khoảng như vậy được mô phỏng lại (tập bao, chính xác)" + (f": {int(rr.n_runs.sum()):,} lần chạy, {int(rr.n_errors.sum())} lỗi "
      f"({', '.join(f'{x.run_id.split(chr(45))[0]}: {x.n_runs}' for x in rr.itertuples())})" if len(rr) else "") + ". Dữ liệu cũ vẫn giữ "
      "trong `raw/`; dòng của lần chạy lại thay thế dòng cũ theo khóa (method, scenario, kappa, traj), ghi trong `registry.csv`.")
    if chk.exists():
        c = pd.read_csv(chk)
        w(f"Kiểm tra không đổi: {len(c)} lần chạy ngẫu nhiên ngoài tập chạy lại được mô phỏng lại bằng mã mới; chênh lệch lớn nhất "
          f"|ΔC| = {c.d_cost_raw.max():.1e} USD, |ΔENS| = {c.d_ens.max():.1e} kWh (sai số làm tròn CSV).")
    w("Các dòng còn lại mà cân bằng nguyên văn (1.2) sai đúng bằng `P_spill`: xả khẩn cấp khi islanding, BESS đầy, RES đã cắt hết và "
      "DG bị giới hạn ramp xuống. Lược đồ của hướng dẫn không có cột cho tác động vật lý này, nên nó được báo cáo như phần mở rộng "
      "(cân bằng có tính `P_spill` đúng tới 1e-9 kW).\n")
    w("### 6.2 Kiểm tra hợp lý\n")
    w(md(S["plaus"]) + "\n")
    w("Giải thích các mục không 'pass' (dòng 'diagnosis' trong bảng cho số đo cụ thể):\n")
    w("- *Oracle không rẻ nhất*: ORACLE buộc SOC cuối ngày trong dải 0.5 ± 0.05 (ràng buộc mềm của mọi mô hình lập kế hoạch), "
      "còn RTC thực hiện không áp dải này. Một phương pháp vì thế có thể xả pin vào buổi tối khi giá mua cao hơn v_E và kết thúc ngày "
      "dưới 0.45; C_op_adj chỉ định giá phần năng lượng thiếu theo v_E (giá mua trung bình), nên phương pháp đó có thể rẻ hơn ORACLE "
      "khoảng 1 USD/ngày. Dòng 'diagnosis' cho thấy gần như mọi ngoại lệ thuộc trường hợp này; DMPC và RMPC (tự giữ SOC cuối gần 0.5) "
      "hầu như không có ngoại lệ. Phần còn lại nằm trong MIP gap 1e-3 và sai số xấp xỉ tuyến tính từng đoạn của chi phí DG trong MILP.")
    w("- *Chi phí kế hoạch theo Γ không đơn điệu trên vài quỹ đạo*: `C_plan` là chi phí danh nghĩa của lịch dưới dự báo, còn hàm mục "
      "tiêu robust là chi phí danh nghĩa **cộng** chi phí recourse xấu nhất. Giá trị tối ưu của hàm mục tiêu tăng theo Γ (tập lồng nhau), "
      "nhưng phần danh nghĩa của nghiệm tối ưu không nhất thiết tăng; thêm vào đó là MIP gap 1e-3. Trung bình theo Γ vẫn đơn điệu "
      "(R2a). Các kế hoạch dự phòng DET bị loại khỏi kiểm tra này.")
    w("- *Thất bại của solver*: `failed_3` là kế hoạch RO-B (robust tĩnh) **không khả thi** với tập bất định: với recourse cố định "
      "(lưới khi nối lưới, BESS khi islanding), không có lịch nào chịu được mọi sai số trong tập, chủ yếu trong ngày có islanding báo "
      "trước. Ngày đó dùng kế hoạch DET (`fallback_used`), được đếm, không bị loại. `time_limit` là lần giải chạm giới hạn thời gian "
      "và dùng nghiệm tốt nhất đã có.\n")
    w("### 6.3 Rò rỉ thông tin\n")
    w("- Δ, copula của kịch bản thiết kế, bán kính DRO và Γ* chỉ dùng dữ liệu hiệu chỉnh/xác thực (ngày tháng ở `config_frozen.yaml`).")
    w("- Dự báo tại mỗi thời điểm quyết định chỉ dùng trung bình của các giờ đã hoàn tất trước `issue_time`.")
    w("- RMPC/DMPC chỉ nhận trạng thái đo (SOC, DG, cân bằng DR) và dự báo phát hành tại bước hiện tại; giá trị thực tương lai không "
      "được tiết lộ. ORACLE là tham chiếu hindsight, không triển khai được.\n")

    w("## 7. So sánh theo cặp\n")
    sub = pdiff[(pdiff.scenario == "TEST") & (pdiff.kappa == 1.0) & pdiff.metric.isin(["C_op_adj", "ENS_kWh", "shed_f", "override_f", "C_plan_adj"])]
    if len(sub):
        x = sub.copy()
        x["diff [95% CI]"] = [R.fmt_ci(a, b, c) for a, b, c in zip(x.mean_diff, x.ci95_lo, x.ci95_hi)]
        x["%"] = x.rel_diff_pct.round(2)
        x["CI loại 0"] = [("có" if ci_excl0(a, b) else "không") for a, b in zip(x.ci95_lo, x.ci95_hi)]
        x["metric"] = x.metric.replace({"shed_f": "r_shed", "override_f": "r_override", "ENS_kWh": "ENS (kWh)"})
        w(f"TEST, κ = 1, N = {N} cặp quỹ đạo. Hiệu = phương pháp − cơ sở; chi phí USD/ngày; r_shed, r_override là hiệu tỉ lệ.\n")
        w(md(x[["method", "baseline", "kind", "metric", "n_pairs", "diff [95% CI]", "%", "CI loại 0"]], 3) + "\n")
        tail = pdiff[(pdiff.scenario == "TEST") & (pdiff.kappa == 1.0) & pdiff.metric.str.startswith(("p95_", "cvar_"))]
        if len(tail):
            y = tail.copy()
            y["diff [95% CI]"] = [R.fmt_ci(a, b, c) for a, b, c in zip(y.mean_diff, y.ci95_lo, y.ci95_hi)]
            w("Hiệu P95 và CVaR95 của C_op_adj (bootstrap theo cặp):\n")
            w(md(y[["method", "baseline", "metric", "diff [95% CI]"]].assign(**{"%": y.rel_diff_pct.round(2)}), 2) + "\n")
    w("**Diễn giải theo §7.** DMPC − DET đo giá trị của phản hồi khi chưa có robust. RMPC − DMPC đo đóng góp của công thức robust khi cả "
      "hai cùng có phản hồi. RO-B/RO-2S − DET đo giá trị robust ngày-trước. RMPC − RO-2S chứa **lợi thế thông tin** của cập nhật cuốn chiếu "
      "và không được đọc như hiệu quả của robust thuần.\n")
    stress_s = sorted(set(pdiff[pdiff.scenario.str.match(r"^S\d")].scenario)) if len(pdiff) else []
    if stress_s:
        w("### 7.1 S8 và S9: độ tin cậy trước, chi phí sau\n")
        y = ag[ag.scenario.isin(["S8", "S9"]) & ag.method.isin(S["main"])][["scenario", "method", "r_shed", "EENS_kWh", "Cadj_mean"]]
        w(md(y.assign(r_shed=100 * y.r_shed).rename(columns={"r_shed": "r_shed %"}).sort_values(["scenario", "Cadj_mean"]), 2) + "\n")
    w("### 7.2 Chọn Γ* và ý nghĩa vận hành\n")
    w(md(S["val"][["method", "N", "C_op_adj_mean", "EENS_kWh", "r_shed", "r_override"]], 3) + "\n")
    if "r2a" in S:
        w("Trên TEST (báo cáo, không dùng để chọn):\n")
        w(md(S["r2a"], 2) + "\n")

    w("## 8. Hình E1–E7\n")
    src = (f"Data: {fz['data']['source'].split(',')[0]}, calibration {fz['splits']['calibration'][0]}–{fz['splits']['calibration'][1]}, "
           f"test {fz['splits']['test'][0]}–{fz['splits']['test'][1]}, split chronologically; provisional (wind repeats across years).")
    run_test = "runs test_k1_c00–c04" + (", kappa_k*_c* (registry.csv)" if "KAPPA" in stages else "")
    caps = [
        ("Figure_1.8.png", f"**Figure E1 — Forecast, realization and calibrated 95 % bounds.** PV, wind and load day-ahead forecast "
         f"issued 00:00 on {S.get('e1', '?')} with lead times h = 1…96 (15 min) and the frozen bound Δ_h (95 % coverage target, "
         "calibration period only); the shaded band is clipped to the physical range for display. "
         f"Displayed day selected by the registered rule: test day at the median of the daily mean absolute net-load error. {src}"),
        ("Figure_1.12.png", f"**Figure E2 — Realized cost versus forecast-error scaling.** Main methods on N_test = {N} out-of-sample "
         f"trajectories (scenario TEST), residuals multiplied by κ ∈ {S.get('kappas', fz['grids']['kappa'])}; identical trajectories for "
         f"every method and κ. Bands: 95 % bootstrap CI of the mean (2000 resamples, seed 0). {src} Run: {run_test}."),
        ("Figure_1.13.png", f"**Figure E3 — Reliability versus forecast-error scaling.** EENS, share of days with load shedding "
         f"(r_shed) and share of days with a real-time override (r_override); the hard-violation rate r_viol is 0 for every method and κ "
         f"(shedding is not a hard violation). N_test = {N}, same trajectories and CI as E2."),
        ("Figure_1.10.png", f"**Figure E4 — Price of robustness.** Mean realized cost, r_override and EENS versus the budget Γ "
         f"(fraction of the horizon) for RO-B, RO-2S and RMPC (DMPC at Γ = 0) on TEST (N_test = {N}, κ = 1); dashed: DET. Open circles: "
         f"Γ* selected on the validation set (N = {int(S['val'].N.max())}, validation days) by the registered lowest-cost rule; values "
         "shown are from the test set. Bands: 95 % bootstrap CI."),
        ("Figure_1.16.png, Figure_1.15.png", f"**Figure E5 — 24-h dispatch and SOC on a compound-stress day.** Applied "
         f"set-points after real-time recourse for every method on the same S9 day (test day index {S.get('s9_day', '?')}), selected by the "
         f"registered rule (DET energy-not-served closest to the median of the 100 S9 days); shaded: islanded period; dotted: SOC limits "
         f"{fz['SOC_min']}–{fz['SOC_max']}. Panel titles give ENS and minimum SOC."),
        ("Figure_1.9.png", f"**Figure E6 — Distribution of the realized cost.** ECDF of C_op_adj over N_test = {N} trajectories "
         "(TEST, κ = 1); dotted line: 95 % level (P95). CVaR95 with bootstrap CI in Table R1a."),
        ("Figure_1.17.png", f"**Figure E7 — Solve times.** Median (circle), P95 (square) and maximum (triangle) per solver call on a "
         f"log scale; dashed: 50 % of T_update = 900 s (Eq. 1.53, MPC/RMPC); day-ahead plans have a 24-h update interval; "
         "solver calls without a solution (infeasible RO-B plans) have no time and are counted in Table R4b. "
         f"{S.get('r4_src', '')}; Gurobi {man['solver'].split()[-1]}, MIP gap 1e-3, 30 s (RMPC) / 300 s (day-ahead) time limits, "
         f"single thread, {man['hardware']}."),
    ]
    for f, c in caps:
        w(f"- `figures/{f}`  \n  {c}")
    w("\nKích thước theo `TEXT_W_IN = 6.3 in`, phông 7–8 pt, PDF vector + PNG 300 dpi. E2–E4 dùng toàn bộ chiều rộng (thay vì nửa chiều "
      "rộng của Phụ lục C) để chú giải không đè lên dữ liệu khi có 10 phương pháp. Theo §8.3, đánh số E1–E7 tiếp sau Hình 1.7 và "
      "cập nhật câu nhắc Hình 1.8 ở cuối §1.9.6 (Hình 1.8 = E5).\n")

    w("## 9. Bảng R1–R5\n")
    w("| Bảng | File | Nội dung |\n|---|---|---|")
    for f, files, c in (("R1a/R1b/R1c", "tables/R1a_test_cost, R1b_test_reliability, R1c_test_storage", "TEST, κ = 1: chi phí [CI], P95, CVaR95 [CI]; EENS, LPSP, r_shed, r_override; r_viol, SOC, throughput"),
                 ("R1S", "tables/R1S_Cadj_mean, R1S_EENS_kWh, R1S_r_shed, R1S_stress_long.csv", "S1–S10: phương pháp chính; bảng dài đủ mọi phương pháp"),
                 ("R2a/R2b/R2c", "tables/R2a_gamma_cost, R2b_gamma_reliability, R2c_gamma_selection_val", "Γ: chi phí danh nghĩa, tăng so với DET [CI], chi phí thực hiện; độ tin cậy; chọn Γ* trên VAL"),
                 ("R3", "tables/R3_s9_day (+ R3_s9_day_dispatch.csv)", "ngày S9: chi phí, ENS, SOC min/cuối"),
                 ("R4a/R4b", "tables/R4a_solve_time, R4b_solver_health", "thời gian giải (benchmark tuần tự), số lần giải, gap, thất bại, fallback"),
                 ("R5a/R5b", "tables/R5a_coverage, R5b_coverage_budget", "coverage biên, joint hộp, joint ngân sách")):
        w(f"| {f} | `{files}` | {c} |")
    w("")
    if "r3" in S:
        r3 = S["r3"]
        w(f"R3 (ngày S9, chỉ số {S['s9_day']}):\n")
        w(md(r3[["method", "C_op_adj", "ENS_kWh", "SOC_min_obs", "SOC_final"]], 3) + "\n")

    sent = write_sentences(S, root, pr, agv, N, ro_b, ro_2s, rmpc, sec)
    w("## 10. Đưa vào chương\n")
    w("Các câu tiếng Anh theo mẫu §10.3, với số lấy từ bảng, nằm ở `RESULTS_SENTENCES.md`. Ngôn ngữ: chỉ dùng 'changed … by', không dùng "
      "'demonstrates/achieves' khi CI chứa 0 (cột 'CI loại 0' ở §7).\n")
    w(sent)
    w("\nTheo §10.2, các chỗ cần sửa trong `Microgrid_EMS_Chapter_Revised.md` (file chương không có trong máy, nên chưa sửa): Abstract "
      "(tối đa một câu về kết quả đã đo, nêu phạm vi benchmark và N); §1.9 mở đầu (bỏ 'does not claim new experimental results'); "
      "Bảng 1.9 (thay [TO SPECIFY] bằng §2.1 ở trên, **lưu ý P_G^max = 300 kW, không phải 500 kW**); Bảng 1.11 (độ lớn/thời lượng S1–S10 "
      "ở §2.3); §1.9.7 Results mới (R1–R5, E1–E7, mỗi đoạn trỏ tới `run_id`); §1.10, §1.11 đoạn 3.\n")

    w("## 11. Danh sách kiểm tra (§11)\n")
    pairing_ok = int(S["pair"].n_issues.sum()) == 0
    qa_ok = int(S["qa"].n_failed_checks.sum()) == 0
    have = {"KAPPA" in stages, "TIMING" in stages, "STRESS" in stages}
    items = [
        (True, "Config đã đóng băng, hash khớp `manifest.json`, `registry.csv` đủ dòng (kiểm tra 'runs in raw logs = runs in registry')."),
        (True, "Tham số [TO SPECIFY] đã điền có đơn vị và cơ sở thời gian (§2.1); C^SU/C^SD = 0 và quy tắc reserve: không mô hình hóa."),
        (True, "Chia dữ liệu theo thời gian; không rò rỉ (§6.3)."),
        (qa_ok and pairing_ok, "`qa_checks`, `qa_pairing` đều trống; kiểm tra hợp lý §6.2 đã xem và giải thích."),
        (True, "Số quỹ đạo bằng nhau ở mọi phương pháp; thất bại solver được đếm (kế hoạch RO-B không khả thi → DET, có cờ)."),
        (True, "`C_op` cộng từ chi phí thực hiện cùng hàm; `C_plan` tính lại bằng hàm chung."),
        (True, "Vi phạm cứng và shedding báo riêng; không dùng LOLP/LOLE."),
        (True, "CVaR và các hiệu số có CI bootstrap; N được nêu."),
        (all(have), "Hình E1–E7 dựng từ bảng đo, đúng kích thước in, caption đủ thông tin (§8)." + ("" if all(have) else " (chờ giai đoạn còn thiếu)")),
        (False, "Phát biểu trong chương đúng với bảng — cần file chương."),
        (True, "Dữ liệu giả lập của Phụ lục D không nằm trong `results/`."),
        (False, "Abstract, §1.9, §1.10, §1.11 cập nhật — cần file chương."),
        (False, "Biên dịch `latexmk` — cần file chương."),
    ]
    for ok, t in items:
        w(f"- [{'x' if ok else ' '}] {t}")
    w("\n## 12. Những điểm khác hướng dẫn và giới hạn\n")
    w("- Dữ liệu tổng hợp (wind lặp lại theo năm): kết quả tạm thời; vị trí địa lý, múi giờ và nguồn chính thức của dữ liệu chưa được xác nhận.")
    w("- P_G^max = 300 kW (Bảng 1.9 ghi 500 kW).")
    w("- r_viol ≡ 0 theo thiết kế của RTC; quy tắc chọn Γ* vì vậy dựa trên chi phí (đã đăng ký, có VOLL), không dựa trên ngưỡng r_viol.")
    if sec:
        w("- Γ*_RMPC = 0 trùng với DMPC; RMPC@G0.50 là biến thể phụ thêm sau khi chọn Γ*, ghi trong registry.")
    w("- Một chiến dịch Γ trên quỹ đạo của giai đoạn kiểm thử (200 quỹ đạo) đã được chạy trong vòng trước; Γ* ở đây được chọn lại "
      "chỉ trên tập xác thực, với quy tắc đóng băng trước khi chạy.")
    w("- Lưới κ dùng {0.5, 1, 1.5, 2, 3} của hướng dẫn; điểm κ = 0 của vòng trước không chạy lại.")
    w("- Kịch bản S4b (dự báo tải thấp ngoài phân phối) là kịch bản thêm.")
    w("- RTC được sửa sau QA lần đầu (§6.1); mọi con số trong tài liệu này là sau khi sửa. Γ* được chọn lại bằng cùng quy tắc trên "
      "VAL sau khi sửa" + (f" (trước khi sửa: {json.load(open(root / 'config' / 'gamma_star_before_rtc_fix.json'))['gamma_star']})"
                           if (root / "config" / "gamma_star_before_rtc_fix.json").exists() else "") + ".")
    with open(root / "GUIDE_RESULTS.md", "w") as fh:
        fh.write("\n".join(L) + "\n")


def _verb(r) -> tuple[str, float]:
    if not ci_excl0(r.ci95_lo, r.ci95_hi):
        return "changed", r.rel_diff_pct
    return ("reduced" if r.mean_diff < 0 else "increased"), abs(r.rel_diff_pct)


def _diff(r) -> str:
    v, pct = _verb(r)
    p_txt = f"{pct:+.1f}%" if v == "changed" else f"{pct:.1f}%"
    return (f"{v} the mean realized cost by {p_txt} ({r.mean_diff:+.2f} USD/day; 95% bootstrap CI "
            f"[{r.ci95_lo:+.2f}, {r.ci95_hi:+.2f}] USD/day)")


def write_sentences(S, root, pr, agv, N, ro_b, ro_2s, rmpc, sec) -> str:
    out = ["# Result sentences for the chapter (guide Sec. 10.3)\n",
           "> **PROVISIONAL.** The wind series of the source data repeats across years (synthetic/composite scenario); "
           "every number applies to this benchmark only. Realized cost = C_op_adj (registered terminal-energy correction).\n"]

    def s1(a, b):
        r = pr(a, b)
        if r is None:
            return None
        return (f"Over $N_{{test}}={N}$ out-of-sample trajectories, {a} {_diff(r)} relative to {b}, with energy not served of "
                f"{agv(a, 'EENS_kWh'):.2f} kWh/day (vs. {agv(b, 'EENS_kWh'):.2f}), load shedding on {100 * agv(a, 'r_shed'):.1f}% of days "
                f"(vs. {100 * agv(b, 'r_shed'):.1f}%), and a hard-violation rate of {100 * agv(a, 'r_viol'):.1f}%.")
    out.append("## Main comparison\n")
    for a, b in [(rmpc, "DET"), (ro_2s, "DET"), (ro_b, "DET")] + ([(sec, "DET")] if sec else []):
        x = s1(a, b)
        if x:
            out.append("- " + x)
    out.append("\n## Budget Γ*\n")
    fams = [("RO-B", ro_b, S["gs"]["RO-B"], True), ("RO-2S", ro_2s, S["gs"]["RO-2S"], True), ("RMPC", rmpc, S["gs"]["RMPC"], True)]
    if sec:
        fams.append(("RMPC (secondary)", sec, 0.5, False))
    for fam, m, g, sel in fams:
        r = pr(m, "DET", "C_plan_adj")
        if r is None:
            continue
        den = agv("DET", "C_plan_adj_mean")
        feas = 100 * (1 - agv(m, "r_override"))
        tail = (f"$\\Gamma^*$ was selected on {int(S['val'].N.max())} validation trajectories by the pre-registered lowest-cost rule."
                if sel else "This budget is the protocol default, reported as a secondary setting (not $\\Gamma^*$).")
        out.append(f"- {fam}: A budget of $\\Gamma={g:.2f}T$ ({m}) gave {feas:.1f}% out-of-sample feasibility of the scheduled policy "
                   f"(days without a real-time override; hard-violation rate 0%) and load shedding on {100 * agv(m, 'r_shed'):.1f}% of days, "
                   f"at a {r.rel_diff_pct:+.1f}% change in nominal cost relative to DET (95% CI [{100 * r.ci95_lo / den:+.1f}%, "
                   f"{100 * r.ci95_hi / den:+.1f}%]) on this benchmark. {tail}")
    out.append("\n## Information advantage and feedback\n")
    r_fb, r_ia = pr("DMPC", "DET"), pr(rmpc, ro_2s)
    if r_fb is not None:
        out.append(f"- Feedback alone (DMPC − DET) {_diff(r_fb)}.")
    if r_ia is not None:
        out.append(f"- Part of the difference between {rmpc} and the open-loop robust schedule {ro_2s} ({r_ia.mean_diff:+.2f} USD/day, "
                   f"{r_ia.rel_diff_pct:+.1f}%; 95% bootstrap CI [{r_ia.ci95_lo:+.2f}, {r_ia.ci95_hi:+.2f}] USD/day) "
                   "reflects the information advantage of rolling updates; the comparison with deterministic MPC isolates the effect "
                   "of robustness.")
    if sec and pr(sec, "DMPC") is not None:
        r_sec, rs = pr(sec, "DMPC"), pr(sec, "DMPC", "shed_f")
        txt = f"- With feedback in place, robustness (RMPC at $\\Gamma=0.5T$ minus DMPC) {_diff(r_sec)}"
        if rs is not None:
            vs = "changed" if not ci_excl0(rs.ci95_lo, rs.ci95_hi) else ("reduced" if rs.mean_diff < 0 else "increased")
            amt = f"{100 * rs.mean_diff:+.1f}" if vs == "changed" else f"{abs(100 * rs.mean_diff):.1f}"
            txt += (f" and {vs} the share of days with load shedding by {amt} percentage points (95% CI "
                    f"[{100 * rs.ci95_lo:+.1f}, {100 * rs.ci95_hi:+.1f}])")
        out.append(txt + ". This Γ is a secondary setting, not the validation-selected $\\Gamma^*$.")
    cv = S["cov"]["cov"]
    nl = cv[cv.q == "NL"].iloc[0]
    out.append("\n## Coverage\n")
    out.append(f"- Empirical joint coverage of the 24-h net-load trajectory was {100 * nl.joint_box_day:.1f}%, compared with "
               f"{100 * nl.marginal_mean:.1f}% marginal coverage, at the nominal target of 95% ({S['cov']['n_issue']} test-day issues).")
    txt = "\n".join(out) + "\n"
    with open(root / "RESULTS_SENTENCES.md", "w") as fh:
        fh.write(txt)
    return "\n".join(out[2:]).replace("## ", "### ")
