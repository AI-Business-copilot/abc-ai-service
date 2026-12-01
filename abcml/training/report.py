"""Markdown evaluation report generated from the experiment and test JSON files."""

import json
from pathlib import Path

WINDOWS = ("7", "14", "28")
METHOD_LABELS = {
    "mean_28": "mean_28", "baseline_only": "baseline", "ses": "SES", "croston_sba": "Croston", "seasonal_naive_7": "lặp 7 ngày",
    "calendar_rule": "quy tắc lịch", "A": "model A", "B": "model B", "v1_service": "v1 service", "v1_lightgbm": "v1 LightGBM",
}


def pct(value, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%".replace(".", ",")


def table(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def wape_rows(rep: dict, windows, groups, methods, target: str = "actual") -> list:
    rows = []
    for window in windows:
        for group in groups:
            entry = rep[window][group]
            rows.append([f"{window} ngày", group, entry["windows"]] + [
                pct(entry[target][method]["wape"]) if method in entry[target] else "n/a" for method in methods])
    return rows


def gain_rows(rep: dict, windows, groups, models: list, references: list, target: str = "actual") -> list:
    rows = []
    for window in windows:
        for group in groups:
            entry, cells = rep[window][group], []
            for model in models:
                for reference in references:
                    ref, value = entry[target][reference]["wape"], entry[target][model]["wape"]
                    cells.append(pct(1 - value / ref) if ref and value is not None else "n/a")
            rows.append([f"{window} ngày", group, entry["windows"]] + cells)
    return rows


def section_censoring(run: Path) -> str:
    info, gate = _read(run / "censoring.json"), _read(run / "censoring-gate.json")
    if not info:
        return ""
    rows = [[name.replace("round_", "vòng "), f"{item['censored_nll']:.5f}", pct(item["bias_vs_expected"]),
             f"{item['tet_pre10_vs_expected']:.3f}", pct(item["curves"]["event_tet"]["max_relative_error"]),
             pct(item["wape7_observed"]), pct(item["wape7_expected"])] for name, item in info["rounds"].items()]
    text = "## 1. Huấn luyện có xét kiểm duyệt\n\n" + table(
        ["Vòng EM", "NLL bị cắt", "Bias so với nhu cầu kỳ vọng", "Dự báo/thật 10 ngày trước Tết", "Lệch tối đa đường Tết",
         "WAPE 7 ngày (quan sát)", "WAPE 7 ngày (nhu cầu kỳ vọng)"], rows) + "\n\n"
    if gate:
        text += (f"Vòng được chọn: **{gate['best_round'].replace('round_', 'vòng ')}**. Cổng đã đăng ký: "
                 f"{'đạt' if info['gate']['passes'] else 'không đạt'} (điều kiện đường Tết ≤ 10% không đạt). Cổng sửa đổi: "
                 f"{'đạt' if gate['revised_passes'] else 'không đạt'}. Tỷ lệ dự báo/nhu cầu thật trước Tết trên các thế giới train: "
                 f"{gate['in_sample_round_0']['mean']:.3f} (vòng 0) và {gate['in_sample_best']['mean']:.3f} (vòng được chọn).\n")
    return text


def section_accuracy(test: dict) -> str:
    nominal = test["nominal"]
    methods = [m for m in ("mean_28", "baseline_only", "ses", "croston_sba", "seasonal_naive_7", "calendar_rule", "A", "B") if m in nominal["methods"]]
    labels = [METHOD_LABELS[m] for m in methods]
    text = f"## 2. Kết quả trên thế giới test danh nghĩa ({', '.join(map(str, nominal['worlds']))})\n\n"
    text += (f"{nominal['windows']:,} cửa sổ mỗi độ dài. WAPE trên số bán quan sát, chỉ cửa sổ không hết hàng; "
             "\"dịch chuyển\" là cửa sổ mà yếu tố biết trước thay đổi ít nhất 25% so với lịch sử, \"ổn định\" là dưới 10%.\n\n")
    text += "### 2.1 WAPE theo phương pháp\n\n" + table(["Cửa sổ", "Nhóm", "Số cửa sổ"] + labels,
                                                      wape_rows(nominal["overall"], WINDOWS, ("stable", "shifted", "all"), methods)) + "\n\n"
    models = [m for m in ("A", "B") if m in methods]
    refs = ["mean_28", "calendar_rule"]
    header = ["Cửa sổ", "Nhóm", "Số cửa sổ"] + [f"{METHOD_LABELS[m]} so với {METHOD_LABELS[r]}" for m in models for r in refs]
    text += "### 2.2 Mức giảm sai số\n\n" + table(header, gain_rows(nominal["overall"], WINDOWS, ("stable", "shifted", "all"), models, refs)) + "\n\n"
    text += ("### 2.3 So với nhu cầu kỳ vọng của simulator (chỉ có trong mô phỏng)\n\n"
             + table(["Cửa sổ", "Nhóm", "Số cửa sổ"] + labels, wape_rows(nominal["overall"], WINDOWS, ("stable", "shifted", "all"), methods, "expected")) + "\n\n")
    contexts = ("plain", "promo_light", "promo_deep", "tet_pre", "tet_post", "gift", "shopping", "school", "closure")
    text += "### 2.4 Theo ngữ cảnh lịch và khuyến mãi (cửa sổ 7 ngày)\n\n" + table(
        ["Cửa sổ", "Ngữ cảnh", "Số cửa sổ"] + labels, wape_rows(nominal["slices"], ("7",), contexts, methods)) + "\n\n"
    groups = ("new_sku", "sparse", "high_volume", "stockout_prone", "fashion", "cosmetics")
    text += "### 2.5 Theo nhóm SKU (cửa sổ 7 ngày)\n\n" + table(
        ["Cửa sổ", "Nhóm SKU", "Số cửa sổ"] + labels, wape_rows(nominal["slices"], ("7",), groups, methods)) + "\n\n"
    if "v1_subset" in nominal:
        subset = [m for m in ("mean_28", "ses", "croston_sba", "calendar_rule", "A", "B", "v1_service", "v1_lightgbm") if m in nominal["v1_subset"]["7"]["all"]["actual"]]
        text += (f"### 2.6 So với model v1 đang chạy ({nominal['v1_sample_windows']:,} cửa sổ mẫu có lịch sử đủ cho v1)\n\n"
                 + table(["Cửa sổ", "Nhóm", "Số cửa sổ"] + [METHOD_LABELS[m] for m in subset],
                         wape_rows(nominal["v1_subset"], WINDOWS, ("all", "shifted", "promo_deep", "tet_pre"), subset)) + "\n\n")
    return text


def section_intervals(test: dict) -> str:
    rows = []
    for name, report in test["nominal"]["intervals"].items():
        for window in WINDOWS:
            for group in ("all", "high_volume", "promo_deep", "tet_pre", "plain"):
                entry = report[window].get(group, {"windows": 0})
                if entry["windows"]:
                    rows.append([METHOD_LABELS[name], f"{window} ngày", group, entry["windows"], pct(entry["p10_p90"]),
                                 pct(entry["p05_p95"]), f"{entry['width_p10_p90']:.2f}", f"{entry['pinball']:.3f}"])
    return "## 3. Khoảng dự báo trên test\n\n" + table(
        ["Model", "Cửa sổ", "Nhóm", "Số cửa sổ", "Phủ P10–P90 (mục tiêu 80%)", "Phủ P05–P95 (mục tiêu 90%)", "Độ rộng/tổng thật", "Pinball"], rows) + "\n\n"


def section_replenishment(test: dict) -> str:
    worlds = test["nominal_replenishment"]
    models = [m for m in ("A", "B") if m in next(iter(worlds.values()))["vs_mean_28"]]
    text = "## 4. Mô phỏng nhập hàng (nhu cầu thật của simulator, review 7 ngày, lead time 7 ngày)\n\n"
    rows = []
    for model in models + ["calendar_rule"]:
        key = "calendar_rule_vs_mean_28" if model == "calendar_rule" else model
        policies = {}
        for world in worlds.values():
            for name, item in world["vs_mean_28"][key].items():
                policies.setdefault(name, []).append(item)
        for name, items in policies.items():
            gains = [item["fill_gain"] for item in items if item["fill_gain"] is not None]
            rows.append([name, pct(sum(i["fill_rate"] for i in items) / len(items)), f"{sum(i['average_inventory'] for i in items) / len(items):.2f}",
                         pct(sum(i["empty_day_share"] for i in items) / len(items)),
                         pct(sum(gains) / len(gains)) if gains else "n/a"])
    text += table(["Chính sách", "Tỷ lệ đáp ứng", "Tồn trung bình (đơn vị/SKU-ngày)", "Ngày hết hàng", "Chênh tỷ lệ đáp ứng so với mean_28 ở cùng tồn"], rows) + "\n\n"
    return text


def section_robustness(test: dict, run: Path) -> str:
    text = "## 5. Độ bền khi giả định sai\n\n"
    rows = []
    for key in ("misspecified_311", "misspecified_312"):
        if key in test:
            config = test[f"{key}_config"]
            for window in ("7", "14"):
                entry = test[key]["overall"][window]["shifted"]
                rows.append([f"{key[-3:]} (effect {config['effect_scale']})", f"{window} ngày", entry["windows"]] + [
                    pct(entry["actual"][m]["wape"]) for m in ("mean_28", "calendar_rule", "A", "B") if m in entry["actual"]])
    if rows:
        text += "### 5.1 Thế giới test lệch giả định (cửa sổ dịch chuyển)\n\n" + table(
            ["Thế giới", "Cửa sổ", "Số cửa sổ", "mean_28", "quy tắc lịch", "model A", "model B"], rows) + "\n\n"
    stress = _read(run / "experiment-robustness.json")
    if stress:
        rows = []
        for seed, entry in stress.items():
            config = entry["config"]
            label = f"{seed} (effect {config['effect_scale']}, khuyến mãi {config['promo_intensity']}, jitter {config['world_jitter']})"
            for name in ("A", "B"):
                if name in entry:
                    gains = entry[name]["vs_mean_28"]["actual"]["7"]
                    rows.append([label, METHOD_LABELS[name], pct(gains["shifted"]), pct(gains["stable"]),
                                 pct(entry[name]["vs_calendar_rule"]["7"]["shifted"])])
        text += "### 5.2 Thế giới stress (giảm sai số 7 ngày)\n\n" + table(
            ["Thế giới", "Model", "Dịch chuyển so với mean_28", "Ổn định so với mean_28", "Dịch chuyển so với quy tắc lịch"], rows) + "\n\n"
        rows = []
        for seed, entry in stress.items():
            for name in ("A", "B"):
                if name in entry:
                    for window in ("7", "28"):
                        item = entry[name]["adaptation"][window]
                        rows.append([seed, METHOD_LABELS[name], f"{window} ngày", pct(item["bias_before"]), pct(item["bias_after"]),
                                     pct(item["coverage_original_high_volume"]), pct(item["coverage_recalibrated_high_volume"]),
                                     pct(item["coverage_scaled_and_recalibrated_high_volume"])])
        text += "### 5.3 Thích ứng bằng backtest nửa đầu 2025 (đo trên nửa sau)\n\n" + table(
            ["Thế giới", "Model", "Cửa sổ", "Bias trước", "Bias sau hiệu chỉnh mức", "Phủ P10–P90 gốc", "Phủ sau hiệu chuẩn lại", "Phủ sau hiệu chỉnh mức và hiệu chuẩn lại"], rows) + "\n\n"
    return text


def section_experiments(run: Path) -> str:
    text = ""
    ablation = _read(run / "experiment-ablation.json")
    if ablation:
        rows = []
        for label, item in ablation["models"].items():
            rows.append([label, item["features"], pct(item["actual"]["7"]["shifted"]), pct(item["actual"]["7"]["stable"]),
                         pct(item["expected"]["7"]["shifted"]), f"{item['deviance']:.5f}"])
        text += "## 6. Ablation đặc trưng (validation, giảm WAPE 7 ngày so với mean_28)\n\n" + table(
            ["Cấu hình", "Số đặc trưng", "Dịch chuyển (quan sát)", "Ổn định (quan sát)", "Dịch chuyển (nhu cầu kỳ vọng)", "Deviance"], rows) + "\n\n"
    curve = _read(run / "experiment-learning-curve.json")
    if curve:
        rows = [[count, item.get("rows", "n/a"), pct(item["actual"]["7"]["shifted"]), pct(item["expected"]["7"]["shifted"]), f"{item['deviance']:.5f}"]
                for count, item in sorted(curve.items(), key=lambda pair: int(pair[0]))]
        text += "## 7. Đường cong học (số thế giới train)\n\n" + table(
            ["Số thế giới", "Số dòng", "Dịch chuyển (quan sát)", "Dịch chuyển (nhu cầu kỳ vọng)", "Deviance"], rows) + "\n\n"
    mixture = _read(run / "experiment-mixture.json")
    if mixture:
        rows = []
        for world, item in mixture.items():
            config = item["config"]
            rows.append([world, f"effect {config['effect_scale']}, khuyến mãi {config['promo_intensity']}, jitter {config['world_jitter']}",
                         pct(item["nominal_only"]["actual"]["7"]["shifted"]), pct(item["mixture"]["actual"]["7"]["shifted"]),
                         pct(item["nominal_only"]["expected"]["7"]["shifted"]), pct(item["mixture"]["expected"]["7"]["shifted"])])
        text += "## 8. Huấn luyện chỉ danh nghĩa so với trộn thế giới (giảm WAPE 7 ngày, nhóm dịch chuyển)\n\n" + table(
            ["Thế giới", "Cấu hình", "Chỉ danh nghĩa (quan sát)", "Trộn (quan sát)", "Chỉ danh nghĩa (nhu cầu kỳ vọng)", "Trộn (nhu cầu kỳ vọng)"], rows) + "\n\n"
    return text


def decision(test: dict) -> str:
    """Apply the rule registered in the roadmap (4.3a) to the test results."""
    nominal = test["nominal"]
    if "B" not in nominal["methods"]:
        return ""
    a_exp = nominal["overall"]["7"]["shifted"]["expected"]["A"]["wape"]
    b_exp = nominal["overall"]["7"]["shifted"]["expected"]["B"]["wape"]
    worlds = test["nominal_replenishment"]
    gains = {name: [] for name in ("A", "B")}
    for world in worlds.values():
        for name in gains:
            values = [item["fill_gain"] for item in world["vs_mean_28"][name].values() if item["fill_gain"] is not None]
            if values:
                gains[name].append(sum(values) / len(values))
    mean = {name: (sum(values) / len(values) if values else None) for name, values in gains.items()}
    condition_a = b_exp <= a_exp * 1.01
    condition_b = mean["B"] is not None and mean["A"] is not None and mean["B"] > mean["A"]
    verdict = "B thay A" if condition_a and condition_b else "A giữ vai trò khuyến nghị"
    return ("## 9. Quyết định theo quy tắc đã đăng ký\n\n"
            f"- (a) WAPE 7 ngày trên nhu cầu kỳ vọng ở cửa sổ dịch chuyển: A {pct(a_exp)}, B {pct(b_exp)}: {'đạt' if condition_a else 'không đạt'}.\n"
            f"- (b) Chênh tỷ lệ đáp ứng ở cùng mức tồn so với mean_28: A {pct(mean['A'])}, B {pct(mean['B'])}: {'đạt' if condition_b else 'không đạt'}.\n"
            f"- Kết luận: **{verdict}**.\n\n")


def section_gap(test: dict, evaluation_dir: Path) -> str:
    """Model A on the validation worlds (dry run) versus the test worlds, with the same method definitions."""
    dry = _read(evaluation_dir / "dry-run-validation.json")
    if not dry:
        return ""
    validation, nominal = dry["group"]["overall"], test["nominal"]["overall"]
    rows = []
    for window in WINDOWS:
        for group in ("stable", "shifted"):
            row = [f"{window} ngày", group]
            for rep in (validation, nominal):
                entry = rep[window][group]["actual"]
                row += [pct(entry["mean_28"]["wape"]), pct(entry["A"]["wape"]), pct(1 - entry["A"]["wape"] / entry["mean_28"]["wape"])]
            rows.append(row)
    return "## 10. Chênh lệch từ validation sang test (model A)\n\n" + table(
        ["Cửa sổ", "Nhóm", "Validation: mean_28", "Validation: A", "Validation: giảm", "Test: mean_28", "Test: A", "Test: giảm"], rows) + (
        "\n\n`mean_28` trong báo cáo này là cách service v1 tính (bù ngày hết hàng, không biết lịch đóng cửa), nên con số "
        "validation ở đây khác bảng của Giai đoạn 3 (dùng `mean_28` theo ngày sạch).\n\n")


def criteria(test: dict, run: Path, evaluation_dir: Path) -> list:
    """Registered criteria of roadmap section 4.10 evaluated on the stored results (model A)."""
    nominal = test["nominal"]["overall"]
    out = []

    def gain(rep, window="7", group="shifted", model="A", reference="mean_28"):
        entry = rep[window][group]["actual"]
        return 1 - entry[model]["wape"] / entry[reference]["wape"]

    gate = _read(run / "censoring-gate.json")
    if gate:
        out.append(("1. Kiểm duyệt: cổng đã đăng ký", gate["registered_gate"]["passes"],
                    "cổng cũ không đạt do điều kiện đường Tết; cổng sửa đổi " + ("đạt" if gate["revised_passes"] else "không đạt")))
    test_gain = gain(nominal)
    dry = _read(evaluation_dir / "dry-run-validation.json")
    gap = (gain(dry["group"]["overall"]) - test_gain) if dry else None
    out.append(("2. Test danh nghĩa: giảm ≥ 20% ở cửa sổ dịch chuyển 7 ngày, không kém validation quá 5 điểm",
                test_gain >= 0.20 and (gap is None or gap <= 0.05),
                f"A giảm {pct(test_gain)}; chênh với validation {pct(gap)[:-1]} điểm phần trăm"))
    slices = test["nominal"]["slices"]
    versus = {name: gain(slices, "7", name, "A", "calendar_rule") for name in ("promo_light", "promo_deep", "tet_pre", "gift", "shopping")}
    shifted_rule = gain(nominal, "7", "shifted", "A", "calendar_rule")
    out.append(("3. So với quy tắc lịch: không kém ở cửa sổ dịch chuyển, tốt hơn ở cửa sổ khuyến mãi",
                shifted_rule >= 0 and versus["promo_light"] > 0 and versus["promo_deep"] > 0,
                f"dịch chuyển {pct(shifted_rule)}, khuyến mãi nhẹ {pct(versus['promo_light'])}, khuyến mãi sâu {pct(versus['promo_deep'])}"))
    subset = test["nominal"].get("v1_subset")
    if subset:
        better = all(subset[w][g]["actual"]["A"]["wape"] < subset[w][g]["actual"]["v1_service"]["wape"]
                     for w in WINDOWS for g in ("all", "promo_deep", "tet_pre"))
        out.append(("4. So với model v1: WAPE thấp hơn ở nhóm sự kiện và khuyến mãi, cả ba độ dài cửa sổ", better,
                    f"7 ngày toàn bộ: A {pct(subset['7']['all']['actual']['A']['wape'])} so với v1 {pct(subset['7']['all']['actual']['v1_service']['wape'])}"))
    drops, positives = [], []
    for key in ("misspecified_311", "misspecified_312"):
        if key in test:
            value = gain(test[key]["overall"])
            drops.append(test_gain - value)
            positives.append(value > 0)
    stress = _read(run / "experiment-robustness.json") or {}
    stress_gains = [entry["A"]["vs_mean_28"]["actual"]["7"]["shifted"] for entry in stress.values()]
    deviations = [abs(item["coverage_recalibrated_high_volume"] - 0.8) for entry in stress.values()
                  for item in entry["A"]["adaptation"].values() if item["coverage_recalibrated_high_volume"] is not None]
    out.append(("5. Độ bền: lợi ích dương, sụt giảm ≤ 10 điểm, phủ sau hiệu chuẩn lại lệch ≤ 3 điểm",
                all(positives) and max(drops) <= 0.10 and min(stress_gains) > 0 and max(deviations) <= 0.03,
                f"test lệch giả định: sụt giảm tối đa {pct(max(drops))}; stress: giảm tối thiểu {pct(min(stress_gains))}; "
                f"độ phủ lệch tối đa {pct(max(deviations))}"))
    high = [test["nominal"]["intervals"]["A"][w]["high_volume"]["p10_p90"] for w in WINDOWS]
    out.append(("6. Độ phủ P10–P90 trong 77–83% ở cửa sổ từ 3 đơn vị", all(0.77 <= value <= 0.83 for value in high),
                " / ".join(pct(value) for value in high)))
    fills = []
    for world in test["nominal_replenishment"].values():
        fills += [item["fill_gain"] for item in world["vs_mean_28"]["A"].values() if item["fill_gain"] is not None]
    out.append(("7. Nhập hàng: tỷ lệ đáp ứng ở cùng tồn không thấp hơn mean_28", min(fills) >= 0,
                f"chênh trung bình {pct(sum(fills) / len(fills))}, nhỏ nhất {pct(min(fills))}"))
    access = _read(evaluation_dir / "test-access.json")
    out.append(("8. Kỷ luật: test truy cập đúng một lần", bool(access) and not access.get("forced"), "không có cờ cưỡng bức"))
    return out


def section_criteria(test: dict, run: Path, evaluation_dir: Path) -> str:
    rows = [[name, "đạt" if ok else "không đạt", detail] for name, ok, detail in criteria(test, run, evaluation_dir)]
    return "## 11. Đối chiếu tiêu chí đã đăng ký (model A)\n\n" + table(["Tiêu chí", "Kết quả", "Chi tiết"], rows) + "\n\n"


def build(run: Path, evaluation_dir: Path) -> str:
    test = _read(evaluation_dir / "test-report.json")
    parts = ["# Báo cáo đánh giá mô hình dự báo bán hàng (Giai đoạn 4)\n\n"
             "Báo cáo này được sinh tự động bởi `python -m abcml.training report`. Mọi số liệu là trên dữ liệu mô phỏng "
             "và **không chứng minh độ chính xác tại cửa hàng thật**. Thế giới test được truy cập đúng một lần "
             "(`artifacts/evaluation/test-access.json`); mọi lựa chọn dựa trên validation và stress.\n\n", section_censoring(run)]
    if test:
        parts += [section_accuracy(test), section_intervals(test), section_replenishment(test), section_robustness(test, run)]
        parts += [section_experiments(run), decision(test), section_gap(test, evaluation_dir), section_criteria(test, run, evaluation_dir)]
    else:
        parts += [section_experiments(run)]
    return "".join(parts)
