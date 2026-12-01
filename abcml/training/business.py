"""Order-up-to replenishment replay that turns forecasts into fill rate and inventory.

Demand is the simulator's latent demand (known only in simulation). Each series is reviewed every `review` days,
orders arrive after `lead` days, and the order-up-to level comes from the forecast of the next lead + review days.
"""

import numpy as np

LEAD = 7
REVIEW = 7
LEVELS_USED = (0.5, 0.75, 0.9, 0.95)
Z_SCORES = (0.0, 0.67, 1.28, 1.64)


def simulate(demand: np.ndarray, sku: np.ndarray, origin: np.ndarray, targets: dict, *, first_day: int,
             lead: int = LEAD, review: int = REVIEW) -> dict:
    """Replay every policy on the same demand.

    demand [series, day]; windows are (sku, origin) pairs with one target per policy (order-up-to level for the
    lead + review days starting at that origin). Metrics are aggregated over all series and active days.
    """
    names = list(targets)
    series = np.unique(sku)
    position = {int(value): index for index, value in enumerate(series)}
    start = int(origin.min())
    end = int(origin.max()) + review
    days = end - start
    count = len(series)
    reviews = np.zeros((count, days), dtype=bool)
    level = np.zeros((len(names), count, days))
    for window in range(len(sku)):
        row, day = position[int(sku[window])], int(origin[window]) - start
        reviews[row, day] = True
        level[:, row, day] = [targets[name][window] for name in names]
    first = np.where(reviews.any(axis=1), reviews.argmax(axis=1), days)
    last = np.where(reviews.any(axis=1), days - 1 - reviews[:, ::-1].argmax(axis=1), -1)
    time = np.arange(days)[None, :]
    active = (time >= first[:, None]) & (time < last[:, None] + review)
    need = demand[series][:, start - first_day:end - first_day].astype(float)

    stock = np.zeros((len(names), count))
    in_transit = np.zeros_like(stock)
    arrivals = np.zeros((len(names), count, days + lead + 1))
    sold_total = np.zeros(len(names))
    demand_total = np.zeros(len(names))
    inventory_total = np.zeros(len(names))
    empty_days = np.zeros(len(names))
    active_days = 0.0
    for day in range(days):
        arriving = arrivals[:, :, day]
        stock += arriving
        in_transit -= arriving
        review_now = reviews[:, day]
        opening = review_now & (first == day)
        stock[:, opening] = level[:, opening, day]
        order = np.where(review_now & ~opening, np.maximum(level[:, :, day] - (stock + in_transit), 0.0), 0.0)
        arrivals[:, :, day + lead] += order
        in_transit += order
        live = active[:, day]
        sold = np.minimum(stock, need[:, day][None, :]) * live[None, :]
        stock -= sold
        sold_total += sold.sum(axis=1)
        demand_total += (need[:, day] * live).sum()
        inventory_total += (stock * live[None, :]).sum(axis=1)
        empty_days += ((stock <= 1e-9) & live[None, :]).sum(axis=1)
        active_days += live.sum()
    return {
        name: {"fill_rate": float(sold_total[index] / max(demand_total[index], 1e-9)),
               "average_inventory": float(inventory_total[index] / max(active_days, 1)),
               "empty_day_share": float(empty_days[index] / max(active_days, 1))}
        for index, name in enumerate(names)}


def fill_at_inventory(points: list, inventory: float) -> float | None:
    """Fill rate of a policy family at a given average inventory by linear interpolation; None outside the range."""
    ordered = sorted(points, key=lambda point: point[0])
    xs, ys = [point[0] for point in ordered], [point[1] for point in ordered]
    if not xs or inventory < xs[0] or inventory > xs[-1]:
        return None
    return float(np.interp(inventory, xs, ys))


def compare(results: dict, family_of: dict, model_family: str, reference_family: str) -> dict:
    """For every point of the model family, the reference family's fill rate at the same average inventory."""
    reference = [(item["average_inventory"], item["fill_rate"]) for name, item in results.items()
                 if family_of[name] == reference_family]
    rows = {}
    for name, item in results.items():
        if family_of[name] != model_family:
            continue
        matched = fill_at_inventory(reference, item["average_inventory"])
        rows[name] = {**item, "reference_fill_at_same_inventory": matched,
                      "fill_gain": None if matched is None else item["fill_rate"] - matched}
    return rows


def policy_targets(model_totals: dict, quantiles: dict, mean_28: np.ndarray, std_28: np.ndarray, rule_total: np.ndarray | None,
                   horizon: int, levels: dict) -> tuple:
    """Order-up-to levels for the model quantile policies and the mean + z * sigma baselines.

    model_totals/quantiles map a candidate name to its total forecast and quantile matrix over the horizon.
    Returns (targets, family) with one entry per policy.
    """
    targets, family = {}, {}
    sigma = np.nan_to_num(std_28, nan=0.0) * np.sqrt(horizon)
    level_columns = {level: levels[level] for level in LEVELS_USED}
    for name, matrix in quantiles.items():
        for level, column in level_columns.items():
            key = f"{name}@P{int(level * 100)}"
            targets[key], family[key] = matrix[:, column], name
    base = np.nan_to_num(mean_28, nan=0.0) * horizon
    for z in Z_SCORES:
        key = f"mean_28@z{z}"
        targets[key], family[key] = base + z * sigma, "mean_28"
        if rule_total is not None:
            key = f"calendar_rule@z{z}"
            targets[key], family[key] = rule_total + z * sigma, "calendar_rule"
    return targets, family
