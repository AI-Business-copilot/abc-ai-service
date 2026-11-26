"""Choose bounded train-only samples across three transaction-rate strata."""

from collections import Counter


STRATA = ("low", "medium", "high")


def stratified_sample(counts: dict, first: dict, train_end, limit: int):
    if limit < 3:
        raise ValueError("stratified selection requires a limit of at least 3 per channel")
    channels = sorted({key[0] for key in counts})
    chosen = {}
    summary = {}
    for channel in channels:
        keys = [key for key in counts if key[0] == channel]
        if len(keys) < 3:
            raise ValueError(f"not enough eligible series for three strata in channel {channel}")
        rate = lambda key: counts[key] / ((train_end - first[key]).days + 1)
        keys.sort(key=lambda key: (rate(key), key[1]))
        buckets = {group: [] for group in STRATA}
        for index, key in enumerate(keys):
            buckets[STRATA[index * 3 // len(keys)]].append(key)
        selected_counts = Counter()
        for i, group in enumerate(STRATA):
            bucket = buckets[group]
            take = min(len(bucket), limit // 3 + (i < limit % 3))
            for index in range(take):
                key = bucket[(2 * index + 1) * len(bucket) // (2 * take)]
                chosen[key] = group
                selected_counts[group] += 1
        volume = sum(counts[key] for key in keys)
        top_n = max(1, (len(keys) + 9) // 10)
        top_volume = sum(sorted((counts[key] for key in keys), reverse=True)[:top_n])
        summary[channel] = {
            "eligible_series": len(keys),
            "eligible_by_stratum": {group: len(buckets[group]) for group in STRATA},
            "selected_by_stratum": {group: selected_counts[group] for group in STRATA},
            "rate_ranges": {
                group: [rate(buckets[group][0]), rate(buckets[group][-1])] for group in STRATA
            },
            "top_10_percent_share_of_training_events": top_volume / volume,
        }
    return chosen, summary
