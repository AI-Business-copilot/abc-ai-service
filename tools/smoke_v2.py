"""Smoke and latency check of the v2 API on a validation world (never the locked worlds).

Builds backend-style requests (60 days of history, true age, 28-day plan) for up to 200 SKUs and calls the endpoint
in-process, or over HTTP with --url.
"""

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import numpy as np

from abcml.training import worlds

ROOT = Path(__file__).resolve().parents[1]


def build_request(ds, origin: int, count: int, history: int = 60) -> dict:
    dates = [date.fromisoformat(str(value)) for value in ds["dates"]]
    listed = ds["listed"][:, origin - 1]
    skus = [int(s) for s in np.flatnonzero(listed)][:count]
    variants = []
    for sku in skus:
        first = int(np.argmax(ds["listed"][sku]))
        start = max(first, origin - history)
        variants.append({
            "variant_id": f"v{sku}", "age_days": origin - first,
            "history": [{"date": dates[t].isoformat(), "units_sold": int(ds["units_sold"][sku, t]),
                         "stockout": bool(ds["stockout"][sku, t]), "discount": float(ds["discount"][sku, t]),
                         "store_open": bool(ds["store_open"][t])} for t in range(start, origin)],
            "plan": [{"date": dates[t].isoformat(), "discount": float(ds["discount"][sku, t]),
                      "store_open": bool(ds["store_open"][t])} for t in range(origin, origin + 28)]})
    return {"request_id": "smoke", "as_of": dates[origin - 1].isoformat(), "variants": variants}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url")
    parser.add_argument("--model", default=str(ROOT / "artifacts" / "models" / "v2-deploy-synthetic-v3-yearly"))
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    ds = worlds.load_world(ROOT / "data" / "worlds", 201, worlds.VALIDATION)
    body = build_request(ds, origin=len(ds["dates"]) - 60, count=args.count)
    token = "smoke-token"
    timings = []
    if args.url:
        import urllib.request
        token = os.environ["FORECAST_API_TOKEN"]
        for _ in range(args.runs):
            request = urllib.request.Request(args.url, json.dumps(body).encode(), {"Content-Type": "application/json", "X-Forecast-Token": token})
            started = time.perf_counter()
            output = json.loads(urllib.request.urlopen(request).read())
            timings.append(time.perf_counter() - started)
    else:
        os.environ["FORECAST_API_TOKEN"] = token
        from abcml.serving import app as v2_api
        from abcml.serving.schemas import RequestV2
        engine = v2_api.load_engine(Path(args.model))
        for _ in range(args.runs):
            started = time.perf_counter()
            output = engine.run(RequestV2.model_validate(body))
            timings.append(time.perf_counter() - started)
    results = output["results"]
    models = {}
    for result in results:
        key = (result["status"], result.get("model"), result.get("selection_reason"))
        models[key] = models.get(key, 0) + 1
    print(json.dumps({"variants": len(results), "seconds": [round(t, 2) for t in timings], "outcomes": {"/".join(map(str, k)): v for k, v in models.items()},
                      "sample": {k: results[0].get(k) for k in ("variant_id", "model", "totals", "confidence", "drivers", "events")}}, indent=2))


if __name__ == "__main__":
    main()
