"""Contract between the Node backend and the Python v2 service: each side must accept what the other really produces."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from abcml import features as ft
from abcml.serving.schemas import RequestV2
from abcml.simulator import SimConfig, generate
try:
    from tests.test_serving import build_engine
except ImportError:  # discovery with `-s tests` puts the tests folder itself on the path
    from test_serving import build_engine

BACKEND = Path(__file__).resolve().parents[2] / "abc-backend"
NODE = shutil.which("node")

BUILD_PAYLOAD = r"""
require("ts-node/register/transpile-only");
const { toV2Variant } = require("./src/modules/ai-forecast/forecast-client-v2");
const asOf = "2025-11-20";
const at = (date) => Date.parse(`${date}T00:00:00+07:00`);
const day = (offset) => new Date(Date.parse(`${asOf}T00:00:00Z`) + offset * 86400000).toISOString().slice(0, 10);
const variant = {
  variantId: "contract-1", category: "Đồ uống", ageDays: 240, productTemplateId: "t1", categoryId: "child", basePrice: 50000,
  grossDailySales: Array.from({ length: 60 }, (_, i) => (i * 7) % 5 + 1),
  forecastStockoutDays: Array.from({ length: 60 }, (_, i) => (i % 17 === 0 ? null : false)),
  historyDiscount: Array.from({ length: 60 }, (_, i) => (i > 50 ? 0.15 : 0)),
};
const promotions = {
  categoryAncestors: { child: ["child", "parent"] },
  promotions: [{ id: "p", discountType: "PERCENTAGE", discountValue: 20, scope: "CATEGORY", minOrderAmount: null,
    startsAt: at(day(3)), endsAt: at(day(9)), productTemplateIds: [], categoryIds: ["parent"] }],
};
const settings = { forecast: { closedRanges: [{ from: day(12), to: day(13) }] } };
console.log(JSON.stringify({ as_of: asOf, variant: toV2Variant(variant, asOf, settings, promotions) }));
"""

PARSE_RESPONSE = r"""
require("ts-node/register/transpile-only");
const fs = require("node:fs");
const { parseForecastResponseV2 } = require("./src/modules/ai-forecast/forecast-client-v2");
const { response, historyLength, variantId } = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
const parsed = parseForecastResponseV2(response, response.request_id, response.as_of, new Map([[variantId, historyLength]])).get(variantId);
console.log(JSON.stringify({ status: parsed.status, model: parsed.model, dailyRates: parsed.dailyRates.length, drivers: parsed.details.drivers.map((d) => d.key) }));
"""


def run_node(script: str, *args: str) -> dict:
    result = subprocess.run([NODE, "-e", script, *args], cwd=BACKEND, capture_output=True, text=True, timeout=180, encoding="utf-8")
    if result.returncode:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout.strip().splitlines()[-1])


@unittest.skipUnless(NODE and (BACKEND / "node_modules").exists(), "needs node and the backend dependencies")
class NodeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ds = generate(SimConfig(products=8, variants_per_product=2, days=640, seed=9))
        cls.engine = build_engine(ds, ft.build(ds, 0, stride=14, seed=3))

    def test_payload_built_by_node_is_served_and_the_answer_is_accepted_by_node(self):
        built = run_node(BUILD_PAYLOAD)
        request = RequestV2.model_validate({"request_id": "contract", "as_of": built["as_of"], "variants": [built["variant"]]})
        self.assertEqual(len(request.variants[0].history), 60)
        plan = request.variants[0].plan
        self.assertEqual(plan[0].date.isoformat(), "2025-11-21")
        self.assertEqual([day.date.isoformat() for day in plan if day.discount > 0][:1], ["2025-11-23"])
        self.assertEqual(sum(not day.store_open for day in plan), 2)
        output = self.engine.run(request)
        self.assertEqual(output["results"][0]["status"], "OK")
        self.assertIn("promotion", [driver["key"] for driver in output["results"][0]["drivers"]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "response.json"
            path.write_text(json.dumps({"response": output, "historyLength": 60, "variantId": "contract-1"}), encoding="utf-8")
            parsed = run_node(PARSE_RESPONSE, str(path))
        self.assertEqual((parsed["status"], parsed["model"], parsed["dailyRates"]), ("OK", "LIGHTGBM_V2", 28))
        self.assertIn("promotion", parsed["drivers"])


if __name__ == "__main__":
    unittest.main()
