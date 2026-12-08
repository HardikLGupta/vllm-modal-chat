"""The ShopNest store: its data, the two tools the model can call, and the system prompt.

The model only asks for a tool (by name, with JSON arguments); `run_tool` runs it here,
in our process, against the data files in shop/data/.
"""

import json
from pathlib import Path

DATA = Path(__file__).parent / "data"
PRODUCTS: list[dict] = json.loads((DATA / "products.json").read_text())
ORDERS: dict[str, dict] = json.loads((DATA / "orders.json").read_text())
CATEGORIES = sorted({p["category"] for p in PRODUCTS})

SYSTEM_PROMPT = (
    "You are ShopNest's shopping assistant. Help customers find products and check their orders. "
    "Use search_products to look up products and get_order_status to look up an order; "
    "never invent products, prices, stock or order details. Prices are in Indian rupees (₹). "
    "Keep answers short and friendly."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "search_products",
        "description": "Search the ShopNest catalogue. Returns up to 5 matching products with price in rupees, "
                       "stock and rating.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What the customer is looking for, e.g. 'wireless earbuds'"},
            "category": {"type": "string", "enum": CATEGORIES, "description": "Only this category, if clear"},
            "max_price": {"type": "integer", "description": "Highest price in rupees, if the customer gave one"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_order_status",
        "description": "Look up a ShopNest order by its ID (like ORD-1001). Returns status, items, carrier and dates.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string", "description": "The order ID, e.g. ORD-1001"}},
            "required": ["order_id"]}}},
]


def search_products(query: str, category: str | None = None, max_price: int | None = None) -> dict:
    """Products that match any word of the query, best matches first."""
    words = [w.lower().rstrip("s") for w in query.split()]       # "earbuds" also matches "earbud"

    def score(p: dict) -> int:
        text = f"{p['name']} {p['category']} {p['description']}".lower()
        return sum(w in text for w in words)

    hits = [p for p in PRODUCTS
            if score(p) and (not category or p["category"] == category)
            and (max_price is None or p["price_inr"] <= max_price)]
    return {"results": sorted(hits, key=score, reverse=True)[:5]}


def get_order_status(order_id: str) -> dict:
    order_id = order_id.strip().upper()
    if order_id not in ORDERS:
        return {"error": f"There is no order with ID {order_id}."}
    return {"order_id": order_id, **ORDERS[order_id]}


def run_tool(name: str, arguments: str) -> dict:
    """Run a tool the model asked for. The arguments are the JSON text the model wrote, so they
    may be malformed; any problem comes back as an error the model can read and explain."""
    tools = {"search_products": search_products, "get_order_status": get_order_status}
    try:
        return tools[name](**json.loads(arguments or "{}"))
    except KeyError:
        return {"error": f"Unknown tool {name}."}
    except (TypeError, ValueError, AttributeError) as exc:
        return {"error": f"Could not run {name}: {exc}"}
