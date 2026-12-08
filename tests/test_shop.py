"""The store's tools, run on the real data files."""

from shop.tools import get_order_status, run_tool, search_products


def names(result: dict) -> list[str]:
    return [p["name"] for p in result["results"]]


def test_search_matches_words_and_respects_price_and_category():
    assert "Boltz Wireless Earbuds" in names(search_products("wireless earbuds", max_price=3000))
    assert all(p["price_inr"] <= 3000 for p in search_products("wireless", max_price=3000)["results"])
    assert all(p["category"] == "footwear" for p in search_products("shoes", category="footwear")["results"])
    assert len(search_products("boltz echora voltix keyra flexcore")["results"]) <= 5
    assert search_products("submarine")["results"] == []


def test_order_status():
    assert get_order_status("ord-1001")["carrier"] == "BlueDart"      # case and spaces do not matter
    assert "error" in get_order_status("ORD-9999")


def test_run_tool_takes_the_models_json_and_survives_bad_input():
    assert run_tool("get_order_status", '{"order_id": "ORD-1002"}')["status"] == "delivered"
    assert "error" in run_tool("get_order_status", "not json")
    assert "error" in run_tool("get_order_status", '{"wrong_argument": 1}')
    assert "error" in run_tool("delete_everything", "{}")
