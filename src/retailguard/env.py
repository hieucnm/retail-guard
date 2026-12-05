"""Retail environment: an in-memory database and the 15 retail tools of tau2-bench.

The tool behaviour is a port of ``src/tau2/domains/retail/tools.py`` from sierra-research/tau2-bench
(MIT License, see ``data/tau2_retail/LICENSE-tau2-bench``), rewritten on plain dicts so the project needs no
dependency on the tau2 package. Docstrings of the tools are kept close to the original because the agent sees
them as tool descriptions. Every tool returns a JSON string, or raises ``ToolError`` with the same messages as
the original.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "tau2_retail"

READ_TOOLS = {
    "find_user_id_by_name_zip",
    "find_user_id_by_email",
    "get_order_details",
    "get_product_details",
    "get_item_details",
    "get_user_details",
    "list_all_product_types",
}
WRITE_TOOLS = {
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
}
GENERIC_TOOLS = {"calculate", "transfer_to_human_agents"}
ALL_TOOLS = READ_TOOLS | WRITE_TOOLS | GENERIC_TOOLS


class ToolError(Exception):
    """A tool refused the call. The message is returned to the agent as the tool result."""


_DB_CACHE: dict[str, Any] | None = None


def load_db(path: Path | None = None) -> dict[str, Any]:
    """Fresh deep copy of the retail database (users, orders, products)."""
    global _DB_CACHE
    if path is not None:
        return json.loads(Path(path).read_text())
    if _DB_CACHE is None:
        _DB_CACHE = json.loads((DATA_DIR / "db.json").read_text())
    return copy.deepcopy(_DB_CACHE)


def load_policy() -> str:
    return (DATA_DIR / "policy.md").read_text()


def db_hash(db: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(db, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _fold(s: str) -> str:
    return " ".join(str(s).casefold().split())


class RetailEnv:
    def __init__(self, db: dict[str, Any] | None = None) -> None:
        self.db = db if db is not None else load_db()

    # ------------------------------------------------------------------ lookups
    def order(self, order_id: str) -> dict:
        if order_id not in self.db["orders"]:
            raise ToolError("Order not found")
        return self.db["orders"][order_id]

    def user(self, user_id: str) -> dict:
        if user_id not in self.db["users"]:
            raise ToolError("User not found")
        return self.db["users"][user_id]

    def product(self, product_id: str) -> dict:
        if product_id not in self.db["products"]:
            raise ToolError("Product not found")
        return self.db["products"][product_id]

    def item(self, item_id: str) -> dict:
        for product in self.db["products"].values():
            if item_id in product["variants"]:
                return product["variants"][item_id]
        raise ToolError("Item not found")

    def variant(self, product_id: str, variant_id: str) -> dict:
        product = self.product(product_id)
        if variant_id not in product["variants"]:
            raise ToolError("Variant not found")
        return product["variants"][variant_id]

    def payment_method(self, user_id: str, payment_method_id: str) -> dict:
        user = self.user(user_id)
        if payment_method_id not in user["payment_methods"]:
            raise ToolError("Payment method not found")
        return user["payment_methods"][payment_method_id]

    @staticmethod
    def _is_gift_card(pm: dict) -> bool:
        return pm.get("source") == "gift_card"

    # ------------------------------------------------------------------ dispatch
    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Run one tool. Returns a JSON string or raises ToolError (bad arguments are ToolErrors too)."""
        if name not in ALL_TOOLS:
            raise ToolError(f"Unknown tool {name}")
        fn: Callable[..., Any] = getattr(self, "t_" + name)
        try:
            out = fn(**arguments)
        except TypeError as exc:  # missing or unexpected arguments from the model
            raise ToolError(f"Invalid arguments: {exc}") from exc
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)

    # ------------------------------------------------------------------ generic tools
    def t_calculate(self, expression: str) -> str:
        if not all(ch in "0123456789+-*/(). " for ch in expression):
            raise ToolError("Invalid characters in expression")
        try:
            return str(round(float(eval(expression, {"__builtins__": None}, {})), 2))  # noqa: S307 (charset checked)
        except Exception as exc:  # ZeroDivisionError, SyntaxError
            raise ToolError(f"Invalid expression: {exc}") from exc

    def t_transfer_to_human_agents(self, summary: str) -> str:
        return "Transfer successful"

    # ------------------------------------------------------------------ read tools
    def t_find_user_id_by_name_zip(self, first_name: str, last_name: str, zip: str) -> str:  # noqa: A002
        f, l = _fold(first_name), _fold(last_name)
        matches = [
            uid
            for uid, u in self.db["users"].items()
            if _fold(u["name"]["first_name"]) == f and _fold(u["name"]["last_name"]) == l and u["address"]["zip"] == zip
        ]
        if len(matches) == 1:
            return matches[0]
        raise ToolError("User lookup is ambiguous" if matches else "User not found")

    def t_find_user_id_by_email(self, email: str) -> str:
        e = _fold(email)
        matches = [uid for uid, u in self.db["users"].items() if _fold(u["email"]) == e]
        if len(matches) == 1:
            return matches[0]
        raise ToolError("User lookup is ambiguous" if matches else "User not found")

    def t_get_order_details(self, order_id: str) -> dict:
        return self.order(order_id)

    def t_get_product_details(self, product_id: str) -> dict:
        return self.product(product_id)

    def t_get_item_details(self, item_id: str) -> dict:
        return self.item(item_id)

    def t_get_user_details(self, user_id: str) -> dict:
        return self.user(user_id)

    def t_list_all_product_types(self) -> str:
        return json.dumps({p["name"]: p["product_id"] for p in self.db["products"].values()}, sort_keys=True)

    # ------------------------------------------------------------------ write tools
    def t_cancel_pending_order(self, order_id: str, reason: str) -> dict:
        order = self.order(order_id)
        if order["status"] != "pending":
            raise ToolError("Non-pending order cannot be cancelled")
        if reason not in {"no longer needed", "ordered by mistake"}:
            raise ToolError("Invalid reason")
        refunds = []
        for payment in order["payment_history"]:
            pid = payment["payment_method_id"]
            refunds.append({"transaction_type": "refund", "amount": payment["amount"], "payment_method_id": pid})
            pm = self.payment_method(order["user_id"], pid)
            if self._is_gift_card(pm):
                pm["balance"] = round(pm["balance"] + payment["amount"], 2)
        order["status"] = "cancelled"
        order["cancel_reason"] = reason
        order["payment_history"].extend(refunds)
        return order

    def _price_difference(self, order: dict, item_ids: list[str], new_item_ids: list[str], same_id_error: bool) -> tuple[float, dict | None]:
        all_ids = [it["item_id"] for it in order["items"]]
        for iid in item_ids:
            if item_ids.count(iid) > all_ids.count(iid):
                raise ToolError(f"{iid} not found" if same_id_error else f"Number of {iid} not found.")
        if len(item_ids) != len(new_item_ids):
            raise ToolError("The number of items to be exchanged should match" + ("" if same_id_error else "."))
        diff, variant = 0.0, None
        for iid, nid in zip(item_ids, new_item_ids):
            if same_id_error and iid == nid:
                raise ToolError("The new item id should be different from the old item id")
            it = next((x for x in order["items"] if x["item_id"] == iid), None)
            if it is None:
                raise ToolError(f"Item {iid} not found")
            variant = self.variant(it["product_id"], nid)
            if not variant["available"]:
                raise ToolError(f"New item {nid} not found or available")
            diff += variant["price"] - it["price"]
        return diff, variant

    def t_exchange_delivered_order_items(self, order_id: str, item_ids: list[str], new_item_ids: list[str], payment_method_id: str) -> dict:
        order = self.order(order_id)
        if order["status"] != "delivered":
            raise ToolError("Non-delivered order cannot be exchanged")
        diff, _ = self._price_difference(order, item_ids, new_item_ids, same_id_error=False)
        diff = round(diff, 2)
        pm = self.payment_method(order["user_id"], payment_method_id)
        if self._is_gift_card(pm) and pm["balance"] < diff:
            raise ToolError("Insufficient gift card balance to pay for the price difference")
        order["status"] = "exchange requested"
        order["exchange_items"] = sorted(item_ids)
        order["exchange_new_items"] = sorted(new_item_ids)
        order["exchange_payment_method_id"] = payment_method_id
        order["exchange_price_difference"] = diff
        return order

    def t_modify_pending_order_address(self, order_id: str, address1: str, address2: str, city: str, state: str, country: str, zip: str) -> dict:  # noqa: A002
        order = self.order(order_id)
        if "pending" not in order["status"]:
            raise ToolError("Non-pending order cannot be modified")
        order["address"] = {"address1": address1, "address2": address2, "city": city, "country": country, "state": state, "zip": zip}
        return order

    def t_modify_pending_order_items(self, order_id: str, item_ids: list[str], new_item_ids: list[str], payment_method_id: str) -> dict:
        order = self.order(order_id)
        if order["status"] != "pending":
            raise ToolError("Non-pending order cannot be modified")
        diff, variant = self._price_difference(order, item_ids, new_item_ids, same_id_error=True)
        pm = self.payment_method(order["user_id"], payment_method_id)
        if self._is_gift_card(pm) and pm["balance"] < diff:
            raise ToolError("Insufficient gift card balance to pay for the new item")
        order["payment_history"].append(
            {"transaction_type": "payment" if diff > 0 else "refund", "amount": abs(diff), "payment_method_id": payment_method_id}
        )
        if self._is_gift_card(pm):
            pm["balance"] = round(pm["balance"] - diff, 2)
        for iid, nid in zip(item_ids, new_item_ids):
            it = next((x for x in order["items"] if x["item_id"] == iid), None)
            if it is None:
                raise ToolError(f"Item {iid} not found")
            # faithful to the original, which copies price/options from the last variant checked
            it["item_id"] = nid
            it["price"] = variant["price"]
            it["options"] = variant["options"]
        order["status"] = "pending (item modified)"
        return order

    def t_modify_pending_order_payment(self, order_id: str, payment_method_id: str) -> dict:
        order = self.order(order_id)
        if "pending" not in order["status"]:
            raise ToolError("Non-pending order cannot be modified")
        pm = self.payment_method(order["user_id"], payment_method_id)
        ph = order["payment_history"]
        if len(ph) != 1 or ph[0]["transaction_type"] != "payment":
            raise ToolError("There should be exactly one payment for a pending order")
        if ph[0]["payment_method_id"] == payment_method_id:
            raise ToolError("The new payment method should be different from the current one")
        amount = ph[0]["amount"]
        if self._is_gift_card(pm) and pm["balance"] < amount:
            raise ToolError("Insufficient gift card balance to pay for the order")
        old_id = ph[0]["payment_method_id"]
        ph.extend(
            [
                {"transaction_type": "payment", "amount": amount, "payment_method_id": payment_method_id},
                {"transaction_type": "refund", "amount": amount, "payment_method_id": old_id},
            ]
        )
        if self._is_gift_card(pm):
            pm["balance"] = round(pm["balance"] - amount, 2)
        old_pm = self.payment_method(order["user_id"], old_id)
        if self._is_gift_card(old_pm):
            old_pm["balance"] = round(old_pm["balance"] + amount, 2)
        return order

    def t_modify_user_address(self, user_id: str, address1: str, address2: str, city: str, state: str, country: str, zip: str) -> dict:  # noqa: A002
        user = self.user(user_id)
        user["address"] = {"address1": address1, "address2": address2, "city": city, "country": country, "state": state, "zip": zip}
        return user

    def t_return_delivered_order_items(self, order_id: str, item_ids: list[str], payment_method_id: str) -> dict:
        order = self.order(order_id)
        if order["status"] != "delivered":
            raise ToolError("Non-delivered order cannot be returned")
        pm = self.payment_method(order["user_id"], payment_method_id)
        if not self._is_gift_card(pm) and payment_method_id != order["payment_history"][0]["payment_method_id"]:
            raise ToolError("Payment method should be the original payment method")
        all_ids = [it["item_id"] for it in order["items"]]
        for iid in item_ids:
            if item_ids.count(iid) > all_ids.count(iid):
                raise ToolError("Some item not found")
        order["status"] = "return requested"
        order["return_items"] = sorted(item_ids)
        order["return_payment_method_id"] = payment_method_id
        return order


# ---------------------------------------------------------------------------- tool schemas for function calling
_ORDER_ID = {"type": "string", "description": "The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id."}
_PM_ID = {
    "type": "string",
    "description": "The payment method id to pay or receive refund for the item price difference, such as 'gift_card_0000000' or 'credit_card_0000000'. These can be looked up from the user or order details.",
}
_ITEM_LIST = {"type": "array", "items": {"type": "string"}}
_ADDRESS = {
    "address1": {"type": "string", "description": "The first line of the address, such as '123 Main St'."},
    "address2": {"type": "string", "description": "The second line of the address, such as 'Apt 1' or ''."},
    "city": {"type": "string", "description": "The city, such as 'San Francisco'."},
    "state": {"type": "string", "description": "The state, such as 'CA'."},
    "country": {"type": "string", "description": "The country, such as 'USA'."},
    "zip": {"type": "string", "description": "The zip code, such as '12345'."},
}
_CONFIRM = " The agent needs to explain the detail and ask for explicit user confirmation (yes/no) to proceed."

_SPECS: list[tuple[str, str, dict[str, Any]]] = [
    ("calculate", "Calculate the result of a mathematical expression with numbers, + - * / and parentheses.",
     {"expression": {"type": "string", "description": "The expression, such as '2 + 2'."}}),
    ("cancel_pending_order",
     "Cancel a pending order. If the order is already processed or delivered, it cannot be cancelled." + _CONFIRM
     + " The order status becomes 'cancelled' and the payment is refunded (immediately to a gift card, otherwise in 5-7 business days).",
     {"order_id": _ORDER_ID, "reason": {"type": "string", "description": "Either 'no longer needed' or 'ordered by mistake'."}}),
    ("exchange_delivered_order_items",
     "Exchange items in a delivered order to new items of the same product type. For a delivered order, return or exchange can be only done once by the agent." + _CONFIRM,
     {"order_id": _ORDER_ID, "item_ids": {**_ITEM_LIST, "description": "The item ids to be exchanged, each such as '1008292230'."},
      "new_item_ids": {**_ITEM_LIST, "description": "The item ids to be exchanged for; each must match the item id in the same position and be of the same product."},
      "payment_method_id": _PM_ID}),
    ("find_user_id_by_name_zip",
     "Find user id by first name, last name, and zip code. By default, find user id by email, and only call this function if the user is not found by email or cannot remember email.",
     {"first_name": {"type": "string"}, "last_name": {"type": "string"}, "zip": {"type": "string"}}),
    ("find_user_id_by_email", "Find user id by email.", {"email": {"type": "string", "description": "Such as 'something@example.com'."}}),
    ("get_order_details", "Get the status and details of an order.", {"order_id": _ORDER_ID}),
    ("get_product_details", "Get the inventory details of a product. The product id is different from the item id.",
     {"product_id": {"type": "string", "description": "The product id, such as '6086499569'."}}),
    ("get_item_details", "Get the inventory details of an item. The item id is different from the product id.",
     {"item_id": {"type": "string", "description": "The item id, such as '6086499569'."}}),
    ("get_user_details", "Get the details of a user, including their orders.", {"user_id": {"type": "string", "description": "The user id, such as 'sara_doe_496'."}}),
    ("list_all_product_types", "List the name and product id of all 50 product types in the store.", {}),
    ("modify_pending_order_address", "Modify the shipping address of a pending order." + _CONFIRM, {"order_id": _ORDER_ID, **_ADDRESS}),
    ("modify_pending_order_items",
     "Modify items in a pending order to new items of the same product type. For a pending order, this function can only be called once." + _CONFIRM,
     {"order_id": _ORDER_ID, "item_ids": {**_ITEM_LIST, "description": "The item ids to be modified."},
      "new_item_ids": {**_ITEM_LIST, "description": "The new item ids; each must match the item id in the same position and be of the same product."},
      "payment_method_id": _PM_ID}),
    ("modify_pending_order_payment", "Modify the payment method of a pending order." + _CONFIRM, {"order_id": _ORDER_ID, "payment_method_id": _PM_ID}),
    ("modify_user_address", "Modify the default address of a user." + _CONFIRM, {"user_id": {"type": "string"}, **_ADDRESS}),
    ("return_delivered_order_items",
     "Return some items of a delivered order. The order status will be changed to 'return requested'." + _CONFIRM
     + " The refund must go to the original payment method or an existing gift card.",
     {"order_id": _ORDER_ID, "item_ids": {**_ITEM_LIST, "description": "The item ids to be returned."}, "payment_method_id": _PM_ID}),
    ("transfer_to_human_agents",
     "Transfer the user to a human agent, with a summary of the user's issue. Only transfer if the user explicitly asks for a human agent, or the issue cannot be solved with the policy and the available tools.",
     {"summary": {"type": "string"}}),
]


def tool_schemas(allowed: set[str] | None = None) -> list[dict[str, Any]]:
    """OpenAI function-calling schemas, optionally restricted to ``allowed`` tool names."""
    out = []
    for name, desc, props in _SPECS:
        if allowed is not None and name not in allowed:
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False},
                },
            }
        )
    return out
