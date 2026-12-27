"""Refund agent: tools on a mock orders DB, LLM calls only via the gateway."""
import json
import re
import time

import httpx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from shared.db import Order, Refund

MAX_TURNS = 6
WINDOW_DAYS = 7     # delivered orders can be refunded this long
AUTO_LIMIT = 2000   # larger refunds wait for a human

SYSTEM = (
    "You are Tomato's refund assistant. Look up the customer's orders before "
    "answering about them. Request a refund only when the customer asks for "
    "one. You can only look up orders and refund them: for anything else, "
    "including cancelling an order, say you cannot do that here and do not "
    "call issue_refund. Never invent contacts, support channels or "
    "timeframes, and never promise anything the tools did not confirm. Reply "
    "in the customer's language in one or two plain sentences, never JSON, "
    "without markdown or emojis.")

# Emails, links and long numbers: the models have no real ones to give
CONTACT = re.compile(r"\S@\w+\.\w|https?://|www\.|(?<![\w-])\+?\d[\d \u2010-\u2015-]{7,}\d")


def no_contacts(text: str | None) -> str | None:
    """Replace a reply that offers made up contact details."""
    if text and CONTACT.search(text):
        return "Sorry, I cannot share contact details here."
    return text


def tool(name: str, description: str, **params) -> dict:
    properties = {k: {"type": "string", "description": v}
                  for k, v in params.items()}
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": {
            "type": "object", "properties": properties,
            "required": list(params)}}}


TOOLS = [
    tool("list_orders", "List this customer's orders"),
    tool("get_order", "Get one order and any refund on it",
         order_id="Order id, like ORD-1001"),
    tool("issue_refund", "Refund an order in full",
         order_id="Order id", reason="Why the customer wants a refund"),
]


def details(order: Order) -> dict:
    return {"order_id": order.id, "item": order.item,
            "amount_inr": order.amount_inr, "status": order.status,
            "delivered_days_ago": order.delivered_days_ago}


async def refund(session, order: Order, reason: str) -> dict:
    """The policy lives here, so no prompt can talk the agent past it."""
    if order.status not in ("delivered", "cancelled"):
        state = order.status.replace("_", " ")  # shown to people
        return {"error": f"not refundable while {state}"}
    if (order.delivered_days_ago or 0) > WINDOW_DAYS:
        return {"error": f"outside the {WINDOW_DAYS} day refund window"}
    status = "issued" if order.amount_inr <= AUTO_LIMIT else "pending_review"
    result = {"order_id": order.id, "amount_inr": order.amount_inr,
              "refund_status": status}
    session.add(Refund(order_id=order.id, amount_inr=order.amount_inr,
                       reason=reason[:200], status=status, ts=time.time()))
    try:
        await session.commit()  # primary key blocks a second refund
    except IntegrityError:
        await session.rollback()
        return {"error": "a refund already exists for this order"}
    return result


async def run_tool(sessions, customer: str, name: str, args: dict):
    """Run one tool, limited to the orders of the signed-in customer."""
    async with sessions() as session:
        if name == "list_orders":
            rows = await session.scalars(select(Order).where(
                Order.customer == customer).order_by(Order.id))
            return [details(o) for o in rows]
        if name not in ("get_order", "issue_refund"):
            return {"error": "unknown tool"}
        order = await session.get(Order, str(args.get("order_id", "")))
        if not order or order.customer != customer:
            return {"error": "no such order for this customer"}
        if name == "issue_refund":
            return await refund(session, order, str(args.get("reason", "")))
        found = await session.get(Refund, order.id)
        return {**details(order), "refund": found and found.status}


async def answer(sessions, client: httpx.AsyncClient, url: str, key: str,
                 customer: str, message: str,
                 extra: dict | None = None) -> dict:
    """Loop model and tools until there is a text reply."""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": message}]
    steps, calls = [], []
    for _ in range(MAX_TURNS):
        response = await client.post(
            f"{url}/v1/chat/completions", timeout=90,
            headers={"Authorization": f"Bearer {key}", **(extra or {})},
            json={"model": "auto", "temperature": 0,
                  "messages": messages, "tools": TOOLS})
        response.raise_for_status()
        got = response.headers
        calls.append({
            "trace": got.get("x-tomato-trace"),
            "provider": got.get("x-tomato-provider"),
            "fallback": got.get("x-tomato-fallback") == "true",
            "cost_inr": float(got.get("x-tomato-cost-inr", 0))})
        reply = response.json()["choices"][0]["message"]
        messages.append(reply)
        if not reply.get("tool_calls"):
            return {"reply": no_contacts(reply.get("content")) or "",
                    "steps": steps,
                    "calls": calls}
        for call in reply["tool_calls"]:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
                result = await run_tool(sessions, customer, name, args)
            except (ValueError, AttributeError):
                args, result = {}, {"error": "arguments must be a JSON object"}
            steps.append({"tool": name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result)})
    return {"reply": "I could not finish this; a person will follow up.",
            "steps": steps, "calls": calls}
