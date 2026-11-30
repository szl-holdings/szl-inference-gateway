"""Tier-pinned payment amounts for the PAYMENT-CONTEXT origin gate.

This is the code-gated source contract for the docs/PRICING_TIERS.md advisory
tier: the amount-pin + route-pin parameters the draft called "implementation
work for a future, code-gated PR". Source contract ONLY: no Cloudflare zone
change, no worker rule change, no live route change, and no revenue claim.
Zone-level deployment wiring remains owner-gated (Cloudflare Zone:Edit
token). The only live price today stays the $0.02 economy tier.

Doctrine (fail-closed, no bandaids):
- A tier table is the WHOLE truth for the routes it covers: a route without
  pinned amounts is not admitted (the origin gate holds it with
  COMPUTE_ROUTE_NOT_APPROVED), never permissive.
- Every amount is an exact decimal string of USDC atomic units (6 decimals)
  with no leading zeros, bounded to [1, ADVISORY_MAX_ATOMIC]. Anything else
  raises TierTableInvalid with a fixed reason; the caller denies, never
  coerces.
- Without a tier table the gate's legacy behavior is unchanged: the exact
  EXACT_AMOUNT_ATOMIC pin admitted on the paid routes.
- Advisory amounts are per-deployment PINS (the signed PAYMENT-CONTEXT scheme
  is "exact"), not an open range: $1.00 to $10.00 is the allowed span from
  which an operator pins exact amounts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .payment_context_shadow import PAID_URLS

SCHEMA = "szl.pricing-tiers/v1"
ECONOMY_TIER = "economy"
ADVISORY_TIER = "advisory"
ECONOMY_AMOUNT_ATOMIC = "20000"  # $0.02 (USDC, 6 decimals) — the only LIVE price
ADVISORY_MIN_ATOMIC = "1000000"  # $1.00 — floor of the advisory span
ADVISORY_MAX_ATOMIC = "10000000"  # $10.00 — ceiling of the advisory span
_MAX_ATOMIC_DIGITS = 15
TIER_TABLE_RESOURCE_NOT_A_PAID_URL = "TIER_TABLE_RESOURCE_NOT_A_PAID_URL"
TIER_TABLE_NOT_A_MAPPING = "TIER_TABLE_NOT_A_MAPPING"
TIER_TABLE_AMOUNTS_NOT_ITERABLE = "TIER_TABLE_AMOUNTS_NOT_ITERABLE"
TIER_TABLE_AMOUNT_INVALID = "TIER_TABLE_AMOUNT_INVALID"
TIER_TABLE_EMPTY = "TIER_TABLE_EMPTY"


class TierTableInvalid(ValueError):
    """Fixed validation failure reason. Never embeds table contents."""


def _valid_amount(amount: object) -> bool:
    """Exact atomic amount: ASCII decimal string, no leading zero, in bounds."""
    return (
        type(amount) is str
        and 1 <= len(amount) <= _MAX_ATOMIC_DIGITS
        and amount.isascii()
        and amount.isdigit()
        and amount[0] != "0"
        and 1 <= int(amount) <= int(ADVISORY_MAX_ATOMIC)
    )


def build_tier_table(
    entries: Mapping[str, Iterable[str]],
) -> dict[str, frozenset[str]]:
    """Validate and freeze a per-resource exact-amount tier table.

    entries maps a paid resource URL to the exact atomic amounts admitted on
    it. Returns {resource: frozenset(amounts)}; raises TierTableInvalid on any
    violation. The returned table is what authorize_payment_context accepts
    as tier_table: read-only, validated, and the whole truth per route.
    """
    if not isinstance(entries, Mapping):
        raise TierTableInvalid(TIER_TABLE_NOT_A_MAPPING)
    table: dict[str, frozenset[str]] = {}
    for resource, amounts in entries.items():
        if not isinstance(resource, str) or resource not in PAID_URLS:
            raise TierTableInvalid(TIER_TABLE_RESOURCE_NOT_A_PAID_URL)
        if isinstance(amounts, (str, bytes)) or not isinstance(amounts, Iterable):
            raise TierTableInvalid(TIER_TABLE_AMOUNTS_NOT_ITERABLE)
        pinned = frozenset(amounts)
        if not pinned or not all(_valid_amount(amount) for amount in pinned):
            raise TierTableInvalid(TIER_TABLE_AMOUNT_INVALID)
        table[resource] = pinned
    if not table:
        raise TierTableInvalid(TIER_TABLE_EMPTY)
    return table


def amounts_for(
    table: Mapping[str, frozenset[str]], resource: object
) -> frozenset[str] | None:
    """Return the pinned amounts for a resource, or None when unpinned."""
    if not isinstance(table, Mapping):
        return None
    pinned = table.get(resource) if isinstance(resource, str) else None
    return pinned if isinstance(pinned, frozenset) else None


def tier_summary(table: Mapping[str, frozenset[str]]) -> dict[str, Any]:
    """Safe fixed labels for receipts: route/amount counts, never contents."""
    if not isinstance(table, Mapping):
        return {"schema": SCHEMA, "state": "INVALID", "routes": 0, "amount_pins": 0}
    routes = sum(1 for key in table if isinstance(key, str))
    pins = sum(
        len(value) for value in table.values() if isinstance(value, frozenset)
    )
    return {
        "schema": SCHEMA,
        "state": "VALID" if routes and pins else "INVALID",
        "routes": routes,
        "amount_pins": pins,
    }
