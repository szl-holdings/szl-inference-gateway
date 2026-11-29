# x402 Pricing Tiers (DRAFT, PROPOSE-ONLY)

Status: leader absorb (Ouroboros Cluster F). The advisory tier's amount-pin + route-pin parameters have LANDED as a code-gated SOURCE CONTRACT (szl_inference_gateway/pricing_tiers.py wired through the origin gate; CI-tested; no live-surface change, no revenue claim). Owner GO received verbatim 2026-11-29: "execute green light on the next in queue get it all donenow". Zone-level CF wiring remains owner-gated (Cloudflare Zone:Edit token not yet provided).

## Measured today

- Current gateway price: $0.02 per request (USDC on Base), x402 v2 payment challenge on unpaid POST; fail-closed signed PAYMENT-CONTEXT origin gate validates Ed25519 JWT, exact route, timing, amount, pinned JWKS, and replay state per docs/PAYMENT_CONTEXT_GATE.md.
- Scope discipline carried verbatim from the README: reachability and posture claims only; no quality, latency, SLA, or paid-receipt claims in this document.

## Segment evidence (public sources; REPORTED, not MEASURED by the estate)

- The >= $1 advisory/inference request segment is the durable value segment per the Ouroboros leader pack (Round 2, Cluster F), following public reporting: chainalysis.com/blog/x402-agentic-payments-adoption/ (VERIFIED observable). CoinDesk 2026-07 reporting of Visa/Mastercard/Ripple joining the standard and 75M payments / $24M moved (REPORTED by source, not estate-verified). x402.agiscorecard.com (watch). Fireblocks agent-economy numbers (watch).

## Proposed tier map (draft)

| Tier | Price | Enforcement | State |
|---|---|---|---|
| economy | $0.02/request | current PAYMENT-CONTEXT gate | LIVE (measured) |
| advisory | $1.00 to $10.00/request (exact pins; USDC atomic units 1000000..10000000) | same gate; pricing_tiers.build_tier_table + gate amount_allowlist (a route without pinned amounts is held) | SOURCE CONTRACT LANDED (code-gated, CI-tested; deployment wiring owner-gated) |
| agent-contract | volume/commit terms | out of scope until CF zone wiring | PARKED (owner-gated) |

Tiers are enforced ONLY through the existing signed PAYMENT-CONTEXT origin gate (exact-route + amount + timing + JWKS + replay checks): a tier is a pinned amount/route pair in the gate contract, never a change to admission semantics. The amount-pin and route-pin parameters have LANDED as that code-gated source contract: szl_inference_gateway/pricing_tiers.py (fail-closed table validation via build_tier_table; amounts are exact decimal pins in [1, 10000000] atomic units, no leading zeros) wired through authorize_payment_context(tier_table=...) and the _check_context amount_allowlist. Default behavior without a tier_table is unchanged (the exact 20000 pin); with a table, the table is the whole truth per route: a route without pinned amounts is held COMPUTE_ROUTE_NOT_APPROVED, never permissive.

## Honesty lines

- No revenue, adoption, or volume number for the ESTATE is claimed anywhere above.
- The price table is a proposal; the only priced route that exists today is the $0.02 economy tier.
- External statistics are attributed to their reporting sources and marked REPORTED/watch accordingly.
- The tier code is a source contract only: no Cloudflare zone, worker rule, or live price has changed; the only live price remains the $0.02 economy tier.