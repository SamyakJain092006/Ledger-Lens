# Data model

## How a card payment flows

```mermaid
sequenceDiagram
    participant C as Cardholder
    participant M as Merchant (POS / ledger)
    participant N as Card network
    participant B as Bank (issuer / acquirer)
    C->>M: taps card
    M->>N: authorization request
    N->>B: forwards to issuer
    B-->>N: approved (auth_code)
    N-->>M: approved
    Note over M: merchant ledger records the sale
    Note over N: network log records the authorization
    Note over N,B: overnight: clearing + settlement batch (T+1 / T+2)
    Note over B: settlement file records money actually moved
```

* **Authorization** (`auth_ts`) is the real-time "yes, the card is good for this amount".
  No money moves yet.
* **Settlement** (`settle_ts`) is when funds actually move between banks, usually in a
  nightly batch one or two days later (T+1 / T+2). Settlement later than T+2 is
  `LATE_SETTLEMENT`.

Three parties record the same payment independently, so their records can disagree.
Reconciliation finds and explains every disagreement ("break").

## Conventions

| Convention | Why |
|---|---|
| Amounts are integers in **minor units** (`12345` = 123.45) | Floats can't represent 0.10 exactly; sums drift |
| Timestamps are **Unix epoch seconds, UTC** | Unambiguous, compact, cheap to compare in C++. The simulator treats each city's local clock as UTC to keep "odd hours" simple |
| Card numbers are never stored, only a **PAN token** | PCI-DSS: the real card number (PAN) must not spread across systems |

## Fields

| Field | Meaning |
|---|---|
| `txn_id` | Transaction ID shared by all parties (`TX0000000001`). Can be **blank or garbled** in a source file (one digit misread as a look-alike letter, e.g. `0`→`O`, `5`→`S`), so matching cannot rely on it alone |
| `pan_token` | Token standing in for the card number (Primary Account Number) |
| `merchant_id` | Merchant identifier |
| `mcc` | **Merchant Category Code**, 4 digits for the business type (5411 grocery, 5812 restaurants, 7995 gambling, ...) |
| `amount_minor` | Amount in minor units of `currency` |
| `currency` | ISO 4217 code of the merchant's city (INR, USD, EUR, ...). No FX conversion |
| `txn_type` | `PURCHASE` or `REFUND` |
| `orig_txn_id` | For refunds: the purchase being refunded |
| `auth_ts` | Authorization time |
| `settle_ts` | Settlement time (bank file only). Empty if never settled |
| `auth_code` | 6-digit approval code from the issuer (network log) |
| `city`, `lat`, `lon` | Merchant location, used by the impossible-travel rule |
| `merchant_ref` / `network_ref` / `bank_ref` | Each system's own internal row reference |

## Files written by `ledgerlens generate`

| File | Who produced it | Quirks injected |
|---|---|---|
| `merchant_ledger.csv` | Merchant POS / ledger | Missing rows, duplicate postings, clock skew of up to ±90 s, corrupted IDs |
| `network_log.csv` | Card network | Complete (it sees every authorization); corrupted IDs |
| `bank_settlement.csv` | Settlement bank | Unsettled purchases/refunds, wrong amounts, duplicates, late settlement, corrupted IDs |
| `truth/transactions.csv` | Ground truth | What really happened |
| `truth/labels.csv` | Ground truth | Injected `break_type`, `break_view`, `id_corrupted_in`, `is_fraud`, `fraud_type` per txn |
| `truth/refmap.csv` | Ground truth | Maps every source row (`ref`) to its true `txn_id` (used to score the reconciler) |

Reconcilers and fraud models must only read the three source files. The `truth/` folder
is for evaluation only.

## Break (reason) codes

| Code | Injected as | Real-world cause |
|---|---|---|
| `MISSING_IN_BANK` | purchase in merchant + network, absent from bank | settlement failed or was rejected |
| `MISSING_IN_MERCHANT` | purchase in network + bank, absent from merchant | POS crash, offline sale never synced |
| `AMOUNT_MISMATCH` | bank amount differs by 2–15% | tips added after auth, partial capture, fee errors |
| `DUPLICATE` | same txn twice in merchant or bank file | retries, double posting, double settlement |
| `LATE_SETTLEMENT` | settled on T+4..T+9 instead of T+1/T+2 | batch delays, holidays, holds |
| `REFUND_UNSETTLED` | refund in merchant + network, absent from bank | refund never actually paid back to the cardholder |

Each injected break hits a distinct transaction (one label per transaction), so a
reconciler's precision and recall can be measured exactly. ID corruption is applied only
to clean transactions: it is a matching difficulty, not a break.

## Fraud patterns

| Type | Pattern | Rule that should catch it |
|---|---|---|
| `VELOCITY` | 8–15 charges of 1–5 USD-equivalent at one online merchant (MCC 5815) within 10 min | sliding-window count per card |
| `IMPOSSIBLE_TRAVEL` | Card used in a city more than 1500 km from a recent legit use, 10 min to 2 h later | haversine distance / time > plausible speed |
| `AMOUNT_SPIKE` | 15–40× the card's median ticket at electronics/jewelry | z-score vs card's rolling history |
| `ODD_HOURS_NEW_MCC` | 01:00–04:59 charge in a risky category (jewelry, gambling, wire transfer) the card never used | new-MCC + hour-of-day check |

Legitimate behaviour also includes noise that can trigger rules falsely, which keeps the
problem realistic: about 5% of cards take a multi-day trip to another city, people
occasionally shop at night, and ticket sizes are heavy-tailed (lognormal).
