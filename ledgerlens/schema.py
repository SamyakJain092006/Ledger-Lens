"""Domain model: enums and column layouts shared by every component.

See docs/schema.md for a plain-English explanation of each field.

Conventions
-----------
* Amounts are integers in minor units (cents, paise). Never floats.
* Timestamps are integer Unix epoch seconds (UTC).
* ``txn_id`` is the identifier shared by all parties. It can be blank or corrupted
  in a source file, which is why reconciliation also needs fuzzy matching.
"""

from enum import StrEnum


class TxnType(StrEnum):
    PURCHASE = "PURCHASE"
    REFUND = "REFUND"


class Source(StrEnum):
    MERCHANT = "merchant"
    NETWORK = "network"
    BANK = "bank"


class BreakType(StrEnum):
    """Reason codes for a reconciliation break (records that do not agree)."""

    MISSING_IN_BANK = "MISSING_IN_BANK"  # authorized + recorded, never settled
    MISSING_IN_MERCHANT = "MISSING_IN_MERCHANT"  # settled, but merchant has no record
    AMOUNT_MISMATCH = "AMOUNT_MISMATCH"  # settled amount differs from authorized amount
    DUPLICATE = "DUPLICATE"  # same transaction recorded twice in one source
    LATE_SETTLEMENT = "LATE_SETTLEMENT"  # settled later than the SLA (T+2)
    REFUND_UNSETTLED = "REFUND_UNSETTLED"  # refund issued, money never returned


class FraudType(StrEnum):
    VELOCITY = "VELOCITY"  # burst of rapid small charges (card testing)
    IMPOSSIBLE_TRAVEL = "IMPOSSIBLE_TRAVEL"  # two far-apart cities, too little time between
    AMOUNT_SPIKE = "AMOUNT_SPIKE"  # far above the card's normal spend
    ODD_HOURS_NEW_MCC = "ODD_HOURS_NEW_MCC"  # 1-5am, merchant category never used before


# Settlement is due within this many calendar days of authorization (T+2).
SETTLEMENT_SLA_DAYS = 2

# ---- File layouts --------------------------------------------------------

TRUTH_COLUMNS = [
    "txn_id",
    "pan_token",
    "merchant_id",
    "mcc",
    "amount_minor",
    "currency",
    "txn_type",
    "auth_ts",
    "settle_ts",
    "city",
    "lat",
    "lon",
    "auth_code",
    "orig_txn_id",
]

MERCHANT_COLUMNS = [
    "merchant_ref",
    "txn_id",
    "merchant_id",
    "pan_token",
    "amount_minor",
    "currency",
    "txn_type",
    "auth_ts",
    "orig_txn_id",
]

NETWORK_COLUMNS = [
    "network_ref",
    "txn_id",
    "pan_token",
    "merchant_id",
    "mcc",
    "amount_minor",
    "currency",
    "txn_type",
    "auth_ts",
    "auth_code",
    "city",
    "lat",
    "lon",
    "orig_txn_id",
]

BANK_COLUMNS = [
    "bank_ref",
    "txn_id",
    "pan_token",
    "merchant_id",
    "amount_minor",
    "currency",
    "txn_type",
    "auth_ts",
    "settle_ts",
]

# Ground truth, for evaluation only. A reconciler must never read these.
LABEL_COLUMNS = ["txn_id", "break_type", "break_view", "id_corrupted_in", "is_fraud", "fraud_type"]
REFMAP_COLUMNS = ["source", "ref", "txn_id"]

SOURCE_FILES = {
    Source.MERCHANT: "merchant_ledger.csv",
    Source.NETWORK: "network_log.csv",
    Source.BANK: "bank_settlement.csv",
}
REF_COLUMN = {
    Source.MERCHANT: "merchant_ref",
    Source.NETWORK: "network_ref",
    Source.BANK: "bank_ref",
}
TRUTH_DIR = "truth"
TRUTH_FILES = {
    "transactions": "transactions.csv",
    "labels": "labels.csv",
    "refmap": "refmap.csv",
}
