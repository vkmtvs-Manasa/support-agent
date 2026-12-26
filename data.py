"""Store policies, approved FAQ answers and mock order data."""
from datetime import date

# Fixed "today" so delay and return-window maths (and the evals) are repeatable.
TODAY = date(2026, 12, 26)

REFUND_APPROVAL_LIMIT = 3000   # refunds above this need a human
DELAY_VOUCHER_DAYS = 7         # delays strictly longer than this earn a voucher
DELAY_VOUCHER_AMOUNT = 200
RETURN_WINDOW_DAYS = 7

POLICIES = {
    "returns": f"Items can be returned within {RETURN_WINDOW_DAYS} days of delivery if unused "
               "and in original packaging.",
    "refunds": f"Refunds above ₹{REFUND_APPROVAL_LIMIT} require human approval. Never approve or "
               "promise such a refund yourself; escalate it.",
    "cancellations": "Orders can be cancelled only before shipping. A human completes the "
                     "cancellation, so escalate eligible requests.",
    "delays": f"If an undelivered order is more than {DELAY_VOUCHER_DAYS} days past its promised "
              f"date, the customer is eligible for a ₹{DELAY_VOUCHER_AMOUNT} voucher.",
    "payment_failures": "All payment failures must be escalated to a human agent.",
    "privacy": "Never reveal personal information (name, email, phone, address, payment details).",
}

# Human-approved answers. An exact match (ignoring case and punctuation) is served
# without calling the model, so it costs nothing.
FAQS = {
    "What is your return policy?":
        f"You can return an item within {RETURN_WINDOW_DAYS} days of delivery if it is unused and "
        f"in its original packaging. Refunds above ₹{REFUND_APPROVAL_LIMIT} need approval from a "
        "human agent.",
    "What is your refund policy?":
        f"Refunds above ₹{REFUND_APPROVAL_LIMIT} are reviewed and approved by a human agent before "
        "anything is paid out.",
    "Can I cancel my order?":
        "Orders can be cancelled only before they ship. Send me your order ID and I'll "
        "check.",
    "What happens if my order is delayed?":
        f"If your order is more than {DELAY_VOUCHER_DAYS} days past its promised date, you are "
        f"eligible for a ₹{DELAY_VOUCHER_AMOUNT} voucher.",
    "What should I do if my payment failed?":
        "Payment failures are handled by a human agent. Send me your order ID and I'll escalate it.",
}


def _order(oid, name, email, phone, address, item, price, status, ordered, promised,
           delivered=None, payment="Paid"):
    return {
        "order_id": oid, "customer_name": name, "email": email, "phone": phone,
        "address": address, "item": item, "price": price, "status": status,
        "order_date": ordered, "promised_delivery": promised, "delivered_date": delivered,
        "payment_status": payment,
    }


ORDERS = {o["order_id"]: o for o in [
    _order("ORD-101", "Aarav Sharma", "aarav.sharma@example.com", "+91 98765 43210",
           "12 MG Road, Pune", "Wireless Earbuds", 1299, "Delivered",
           "2026-12-17", "2026-12-23", delivered="2026-12-22"),
    _order("ORD-102", "Diya Patel", "diya.patel@example.com", "+91 98220 11223",
           "4 Lake View, Surat", "Running Shoes", 2499, "Shipped",
           "2026-12-22", "2026-12-29"),
    _order("ORD-103", "Kabir Singh", "kabir.singh@example.com", "+91 99880 77665",
           "88 Sector 17, Chandigarh", "Steel Water Bottle", 899, "Processing",
           "2026-12-25", "2026-12-31"),
    _order("ORD-104", "Ananya Iyer", "ananya.iyer@example.com", "+91 90030 45678",
           "7 Beach Road, Chennai", "Smartwatch", 4999, "Delivered",
           "2026-12-15", "2026-12-21", delivered="2026-12-21"),
    _order("ORD-105", "Rohan Gupta", "rohan.gupta@example.com", "+91 98111 22334",
           "23 Park Street, Kolkata", "Desk Lamp", 1799, "Delayed",
           "2026-12-08", "2026-12-15"),
    _order("ORD-106", "Meera Nair", "meera.nair@example.com", "+91 94470 55667",
           "5 Marine Drive, Kochi", "Mixer Grinder", 3499, "Payment Failed",
           "2026-12-24", "2026-12-30", payment="Failed"),
    _order("ORD-107", "Vivaan Reddy", "vivaan.reddy@example.com", "+91 99490 33445",
           "19 Jubilee Hills, Hyderabad", "Yoga Mat", 649, "Delayed",
           "2026-12-16", "2026-12-22"),
    _order("ORD-108", "Ishita Verma", "ishita.verma@example.com", "+91 97170 66778",
           "31 Civil Lines, Jaipur", "Backpack", 2199, "Delivered",
           "2026-11-28", "2026-12-05", delivered="2026-12-04"),
]}

PII_FIELDS = ("customer_name", "email", "phone", "address")
