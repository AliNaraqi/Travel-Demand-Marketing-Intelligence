from __future__ import annotations

def raw_row(**overrides) -> dict:
    row = {
        "hotel": "City Hotel",
        "is_canceled": 0,
        "lead_time": 10,
        "arrival_date_year": 2016,
        "arrival_date_month": "August",
        "arrival_date_day_of_month": 10,
        "stays_in_weekend_nights": 2,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "deposit_type": "No Deposit",
        "customer_type": "Transient",
        "adr": 100.0,
        "reservation_status": "Check-Out",
        "reservation_status_date": "2016-08-14",
        "assigned_room_type": "A",
        "booking_changes": 0,
        "source_file": "fixture.csv",
    }
    row.update(overrides)
    return row


