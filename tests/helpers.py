import json
from datetime import date

TODAY = date(2026, 12, 24)


def reply(origin=None, destination=None, date_text=None, time=None, who=None):
    return json.dumps(
        {
            "origin": origin,
            "destination": destination,
            "date_text": date_text,
            "time_of_day": time,
            "traveller": who,
        },
        ensure_ascii=False,
    )
