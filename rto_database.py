"""
rto_database.py
Owner/registration/PUC/insurance/HSRP lookup.

IMPORTANT (read this before your demo / viva):
This module reads from data/mock_rto_database.json - a SIMULATED
database. It does NOT connect to the real government VAHAN/Parivahan
database. Real vehicle-owner records are legally protected personal
data; the actual VAHAN e-Governance API requires registration as an
authorized government/institutional consumer (RTOs, insurers, traffic
police, and approved fintech/NBFC partners only).

For your internship demo this is the right approach: the mock DB has
the exact same schema/fields the real API returns, so
`get_vehicle_record()` is the ONLY function you would need to swap out
to go from "demo" to "production" - everything downstream (violation
engine, annotation, report) stays identical. This is a standard and
expected practice for a student ANPR project.
"""

import json
from dataclasses import dataclass
from typing import Optional

from config import MOCK_DB_PATH


@dataclass
class VehicleRecord:
    plate_number: str
    owner_name: str
    vehicle_model: str
    vehicle_class: str
    owned_since: str
    registration_valid_till: str
    puc_valid_till: str
    insurance_valid_till: str
    hsrp_fitted: bool
    hsrp_valid_till: Optional[str]


class RTODatabase:
    def __init__(self, db_path: str = MOCK_DB_PATH):
        with open(db_path, "r") as f:
            self._data = json.load(f)["records"]

    def get_vehicle_record(self, plate_number: str) -> Optional[VehicleRecord]:
        rec = self._data.get(plate_number)
        if rec is None:
            return None
        return VehicleRecord(plate_number=plate_number, **rec)
