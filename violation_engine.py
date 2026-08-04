"""
violation_engine.py
Business-rule layer: takes an OCR plate reading + (optional) RTO
record and decides, automatically, whether the vehicle is compliant -
this is the part that replaces an officer manually pulling the
vehicle over and checking paperwork.

Rules checked, each one independently:
  1. Number plate format / HSRP validity (regex + state code check)
  2. Registration Certificate (RC) validity
  3. Pollution Under Control (PUC) certificate validity
  4. Insurance validity
  5. High Security Registration Plate (HSRP) fitted + valid
  6. Vehicle found in RTO records at all (flags cloned/fake plates)
"""

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import List, Optional

from plate_ocr import PlateReading
from rto_database import VehicleRecord

TODAY = date.today()


@dataclass
class ViolationReport:
    plate_text: str
    is_compliant: bool
    violations: List[str] = field(default_factory=list)
    checks: dict = field(default_factory=dict)  # human-readable status per rule
    owner_record: Optional[VehicleRecord] = None


def _parse(d: Optional[str]) -> Optional[date]:
    if not d:
        return None
    return datetime.strptime(d, "%Y-%m-%d").date()


def _days_left(expiry: Optional[date]) -> Optional[int]:
    if expiry is None:
        return None
    return (expiry - TODAY).days


def evaluate(plate_reading: PlateReading, record: Optional[VehicleRecord]) -> ViolationReport:
    plate_text = plate_reading.cleaned_text or "UNREADABLE"
    violations: List[str] = []
    checks = {}

    # Rule 1: plate format / HSRP compliance of the plate itself
    if plate_reading.is_format_valid:
        checks["plate_format"] = f"VALID — {plate_reading.format_reason}"
    else:
        checks["plate_format"] = f"INVALID — {plate_reading.format_reason}"
        violations.append("Non-standard / illegal number plate format")

    # Rule 6: vehicle exists in RTO records
    if record is None:
        checks["rto_record"] = "NOT FOUND — plate not present in registry"
        violations.append("Plate not found in RTO database (possible fake/cloned plate)")
        return ViolationReport(plate_text, False, violations, checks, None)

    checks["rto_record"] = f"FOUND — owner: {record.owner_name}, {record.vehicle_model}"

    # Rule 2: Registration
    reg_expiry = _parse(record.registration_valid_till)
    reg_days = _days_left(reg_expiry)
    if reg_days is not None and reg_days < 0:
        checks["registration"] = f"EXPIRED on {record.registration_valid_till}"
        violations.append(f"Registration (RC) expired on {record.registration_valid_till}")
    else:
        checks["registration"] = f"VALID till {record.registration_valid_till} ({reg_days} days left)"

    # Rule 3: PUC
    puc_expiry = _parse(record.puc_valid_till)
    puc_days = _days_left(puc_expiry)
    if puc_days is not None and puc_days < 0:
        checks["puc"] = f"EXPIRED on {record.puc_valid_till}"
        violations.append(f"PUC certificate expired on {record.puc_valid_till}")
    else:
        checks["puc"] = f"VALID till {record.puc_valid_till} ({puc_days} days left)"

    # Rule 4: Insurance
    ins_expiry = _parse(record.insurance_valid_till)
    ins_days = _days_left(ins_expiry)
    if ins_days is not None and ins_days < 0:
        checks["insurance"] = f"EXPIRED on {record.insurance_valid_till}"
        violations.append(f"Insurance expired on {record.insurance_valid_till}")
    else:
        checks["insurance"] = f"VALID till {record.insurance_valid_till} ({ins_days} days left)"

    # Rule 5: HSRP
    if not record.hsrp_fitted:
        checks["hsrp"] = "NOT FITTED"
        violations.append("High Security Registration Plate (HSRP) not fitted")
    else:
        hsrp_expiry = _parse(record.hsrp_valid_till)
        hsrp_days = _days_left(hsrp_expiry)
        if hsrp_days is not None and hsrp_days < 0:
            checks["hsrp"] = f"EXPIRED on {record.hsrp_valid_till}"
            violations.append(f"HSRP validity expired on {record.hsrp_valid_till}")
        else:
            checks["hsrp"] = f"VALID till {record.hsrp_valid_till} ({hsrp_days} days left)"

    is_compliant = len(violations) == 0
    return ViolationReport(plate_text, is_compliant, violations, checks, record)
