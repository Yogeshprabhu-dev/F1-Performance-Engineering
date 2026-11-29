
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    ROOT / "data" / "raw" / "2024" /
    "01_Bahrain_Grand_Prix" / "Qualifying" /
    "telemetry_all_drivers"
)

CAR_REQUIRED = {
    "Date", "RPM", "Speed", "nGear",
    "Throttle", "Brake", "DRS", "Time", "SessionTime"
}
POSITION_REQUIRED = {
    "Date", "Status", "X", "Y", "Z", "Time", "SessionTime"
}

metadata = pd.read_csv(BASE / "lap_metadata.csv")

checks = []
for _, row in metadata.iterrows():
    driver = row["driver"]

    files = {
        "car": BASE / "car" / f"{driver}_car_data.csv",
        "position": BASE / "position" / f"{driver}_position_data.csv",
        "distance": BASE / "car" / f"{driver}_car_data_distance.csv",
    }

    result = {"driver": driver, "status": "PASS", "issues": []}

    for kind, path in files.items():
        if not path.exists():
            result["issues"].append(f"Missing {kind} file")
            continue

        try:
            df = pd.read_csv(path)

            if df.empty:
                result["issues"].append(f"{kind}: empty file")
                continue

            if kind == "car":
                expected = CAR_REQUIRED
                expected_count = int(row["car_samples"])
            elif kind == "position":
                expected = POSITION_REQUIRED
                expected_count = int(row["position_samples"])
            else:
                expected = set()
                expected_count = int(row["car_samples"])

            missing = expected - set(df.columns)
            if missing:
                result["issues"].append(
                    f"{kind}: missing columns {sorted(missing)}"
                )

            if len(df) != expected_count:
                result["issues"].append(
                    f"{kind}: {len(df)} rows, expected {expected_count}"
                )

            if "Time" in df.columns:
                times = pd.to_timedelta(df["Time"], errors="coerce")
                if times.isna().any():
                    result["issues"].append(f"{kind}: invalid Time values")
                elif not times.is_monotonic_increasing:
                    result["issues"].append(f"{kind}: Time is not increasing")

        except Exception as exc:
            result["issues"].append(f"{kind}: read error: {exc}")

    if result["issues"]:
        result["status"] = "CHECK"

    checks.append(result)

print("\nTELEMETRY VALIDATION")
print("=" * 65)

for item in checks:
    details = "; ".join(item["issues"]) if item["issues"] else "All checks passed"
    print(f'{item["driver"]:>4} | {item["status"]:<5} | {details}')

passed = sum(x["status"] == "PASS" for x in checks)
checked = len(checks)

print("=" * 65)
print(f"Drivers checked: {checked}")
print(f"Passed: {passed}")
print(f"Need review: {checked - passed}")

if checked != 20 or passed != 20:
    raise SystemExit("VALIDATION NEEDS REVIEW")

print("VALIDATION PASSED")
