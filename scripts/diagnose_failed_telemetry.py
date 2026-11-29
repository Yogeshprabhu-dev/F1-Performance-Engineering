
import fastf1

cases = [
    (4, "R", ["ALB", "RIC"]),
    (6, "S", ["NOR", "STR"]),
    (8, "R", ["HUL", "MAG", "OCO", "PER"]),
    (12, "FP3", ["GAS"]),
    (14, "FP1", ["OCO"]),
    (14, "FP3", ["SAI"]),
    (15, "FP3", ["PER", "TSU"]),
    (17, "FP3", ["BEA", "OCO"]),
    (20, "R", ["ALB", "TSU"]),
    (23, "R", ["COL", "OCO"]),
    (24, "R", ["PER"]),
]

for round_number, session_code, drivers in cases:
    print("\n" + "=" * 65)
    print(f"ROUND {round_number} | {session_code}")
    print("=" * 65)

    session = fastf1.get_session(
        2024, round_number, session_code
    )

    session.load(
        laps=True,
        telemetry=False,
        weather=False,
        messages=True
    )

    for driver in drivers:
        laps = session.laps[
            session.laps["Driver"] == driver
        ]

        timed = laps[laps["LapTime"].notna()]

        accurate = (
            timed[timed["IsAccurate"].eq(True)]
            if "IsAccurate" in timed.columns
            else timed
        )

        print(
            f"{driver}: "
            f"Records={len(laps)}, "
            f"Timed={len(timed)}, "
            f"Accurate={len(accurate)}"
        )
