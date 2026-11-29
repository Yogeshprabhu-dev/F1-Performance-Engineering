
import fastf1

from src.data_collection.fastf1_config import configure_fastf1

configure_fastf1()

for year in [2024, 2025]:
    print(f"\n{'=' * 60}")
    print(f"SEASON: {year}")
    print("=" * 60)

    schedule = fastf1.get_event_schedule(
        year,
        include_testing=False
    )

    print("Total events:", len(schedule))

    for _, event in schedule.iterrows():
        sessions = []

        for number in range(1, 6):
            name = event.get(f"Session{number}")

            if name is not None and str(name) != "NaT":
                sessions.append(str(name))

        print(
            f"Round {int(event['RoundNumber']):02d} | "
            f"{event['EventName']} | "
            f"{', '.join(sessions)}"
        )
