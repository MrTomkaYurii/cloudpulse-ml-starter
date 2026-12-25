"""Лекція 4: розклад. Щопонеділка о 03:00 за Києвом."""
from datetime import date

from lec04_full_pipeline import weekly
from prefect.schedules import Cron

if __name__ == "__main__":
    weekly.serve(name="weekly-monday", schedule=Cron("0 3 * * 1", timezone="Europe/Kyiv"), parameters={"run_date": date(2026, 3, 29)})
