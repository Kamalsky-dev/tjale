from datetime import date, timedelta

import polars as pl
import pytest

from tjale.io.smhi import nearest_stations, parse_csv
from tjale.meteo import degree_days

# Trimmed copies of the two real SMHI layouts (daily mean vs. once-a-day reading).
DAILY_MEAN = """﻿Stationsnamn;Stationsnummer;Stationsnät;Mäthöjd (meter över marken)
Rörastrand;81040;SMHIs stationsnät;2.0

Parameternamn;Beskrivning;Enhet
Lufttemperatur;medelvärde 1 dygn, 1 gång/dygn, kl 00;celsius

Från Datum Tid (UTC);Till Datum Tid (UTC);Representativt dygn;Lufttemperatur;Kvalitet;;Tidsutsnitt:
1999-01-01 00:00:01;1999-01-02 00:00:00;1999-01-01;0.9;Y;;Kvalitetskontrollerade historiska data
1999-01-02 00:00:01;1999-01-03 00:00:00;1999-01-02;-1.2;G;;Tidsperiod (fr.o.m.) = 1999-01-01
"""

SNOW = """Stationsnamn;Stationsnummer;Stationsnät;Mäthöjd (meter över marken)
Rörastrand;81040;SMHIs stationsnät;0.0

Datum;Tid (UTC);Snödjup;Kvalitet;;Tidsutsnitt:
1999-01-08;06:00:00;0.01;Y;;Kvalitetskontrollerade historiska data
1999-01-09;06:00:00;0.03;G
"""


def test_parse_daily_mean_and_snow_layouts():
    t = parse_csv(DAILY_MEAN, 2)
    assert t["date"].to_list() == [date(1999, 1, 1), date(1999, 1, 2)]
    assert t["value"].to_list() == [0.9, -1.2]
    assert t["variable"][0] == "t_mean_c"
    s = parse_csv(SNOW, 8)
    assert s["value"].to_list() == [0.01, 0.03] and s["variable"][0] == "snow_depth_m"


def test_nearest_stations_respects_coverage():
    table = pl.DataFrame({
        "station_id": [1, 2, 3], "lon": [12.0, 12.01, 12.5], "lat": [58.0, 58.0, 58.0],
        "from_date": [date(2000, 1, 1), date(2018, 1, 1), date(2000, 1, 1)],
        "to_date": [date(2026, 1, 1)] * 3,
    })
    near = nearest_stations(table, 12.0, 58.0, k=2, cover_from=date(2015, 1, 1),
                            cover_to=date(2025, 6, 1))
    assert near["station_id"].to_list() == [1, 3]  # station 2 starts too late


def _daily(temps, start=date(2020, 7, 30)):
    return pl.DataFrame({
        "station_id": [1] * len(temps),
        "date": [start + timedelta(days=i) for i in range(len(temps))],
        "t_mean_c": temps,
    })


def test_addf_accumulates_frost_and_resets_on_1_august():
    # 30 Jul, 31 Jul (old season), then 1 Aug onwards (new season): -2, -2, +1, -3
    dd = degree_days(_daily([-5.0, -5.0, -2.0, -2.0, 1.0, -3.0]))
    assert dd["addf"].to_list() == [5.0, 10.0, 2.0, 4.0, 4.0, 7.0]
    assert dd["sqrt_addf"][-1] == pytest.approx(7.0 ** 0.5)
    assert dd["frost_season"].to_list() == [2019, 2019, 2020, 2020, 2020, 2020]


def test_short_gaps_filled_long_gaps_left_missing():
    temps = [-2.0, None, -4.0] + [-1.0] + [None] * 5 + [-1.0]
    dd = degree_days(_daily(temps, start=date(2020, 11, 1)), max_fill_days=3)
    assert dd["t_mean_c"][1] == pytest.approx(-3.0)  # 1-day gap interpolated
    assert dd["t_mean_c"][4:9].is_null().all()  # 5-day gap stays missing
    assert dd["missing_days_season"][0] == 5
    assert dd["addf"][-1] == pytest.approx(2 + 3 + 4 + 1 + 1)
