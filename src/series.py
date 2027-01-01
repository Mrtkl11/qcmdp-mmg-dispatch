"""Calendar split and aligned measurements."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np

COLUMNS = ["household_power", "solar_power", "wind_power", "EUR/kWh"]
SCENARIOS = {"nominal": (1.,1.), "load120": (1.2,1.), "renew120": (1.,1.2)}


def calendar():
    days = pd.date_range("2018-01-01", "2018-12-31").strftime("%Y-%m-%d").tolist()
    return dict(train=days[:273], validation=days[273:304], test=days[304:364])


class Series:
    def __init__(self, csv, system, environment):
        self.cfg = environment
        self.system = system
        self.sha = hashlib.sha256(Path(csv).read_bytes()).hexdigest()
        data = pd.read_csv(csv, usecols=["time", *COLUMNS], parse_dates=["time"]).set_index("time").sort_index()
        if (data.index == pd.Timestamp("2019-01-01")).sum() == 1:
            data = data.drop(pd.Timestamp("2019-01-01"))
        expected = pd.date_range("2018-01-01", periods=365*96, freq="15min")
        if not data.index.equals(expected) or not np.isfinite(data.to_numpy()).all():
            raise ValueError("Expected one complete 2018 series, 96 unique rows per date")
        self.data = data
        self.days = calendar()
        self.train = data.iloc[:273*96]
        self.frames = {str(d): f for d, f in data.groupby(data.index.date)}

    def env(self, mg, day=None, scenario="nominal"):
        if self.system == 123:
            from .ieee123_mmg_env import IEEE123SingleMGEnv as Env
        else:
            from .ieee33_mmg_env import IEEE33SingleMGEnv as Env
        df = self.train if day is None else self.frames[day]
        if scenario != "nominal":
            df = df.copy()
            load, renew = SCENARIOS[scenario]
            df["household_power"] *= load
            df[["solar_power","wind_power"]] *= renew
        cfg = dict(self.cfg, nrows=len(df), random_episode_start=day is None, whole_days_only=True)
        return Env(df, cfg, mg)
