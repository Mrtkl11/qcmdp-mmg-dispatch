from typing import Dict as TypingDict, Any, List
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import gym
    from gym.spaces import Box
except ImportError:
    import gymnasium as gym
    from gymnasium.spaces import Box

REQUIRED_ENV_FIELDS = {
    "time_step",
    "load_demand_scale",
    "grid_buy_price",
    "grid_sell_price",
    "curtailment_penalty",
    "load_shedding_penalty",
    "capacity_violation_weight",
    "network_loss_penalty_coef",
    "voltage_violation_weight",
    "slack_import_cost_coef",
    "voltage_min_pu",
    "voltage_max_pu",
    "base_kv",
    "base_mva",
    "power_flow_max_iterations",
    "power_flow_tolerance",
    "power_flow_relaxation",
    "load_q_ratio_scale",
    "pv_capacity",
    "wind_capacity",
    "diesel_capacity",
    "battery_capacity",
    "battery_max_power_ratio",
    "battery_soc_min",
    "battery_soc_max",
    "battery_efficiency",
    "initial_soc",
    "diesel_cost",
    "diesel_fuel_capacity",
    "fuel_consumption_rate",
    "line_capacity_pv",
    "line_capacity_wind",
    "line_capacity_diesel",
    "line_capacity_battery",
    "line_capacity_grid",
    "line_capacity_load",
    "branch_capacity_mva",
    "line_safety_margin",
    "nrows",
    "zone_load_weights",
    "zone_pv_weights",
    "zone_wind_weights",
    "episode_horizon",
    "random_episode_start",
    "reward_offset",
    "reward_scale",
    "reward_min",
    "reward_max",
    "imbalance_penalty_coef",
    "action_ramp_penalty_coef",
    "battery_action_deadband",
    "diesel_ramp_penalty_coef",
    "grid_import_penalty_coef",
    "grid_export_penalty_coef",
    "soc_target",
    "soc_deviation_penalty_coef",
    "action_gap_penalty_coef",
    "price_normalization_reference",
}

_GROUPS = json.loads((Path(__file__).resolve().parents[1] / "configs" /
                      "ieee33_groups.json").read_text(encoding="utf-8"))
DEFAULT_PARTITIONS = _GROUPS["partitions"]
DEFAULT_DEVICE_MAP = _GROUPS["device_map"]


def validate_mapping(partitions, devices):
    zones = {f"MG{i}" for i in range(1, 6)}
    if set(partitions) != zones or set(devices) != zones:
        raise ValueError("Missing or extra microgrid")
    if sorted(b for buses in partitions.values() for b in buses) != list(range(1, 34)):
        raise ValueError("Each of the 33 buses must occur exactly once")
    for zone, buses in partitions.items():
        if set(devices[zone]) != {"pv_bus", "wind_bus", "bess_bus", "diesel_bus"}:
            raise ValueError(f"Invalid equipment types in {zone}")
        for kind, sites in devices[zone].items():
            if not sites or len(set(sites)) != len(sites) or not set(sites).issubset(buses):
                raise ValueError(f"Invalid {kind} sites for {zone}")

IEEE33_BUS_LOADS_KW = {
    1: (0.0, 0.0),
    2: (100.0, 60.0),
    3: (90.0, 40.0),
    4: (120.0, 80.0),
    5: (60.0, 30.0),
    6: (60.0, 20.0),
    7: (200.0, 100.0),
    8: (200.0, 100.0),
    9: (60.0, 20.0),
    10: (60.0, 20.0),
    11: (45.0, 30.0),
    12: (60.0, 35.0),
    13: (60.0, 35.0),
    14: (120.0, 80.0),
    15: (60.0, 10.0),
    16: (60.0, 20.0),
    17: (60.0, 20.0),
    18: (90.0, 40.0),
    19: (90.0, 40.0),
    20: (90.0, 40.0),
    21: (90.0, 40.0),
    22: (90.0, 40.0),
    23: (90.0, 50.0),
    24: (420.0, 200.0),
    25: (420.0, 200.0),
    26: (60.0, 25.0),
    27: (60.0, 25.0),
    28: (60.0, 20.0),
    29: (120.0, 70.0),
    30: (200.0, 600.0),
    31: (150.0, 70.0),
    32: (210.0, 100.0),
    33: (60.0, 40.0),
}

IEEE33_BRANCHES = [
    (1, 2, 0.0922, 0.0470),
    (2, 3, 0.4930, 0.2511),
    (3, 4, 0.3660, 0.1864),
    (4, 5, 0.3811, 0.1941),
    (5, 6, 0.8190, 0.7070),
    (6, 7, 0.1872, 0.6188),
    (7, 8, 0.7114, 0.2351),
    (8, 9, 1.0300, 0.7400),
    (9, 10, 1.0440, 0.7400),
    (10, 11, 0.1966, 0.0650),
    (11, 12, 0.3744, 0.1238),
    (12, 13, 1.4680, 1.1550),
    (13, 14, 0.5416, 0.7129),
    (14, 15, 0.5910, 0.5260),
    (15, 16, 0.7463, 0.5450),
    (16, 17, 1.2890, 1.7210),
    (17, 18, 0.7320, 0.5740),
    (2, 19, 0.1640, 0.1565),
    (19, 20, 1.5042, 1.3554),
    (20, 21, 0.4095, 0.4784),
    (21, 22, 0.7089, 0.9373),
    (3, 23, 0.4512, 0.3083),
    (23, 24, 0.8980, 0.7091),
    (24, 25, 0.8960, 0.7011),
    (6, 26, 0.2030, 0.1034),
    (26, 27, 0.2842, 0.1447),
    (27, 28, 1.0590, 0.9337),
    (28, 29, 0.8042, 0.7006),
    (29, 30, 0.5075, 0.2585),
    (30, 31, 0.9744, 0.9630),
    (31, 32, 0.3105, 0.3619),
    (32, 33, 0.3410, 0.5302),
]


def build_ieee33_config(values: TypingDict[str, Any]) -> TypingDict[str, Any]:
    missing = sorted(REQUIRED_ENV_FIELDS.difference(values))
    if missing:
        raise ValueError(f"Missing environment fields: {', '.join(missing)}")
    cfg = deepcopy(values)
    cfg["bus_partitions"] = deepcopy(DEFAULT_PARTITIONS)
    cfg["device_map"] = deepcopy(DEFAULT_DEVICE_MAP)
    validate_mapping(cfg["bus_partitions"], cfg["device_map"])
    return cfg


class IEEE33SingleMGEnv(gym.Env):
    def __init__(
        self,
        data_path: str,
        config: TypingDict[str, Any],
        mg_id: int,
    ):
        super().__init__()
        self.config = build_ieee33_config(config)
        self.data = (data_path.copy() if isinstance(data_path, pd.DataFrame)
                     else pd.read_csv(data_path))
        required_columns = {
            "household_power",
            "solar_power",
            "wind_power",
            "EUR/kWh",
        }
        missing_columns = sorted(required_columns.difference(self.data.columns))
        if missing_columns:
            raise ValueError(f"Missing dataset columns: {', '.join(missing_columns)}")
        self._prepare_dataframe()

        self.nrows = int(self.config["nrows"])
        self.data = self.data.iloc[: min(self.nrows, len(self.data))].copy()

        self.num_microgrids = len(DEFAULT_PARTITIONS)
        self.mg_id = int(mg_id)
        if not 1 <= self.mg_id <= self.num_microgrids:
            raise ValueError(
                f"mg_id must be in [1, {self.num_microgrids}], got {self.mg_id}"
            )
        self.idx = self.mg_id - 1
        self.zone_name = f"MG{self.mg_id}"
        self.bus_partitions = self.config["bus_partitions"]
        self.device_map = self.config["device_map"]
        self.buses = list(self.bus_partitions[self.zone_name])
        self.devices = dict(self.device_map[self.zone_name])

        self.simulation_steps = len(self.data)
        self.current_step = 0
        self.time_step = float(self.config["time_step"])

        self.zone_load_weights = np.asarray(
            self.config["zone_load_weights"], dtype=float
        )
        self.zone_pv_weights = np.asarray(self.config["zone_pv_weights"], dtype=float)
        self.zone_wind_weights = np.asarray(
            self.config["zone_wind_weights"], dtype=float
        )
        for weights in (self.zone_load_weights, self.zone_pv_weights, self.zone_wind_weights):
            if (weights.shape != (self.num_microgrids,) or not np.isfinite(weights).all()
                    or (weights < 0).any() or weights.sum() <= 0):
                raise ValueError("Each profile requires five nonnegative weights with a positive sum")
            weights /= weights.sum()

        def arr(key: str) -> np.ndarray:
            values = np.asarray(self.config[key], dtype=float)
            if values.shape != (self.num_microgrids,):
                raise ValueError(
                    f"{key} must contain {self.num_microgrids} microgrid values"
                )
            return values

        self.pv_capacity = arr("pv_capacity")[self.idx]
        self.wind_capacity = arr("wind_capacity")[self.idx]
        self.diesel_capacity = arr("diesel_capacity")[self.idx]
        self.battery_capacity = arr("battery_capacity")[self.idx]
        self.battery_max_power_ratio = arr("battery_max_power_ratio")[self.idx]
        self.battery_soc_min = arr("battery_soc_min")[self.idx]
        self.battery_soc_max = arr("battery_soc_max")[self.idx]
        self.battery_efficiency = arr("battery_efficiency")[self.idx]
        self.initial_soc = arr("initial_soc")[self.idx]
        self.diesel_cost = arr("diesel_cost")[self.idx]
        self.diesel_fuel_capacity = arr("diesel_fuel_capacity")[self.idx]
        self.fuel_consumption_rate = arr("fuel_consumption_rate")[self.idx]

        self.line_capacity_pv = arr("line_capacity_pv")[self.idx]
        self.line_capacity_wind = arr("line_capacity_wind")[self.idx]
        self.line_capacity_diesel = arr("line_capacity_diesel")[self.idx]
        self.line_capacity_battery = arr("line_capacity_battery")[self.idx]
        self.line_capacity_grid = arr("line_capacity_grid")[self.idx]
        self.line_capacity_load = arr("line_capacity_load")[self.idx]
        self.line_safety_margin = float(self.config["line_safety_margin"])
        self.branch_capacity_mva = float(self.config["branch_capacity_mva"])

        self.grid_buy_price = float(self.config["grid_buy_price"])
        self.grid_sell_price = float(self.config["grid_sell_price"])

        self.load_demand_scale = float(self.config["load_demand_scale"])
        self.curtailment_penalty = float(self.config["curtailment_penalty"])
        self.load_shedding_penalty = float(self.config["load_shedding_penalty"])
        self.capacity_violation_weight = float(self.config["capacity_violation_weight"])
        self.network_loss_penalty_coef = float(self.config["network_loss_penalty_coef"])
        self.voltage_violation_weight = float(self.config["voltage_violation_weight"])
        self.slack_import_cost_coef = float(self.config["slack_import_cost_coef"])
        self.voltage_min_pu = float(self.config["voltage_min_pu"])
        self.voltage_max_pu = float(self.config["voltage_max_pu"])
        self.base_kv = float(self.config["base_kv"])
        self.base_mva = float(self.config["base_mva"])
        self.power_flow_max_iterations = int(self.config["power_flow_max_iterations"])
        self.power_flow_tolerance = float(self.config["power_flow_tolerance"])
        self.power_flow_relaxation = float(self.config["power_flow_relaxation"])
        if not (0 < self.line_safety_margin <= 1 and self.branch_capacity_mva > 0
                and 0 < self.voltage_min_pu < self.voltage_max_pu and self.base_mva > 0
                and self.base_kv > 0 and self.grid_buy_price > 0 and self.time_step > 0):
            raise ValueError("Invalid feeder limits, base values, reference price or dispatch interval")
        if not (0 <= self.battery_soc_min <= self.initial_soc <= self.battery_soc_max <= 1
                and 0 < self.battery_efficiency <= 1 and self.battery_capacity > 0
                and 0 <= self.config["initial_fuel_pct"] <= 100
                and self.fuel_consumption_rate > 0 and self.diesel_fuel_capacity > 0):
            raise ValueError("Invalid storage or fuel parameters")
        if self.power_flow_max_iterations <= 0:
            raise ValueError("power_flow_max_iterations must be positive")
        if self.power_flow_tolerance <= 0.0:
            raise ValueError("power_flow_tolerance must be positive")
        if not 0.0 < self.power_flow_relaxation <= 1.0:
            raise ValueError("power_flow_relaxation must be in (0, 1]")
        self.load_q_ratio_scale = float(self.config["load_q_ratio_scale"])
        self.action_gap_penalty_coef = float(self.config["action_gap_penalty_coef"])

        self._init_network_model()

        self.episode_horizon = int(self.config["episode_horizon"])
        self.random_episode_start = bool(self.config["random_episode_start"])
        self.reward_offset = float(self.config["reward_offset"])
        self.reward_scale = float(self.config["reward_scale"])
        self.reward_min = float(self.config["reward_min"])
        self.reward_max = float(self.config["reward_max"])
        self.imbalance_penalty_coef = float(self.config["imbalance_penalty_coef"])
        self.action_ramp_penalty_coef = float(self.config["action_ramp_penalty_coef"])
        self.battery_action_deadband = float(self.config["battery_action_deadband"])
        self.diesel_ramp_penalty_coef = float(self.config["diesel_ramp_penalty_coef"])
        self.grid_import_penalty_coef = float(self.config["grid_import_penalty_coef"])
        self.grid_export_penalty_coef = float(self.config["grid_export_penalty_coef"])
        self.soc_target = float(self.config["soc_target"])
        self.soc_deviation_penalty_coef = float(
            self.config["soc_deviation_penalty_coef"]
        )
        self.price_normalization_reference = float(
            self.config["price_normalization_reference"]
        )

        self.action_space = Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(75,), dtype=np.float32
        )
        _ = self.reset(seed=None)

    def _init_network_model(self) -> None:
        z_base_ohm = (self.base_kv**2) / self.base_mva
        self.network_buses = list(range(1, 34))
        self.slack_bus = 1
        self._init_volt_var()
        self.bus_p_base = np.array(
            [IEEE33_BUS_LOADS_KW[b][0] for b in self.network_buses], dtype=float
        )
        self.bus_q_base = np.array(
            [IEEE33_BUS_LOADS_KW[b][1] for b in self.network_buses], dtype=float
        )
        self.bus_load_weights_within_mg: TypingDict[str, np.ndarray] = {}
        for zone_name, buses in self.bus_partitions.items():
            w = np.array([IEEE33_BUS_LOADS_KW[b][0] for b in buses], dtype=float)
            if w.sum() <= 0:
                w = np.ones(len(buses), dtype=float)
            self.bus_load_weights_within_mg[zone_name] = w / w.sum()

        self.branches = []
        self.children: TypingDict[int, List[int]] = {b: [] for b in self.network_buses}
        self.parent: TypingDict[int, int | None] = {b: None for b in self.network_buses}
        self.branch_map = {}
        for fbus, tbus, r_ohm, x_ohm in IEEE33_BRANCHES:
            branch = {
                "from_bus": int(fbus),
                "to_bus": int(tbus),
                "r_ohm": float(r_ohm),
                "x_ohm": float(x_ohm),
                "r_pu": float(r_ohm / z_base_ohm),
                "x_pu": float(x_ohm / z_base_ohm),
            }
            self.branches.append(branch)
            self.children[int(fbus)].append(int(tbus))
            self.parent[int(tbus)] = int(fbus)
            self.branch_map[(int(fbus), int(tbus))] = branch
        self.branch_order = [(b["from_bus"], b["to_bus"]) for b in self.branches]
        self.post_order = list(reversed(self.branch_order))

    def _init_volt_var(self):
        """Optional IEEE 33 sensitivity case with fixed local inverter control."""
        options = self.config.get("volt_var", {})
        if not isinstance(options, dict) or not isinstance(options.get("enabled", False), bool):
            raise ValueError("volt_var requires an object with a boolean enabled flag")
        self._vv = None
        if not options.get("enabled", False):
            return
        curve = np.asarray(options.get("curve_pu", [0.92, 0.98, 1.02, 1.08]), dtype=float)
        limit = float(options.get("q_max_pu", 0.44))
        if (curve.shape != (4,) or not np.isfinite(curve).all() or
                not 0 < curve[0] < curve[1] <= 1 <= curve[2] < curve[3]
                or curve[1] >= curve[2] or not 0 <= limit <= 1):
            raise ValueError("Invalid volt_var curve_pu or q_max_pu")
        idle = [options.get("pv_at_night", False), options.get("wind_at_zero", False)]
        if any(not isinstance(flag, bool) for flag in idle):
            raise ValueError("pv_at_night and wind_at_zero must be booleans")
        ratio = float(options.get("kva_per_kw", 1.0))
        if not np.isfinite(ratio) or ratio < 1.0:
            raise ValueError("kva_per_kw must be finite and at least 1")
        sites = []
        for i in range(self.num_microgrids):
            for kind, label in enumerate(("pv", "wind")):
                buses = self.device_map[f"MG{i+1}"][label + "_bus"]
                rating = ratio * self.config[label + "_capacity"][i] / len(buses)
                if not np.isfinite(rating) or rating < 0:
                    raise ValueError("Invalid inverter rating")
                sites.extend((bus - 1, kind, rating) for bus in buses)
        index, kind, kva = map(np.array, zip(*sites))
        self._vv = dict(curve=curve, index=index, kind=kind, kva=kva,
                        limit=limit, idle=np.asarray(idle)[kind])

    def _inverter_limits(self, active):
        vv = self._vv
        p = active[vv["index"], vv["kind"]]
        s = vv["kva"]
        if not np.isfinite(p).all() or (np.abs(p) > s + 1e-8).any():
            raise ValueError("Inverter active output exceeds nameplate")
        available = (p > 0) | vv["idle"]
        headroom = np.sqrt(np.maximum(s**2 - p**2, 0.0))
        return p, np.where(available, np.minimum(headroom, vv["limit"] * s), 0.)

    def _prepare_dataframe(self):
        if "time" in self.data.columns:
            self.data["time"] = pd.to_datetime(self.data["time"])
            self.data = (
                self.data.sort_values("time")
                .drop_duplicates(subset="time", keep="last")
                .set_index("time")
            )
        elif not isinstance(self.data.index, pd.DatetimeIndex):
            raise ValueError("A time column or DatetimeIndex is required")

    def _profile_split(self, total_value: float, weights: np.ndarray) -> np.ndarray:
        return total_value * weights

    def _all_zone_inputs(self):
        row = self.data.iloc[self.current_step]
        total_pv = float(row["solar_power"]) * 1000.0
        total_wind = float(row["wind_power"]) * 1000.0
        total_load = float(row["household_power"]) * 1000.0 * self.load_demand_scale

        price = float(row["EUR/kWh"]) if "EUR/kWh" in row else self.grid_buy_price

        pv_all = self._profile_split(total_pv, self.zone_pv_weights)
        wind_all = self._profile_split(total_wind, self.zone_wind_weights)
        load_all = self._profile_split(total_load, self.zone_load_weights)

        pv_all = np.minimum(pv_all, self.config["pv_capacity"])
        wind_all = np.minimum(wind_all, self.config["wind_capacity"])
        return pv_all, wind_all, load_all, price

    def _zone_inputs(self):
        pv_all, wind_all, load_all, price = self._all_zone_inputs()
        return (
            float(pv_all[self.idx]),
            float(wind_all[self.idx]),
            float(load_all[self.idx]),
            float(price),
        )

    def _check_action(self, action):
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.size != 3:
            raise ValueError(f"Action must contain three values, got {a.size}")
        if not np.isfinite(a).all():
            raise ValueError("Dispatch requests must be finite")
        return np.clip(a, -1.0, 1.0)

    def _obs(
        self,
        pv,
        wind,
        load,
        diesel_power,
        grid_power,
        buy_price,
        sell_price,
        pf,
    ):
        max_load = max(
            self.pv_capacity
            + self.wind_capacity
            + self.diesel_capacity
            + self.line_capacity_grid,
            1e-6,
        )
        voltage_state = np.asarray(pf["bus_voltage_pu"], dtype=np.float32)
        line_state = np.asarray(
            [pf["line_loading_pu"][branch] for branch in self.branch_order],
            dtype=np.float32,
        )
        obs = np.concatenate(
            [
                np.array(
                    [
                        pv / max(self.pv_capacity, 1e-6),
                        wind / max(self.wind_capacity, 1e-6),
                        min(load / max_load, 2.0),
                        self.battery_soc,
                        diesel_power / max(self.diesel_capacity, 1e-6),
                        self.diesel_fuel_level / 100.0,
                        grid_power / max(self.line_capacity_grid, 1e-6),
                    ],
                    dtype=np.float32,
                ),
                voltage_state,
                line_state,
                np.array(
                    [
                        pf["total_loss_kw"] / max(float(self.bus_p_base.sum()), 1e-6),
                        buy_price / self.price_normalization_reference,
                        sell_price / self.price_normalization_reference,
                    ],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)
        return obs

    def _build_bus_injections(self, zone_snapshot, current_actions):
        p_load_kw = np.zeros(33, dtype=float)
        q_load_kvar = np.zeros(33, dtype=float)
        p_gen_kw = np.zeros(33, dtype=float)
        # Keep co-located PV and wind distinct through the joint bus merge.
        inverter_kw = np.zeros((33, 2)) if self._vv is not None else None

        def distribute(vector, sites, kw):
            share = kw / len(sites)
            for bus in sites:
                vector[bus - 1] += share

        for zone_name, buses in self.bus_partitions.items():
            zone = zone_snapshot[zone_name]
            actions = current_actions if zone_name == self.zone_name else {}
            shed = max(0.0, actions.get("load_shedding_kw", 0.0))
            demand = max(0.0, zone["load_kw"] - shed)
            for bus, weight in zip(buses, self.bus_load_weights_within_mg[zone_name]):
                base_p, base_q = IEEE33_BUS_LOADS_KW[bus]
                p_load_kw[bus - 1] = demand * weight
                if base_p > 0:
                    q_load_kvar[bus - 1] = demand * weight * base_q / base_p * self.load_q_ratio_scale

            sites = self.device_map[zone_name]
            renew = zone["pv_kw"] + zone["wind_kw"]
            cut = max(0.0, actions.get("curtailment_kw", 0.0))
            fraction = max(0.0, 1.0 - cut / renew) if renew > 0 else 0.0
            distribute(p_gen_kw, sites["pv_bus"], zone["pv_kw"] * fraction)
            distribute(p_gen_kw, sites["wind_bus"], zone["wind_kw"] * fraction)
            if inverter_kw is not None:
                distribute(inverter_kw[:, 0], sites["pv_bus"], zone["pv_kw"] * fraction)
                distribute(inverter_kw[:, 1], sites["wind_bus"], zone["wind_kw"] * fraction)
            distribute(p_gen_kw, sites["diesel_bus"], max(0.0, actions.get("diesel_power_kw", 0.0)))
            batt = actions.get("battery_power_kw", 0.0)
            distribute(p_gen_kw if batt >= 0 else p_load_kw, sites["bess_bus"], abs(batt))

        p_net_mw = (p_load_kw - p_gen_kw) / 1000.0
        q_net_mvar = q_load_kvar / 1000.0
        return {
            "p_load_kw": p_load_kw,
            "q_load_kvar": q_load_kvar,
            "p_gen_kw": p_gen_kw,
            "p_net_mw": p_net_mw,
            "q_net_mvar": q_net_mvar,
            **({"inverter_kw": inverter_kw} if inverter_kw is not None else {}),
        }

    def _run_power_flow(self, p_net_mw, q_net_mvar, *, inverter_kw=None):
        p_bus = np.asarray(p_net_mw, dtype=float) / self.base_mva
        q_bus = np.asarray(q_net_mvar, dtype=float) / self.base_mva
        # Complex backward/forward current sweep. Each row of paths
        # indicates all receiving buses downstream of that branch.
        if not hasattr(self, "_paths"):
            paths = np.zeros((len(self.branch_order), len(self.network_buses)))
            edge = {pair: i for i, pair in enumerate(self.branch_order)}
            for parent, child in self.post_order:
                i = edge[parent, child]
                paths[i, child - 1] = 1.0
                for pair, j in edge.items():
                    if pair[0] == child:
                        paths[i] += paths[j]
            self._paths = paths
            self._zline = np.array([complex(self.branch_map[k]["r_pu"],
                                            self.branch_map[k]["x_pu"]) for k in self.branch_order])
            self._send = np.array([i - 1 for i, _ in self.branch_order])
        power = p_bus + 1j * q_bus
        voltage = np.ones(len(power), dtype=np.complex128)
        vv = self._vv if inverter_kw is not None else None
        relaxation = self.power_flow_relaxation
        if vv is not None:
            active, q_cap = self._inverter_limits(inverter_kw)
            q_rated = vv["limit"] * vv["kva"]
            previous_error = np.inf
        for sweep in range(1, self.power_flow_max_iterations + 1):
            if vv is not None:
                local_voltage = np.abs(voltage[vv["index"]])
                requested = q_rated * np.interp(local_voltage, vv["curve"], [1., 0., 0., -1.])
                q_kvar = np.clip(requested, -q_cap, q_cap)
                q_gen = np.bincount(vv["index"], weights=q_kvar, minlength=33)
                power.imag = q_bus - q_gen / (1000 * self.base_mva)
            nodal_i = np.conj(power / voltage)
            branch_i = self._paths @ nodal_i
            next_v = 1.0 - self._paths.T @ (self._zline * branch_i)
            error = np.max(np.abs(next_v - voltage))
            if error <= self.power_flow_tolerance:
                break
            if vv is not None:
                if error > previous_error:
                    relaxation *= 0.5
                previous_error = error
            voltage += relaxation * (next_v - voltage)
        else:
            raise RuntimeError(f"IEEE 33-bus power flow failed to converge at step {self.current_step} "
                               f"for {self.zone_name} after {self.power_flow_max_iterations} sweeps")
        sending = voltage[self._send] * np.conj(branch_i)
        losses = self._zline.real * np.square(np.abs(branch_i))
        p_flow = dict(zip(self.branch_order, sending.real))
        q_flow = dict(zip(self.branch_order, sending.imag))
        loss_pu = dict(zip(self.branch_order, losses))
        loading = np.abs(sending) * self.base_mva / self.branch_capacity_mva
        line_loading = dict(zip(self.branch_order, loading))
        v = np.abs(voltage)
        total_loss_kw = float(losses.sum() * self.base_mva * 1000.0)
        slack = np.conj(nodal_i.sum()) * self.base_mva
        slack_p_mw = float(slack.real)
        slack_q_mvar = float(slack.imag)
        voltage_violation = np.maximum(0.0, self.voltage_min_pu - v) + np.maximum(
            0.0, v - self.voltage_max_pu
        )

        result = {
            "bus_voltage_pu": v,
            "line_p_flow_mw": {k: p_flow[k] * self.base_mva for k in p_flow},
            "line_q_flow_mvar": {k: q_flow[k] * self.base_mva for k in q_flow},
            "line_loading_pu": line_loading,
            "line_loss_kw": {k: loss_pu[k] * self.base_mva * 1000.0 for k in loss_pu},
            "total_loss_kw": total_loss_kw,
            "slack_p_mw": slack_p_mw,
            "slack_q_mvar": slack_q_mvar,
            "v_min_pu": float(v.min()),
            "v_max_pu": float(v.max()),
            "avg_voltage_dev_pu": float(np.mean(np.abs(v - 1.0))),
            "voltage_violation_sum": float(voltage_violation.sum()),
        }
        if vv is not None:
            result.update(
                bus_q_gen_kvar=q_gen, bus_q_net_kvar=power.imag * (1000 * self.base_mva),
                volt_var_sweeps=sweep, volt_var_residual_pu=float(error),
                inverters=[
                    dict(bus=int(bus + 1), kind=("pv", "wind")[kind],
                         s_kva=float(s), p_kw=float(p), q_kvar=float(q), q_limit_kvar=float(cap),
                         at_zero_enabled=bool(idle))
                    for bus, kind, s, p, q, cap, idle in zip(
                        vv["index"], vv["kind"], vv["kva"], active, q_kvar, q_cap, vv["idle"])
                ],
            )
        return result

    def _internal_loss_kw(self, pf: TypingDict[str, Any]) -> float:
        bus_set = set(self.buses)
        return float(
            sum(
                loss
                for (from_bus, to_bus), loss in pf.get("branch_loss_kw", pf["line_loss_kw"]).items()
                if from_bus in bus_set and to_bus in bus_set
            )
        )

    def _boundary_import_kw(self, pf):
        """Sending-end flows, net of incoming branch losses."""
        buses = set(self.buses)
        net = 1000.0 * pf["slack_p_mw"] if self.slack_bus in buses else 0.0
        losses = pf.get("branch_loss_kw", pf["line_loss_kw"])
        for (i, j), mw in pf.get("branch_p_flow_mw", pf["line_p_flow_mw"]).items():
            if i not in buses and j in buses:
                net += 1000.0 * mw - losses[i, j]
            elif i in buses and j not in buses:
                net -= 1000.0 * mw
        return float(net)

    def _power_flow_from_dispatch(
        self,
        zone_snapshot,
        diesel_power_kw,
        battery_power_kw,
        curtailment_kw=0.0,
        load_shedding_kw=0.0,
        correction=False,
    ):
        bus_inj = self._build_bus_injections(
            zone_snapshot,
            {
                "battery_power_kw": float(battery_power_kw),
                "diesel_power_kw": float(diesel_power_kw),
                "curtailment_kw": float(curtailment_kw),
                "load_shedding_kw": float(load_shedding_kw),
            },
        )
        pf = self._settlement_flow(bus_inj, correction)
        return {"bus_inj": bus_inj, "pf": pf}

    def _settlement_flow(self, bus, correction):
        if self._vv is not None:
            pf = self._run_power_flow(bus["p_net_mw"], bus["q_load_kvar"] / 1000.,
                                      inverter_kw=bus["inverter_kw"])
            bus["q_net_mvar"] = pf["bus_q_net_kvar"] / 1000.
            return pf
        return self._run_power_flow(bus["p_net_mw"], bus["q_net_mvar"])

    def _limit_background_load(self, zone_snapshot):
        # A local rollout has no diesel/storage actions for the four background
        # zones. In an infeasible overload, cap their net imports at their PCCs.
        shed = 0.0
        for i, cap in enumerate(self.config["line_capacity_grid"]):
            if i == self.idx:
                continue
            zone = zone_snapshot[f"MG{i + 1}"]
            excess = max(0.0, zone["load_kw"] - zone["pv_kw"] - zone["wind_kw"] - cap)
            zone["load_kw"] -= excess
            shed += excess
        return shed

    def _build_action_bounds(self):
        max_batt = self.battery_capacity * self.battery_max_power_ratio
        soc_discharge_max = max(
            0.0,
            (self.battery_soc - self.battery_soc_min)
            * self.battery_capacity
            * self.battery_efficiency,
        ) / max(self.time_step, 1e-9)
        soc_charge_max = max(
            0.0, (self.battery_soc_max - self.battery_soc) * self.battery_capacity
        ) / max(self.battery_efficiency * self.time_step, 1e-9)
        batt_min = -min(max_batt, soc_charge_max)
        batt_max = min(max_batt, soc_discharge_max)

        diesel_max = self.diesel_capacity
        fuel_lim = (
            (self.diesel_fuel_level / 100.0)
            * self.diesel_fuel_capacity
            / max(self.time_step * self.fuel_consumption_rate, 1e-9)
        )
        diesel_max = min(diesel_max, fuel_lim)

        grid_max = self.line_capacity_grid
        return {
            "diesel_min": 0.0,
            "diesel_max": max(0.0, diesel_max),
            "battery_min": float(batt_min),
            "battery_max": float(batt_max),
            "grid_min": -float(grid_max),
            "grid_max": float(grid_max),
        }

    def _raw_action_to_target_physical(self, raw_action, bounds):
        diesel_cmd, batt_cmd, grid_cmd = self._check_action(raw_action)
        batt_target = (
            0.0
            if abs(float(batt_cmd)) < self.battery_action_deadband
            else float(batt_cmd)
            * max(abs(bounds["battery_min"]), abs(bounds["battery_max"]))
        )
        diesel_target = 0.5 * (float(diesel_cmd) + 1.0) * bounds["diesel_max"]
        grid_target = float(grid_cmd) * max(
            abs(bounds["grid_min"]), abs(bounds["grid_max"])
        )
        return np.array([diesel_target, batt_target, grid_target], dtype=float)

    def _physical_action_to_policy_action(self, diesel, batt, grid, bounds):
        batt_scale = max(abs(bounds["battery_min"]), abs(bounds["battery_max"]), 1e-6)
        grid_scale = max(abs(bounds["grid_min"]), abs(bounds["grid_max"]), 1e-6)
        diesel_scale = max(bounds["diesel_max"], 1e-6)
        batt_cmd = np.clip(batt / batt_scale, -1.0, 1.0)
        diesel_cmd = (
            np.clip(2.0 * diesel / diesel_scale - 1.0, -1.0, 1.0)
            if diesel_scale > 1e-9
            else -1.0
        )
        grid_cmd = np.clip(grid / grid_scale, -1.0, 1.0)
        return np.array([diesel_cmd, batt_cmd, grid_cmd], dtype=np.float32)

    def reset(self, seed=None, *, start_step=None):
        if seed is not None:
            np.random.seed(seed)

        horizon = int(min(self.episode_horizon, self.simulation_steps))
        if horizon <= 0:
            raise ValueError("episode_horizon must be positive")
        max_start = max(0, self.simulation_steps - horizon)
        self.start_step = 0
        if start_step is not None:
            if int(start_step) != start_step or not 0 <= start_step <= max_start:
                raise ValueError("Episode start outside the supplied frame")
            self.start_step = int(start_step)
        elif self.random_episode_start and max_start > 0:
            stride = horizon if self.config.get("whole_days_only") else 1
            self.start_step = int(np.random.randint(max_start // stride + 1)) * stride
        self.end_step = int(min(self.simulation_steps, self.start_step + horizon))

        self.current_step = int(self.start_step)
        self.episode_step = 0
        self.battery_soc = float(self.initial_soc)
        self.diesel_fuel_level = float(self.config["initial_fuel_pct"])
        self.cumulative_cost = 0.0
        self.operation_history = []
        self.balance_errors = []
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.prev_diesel_power = 0.0

        pv, wind, load, price = self._zone_inputs()
        zone_pv, zone_wind, zone_load, _ = self._all_zone_inputs()
        zone_snapshot = {
            f"MG{i+1}": {
                "pv_kw": float(zone_pv[i]),
                "wind_kw": float(zone_wind[i]),
                "load_kw": float(zone_load[i]),
            }
            for i in range(self.num_microgrids)
        }
        bus_inj = self._build_bus_injections(
            zone_snapshot,
            {
                "battery_power_kw": 0.0,
                "diesel_power_kw": 0.0,
                "curtailment_kw": 0.0,
                "load_shedding_kw": 0.0,
            },
        )
        if "inverter_kw" in bus_inj:
            self.last_pf = self._settlement_flow(bus_inj, False)
        else:
            self.last_pf = self._run_power_flow(bus_inj["p_net_mw"], bus_inj["q_net_mvar"])

        sell_price = price * (self.grid_sell_price / self.grid_buy_price)
        return self._obs(pv, wind, load, 0.0, 0.0, price, sell_price, self.last_pf)

    def propose(self, action):
        """Resolve local device requests without advancing time or solving the feeder."""
        raw_action = self._check_action(action)
        zone_pv, zone_wind, zone_load, price = self._all_zone_inputs()
        zone_snapshot = {
            f"MG{i+1}": {
                "pv_kw": float(zone_pv[i]),
                "wind_kw": float(zone_wind[i]),
                "load_kw": float(zone_load[i]),
            }
            for i in range(self.num_microgrids)
        }

        pv = zone_snapshot[self.zone_name]["pv_kw"]
        wind = zone_snapshot[self.zone_name]["wind_kw"]
        load = zone_snapshot[self.zone_name]["load_kw"]
        renewable = pv + wind
        rhs = load - renewable

        bounds = self._build_action_bounds()
        target_action = self._raw_action_to_target_physical(raw_action, bounds)

        grid_target = float(np.clip(target_action[2], bounds["grid_min"], bounds["grid_max"]))
        diesel_target = float(
            np.clip(target_action[0], bounds["diesel_min"], bounds["diesel_max"])
        )
        batt_power = float(
            np.clip(target_action[1], bounds["battery_min"], bounds["battery_max"])
        )
        mode = self.config.get("exchange_rule", "balance")
        if mode not in ("balance", "shortage", "requested", "archived"):
            raise ValueError("Unsupported exchange rule")
        if mode == "archived":
            # The nominal-peak archive clips the aggregate request before
            # removing the actual battery dispatch. Keep the true load for settlement.
            rhs = float(np.clip(
                rhs,
                bounds["diesel_min"] + bounds["battery_min"] + bounds["grid_min"],
                bounds["diesel_max"] + bounds["battery_max"] + bounds["grid_max"],
            ))
        residual = rhs - batt_power
        diesel_min_feasible = max(bounds["diesel_min"], residual - bounds["grid_max"])
        diesel_max_feasible = min(bounds["diesel_max"], residual - bounds["grid_min"])

        feasible = diesel_min_feasible <= diesel_max_feasible
        pre_loss_grid = None
        if mode == "archived":
            if feasible:
                diesel_power = float(np.clip(diesel_target, diesel_min_feasible, diesel_max_feasible))
                pre_loss_grid = float(np.clip(residual - diesel_power, bounds["grid_min"], bounds["grid_max"]))
            else:
                diesel_power = diesel_target
                pre_loss_grid = grid_target
        elif feasible:
            # Share the imbalance in proportion to available ratings.
            share = bounds["diesel_max"] / max(bounds["diesel_max"] + bounds["grid_max"], 1e-9)
            request = diesel_target + share * (residual - diesel_target - grid_target)
            diesel_power = float(
                np.clip(request, diesel_min_feasible, diesel_max_feasible)
            )
        else:
            # Even the closest feasible diesel/PCC pair needs shedding or curtailment.
            diesel_power = (
                bounds["diesel_max"]
                if residual > bounds["grid_max"] + bounds["diesel_max"]
                else bounds["diesel_min"]
            )

        requested = mode == "requested" or (mode == "shortage" and not feasible)
        if requested:
            diesel_power = diesel_target
        return dict(
            request_exchange=requested, pre_loss_grid=pre_loss_grid,
            diesel_power=diesel_power, battery_power=batt_power, grid_target=grid_target,
            target_action=target_action, bounds=bounds, zone_snapshot=zone_snapshot, price=price,
        )

    @staticmethod
    def _exchange_limits(proposal, internal_loss_kw):
        bounds = proposal["bounds"]
        lower, upper = bounds["grid_min"], bounds["grid_max"]
        if proposal.get("pre_loss_grid") is not None:
            # Retain the archive's PCC loss correction at every fixed-point iteration.
            grid = float(np.clip(proposal["pre_loss_grid"] + internal_loss_kw, lower, upper))
            return grid, grid
        if proposal.get("request_exchange"):
            return proposal["grid_target"], proposal["grid_target"]
        return lower, upper

    @staticmethod
    def _damped_recourse(shed, cut, next_shed, next_cut, damping):
        """Damp sign-reversing PCC residuals near the inverter capability curve."""
        current = np.asarray(shed) - np.asarray(cut)
        residual = (np.asarray(next_shed) - np.asarray(next_cut)) - current
        previous, weight = damping
        if previous is not None:
            oscillating = (residual * previous < 0) & (np.abs(residual) >= .7 * np.abs(previous))
            weight = np.where(oscillating, weight * .5, weight)
        trial = current + weight * residual
        return np.maximum(trial, 0.), np.maximum(-trial, 0.), (residual, weight)

    def _local_settlement(self, proposal):
        zone_snapshot = {key: dict(value) for key, value in proposal["zone_snapshot"].items()}
        zone = zone_snapshot[self.zone_name]
        load = zone["load_kw"]
        renewable = zone["pv_kw"] + zone["wind_kw"]
        rhs = load - renewable
        bounds = proposal["bounds"]
        diesel_power, batt_power = proposal["diesel_power"], proposal["battery_power"]
        emergency_pf = None
        # Recourse changes the feeder losses, so solve again until
        # the bounded PCC exchange and the actual bus injections agree to 1 mW.
        load_shedding = curtail = background_shed = 0.0
        limit = self.power_flow_max_iterations
        damping = (None, .5)
        for iteration in range(limit * (2 if getattr(self, "_vv", None) is not None else 1)):
            final_evaluation = self._power_flow_from_dispatch(
                zone_snapshot, diesel_power, batt_power,
                curtailment_kw=curtail, load_shedding_kw=load_shedding,
                correction=iteration > 0,
            )
            pf, bus_inj = final_evaluation["pf"], final_evaluation["bus_inj"]
            internal_loss_kw = self._internal_loss_kw(pf)
            net_demand = rhs + internal_loss_kw - batt_power - diesel_power
            grid_required = net_demand + curtail - load_shedding
            grid_power = float(np.clip(grid_required, bounds["grid_min"], bounds["grid_max"]))
            final_balance_error = grid_power - grid_required
            low, high = self._exchange_limits(proposal, internal_loss_kw)
            next_shed = min(load, max(0.0, net_demand - high))
            next_curtail = min(renewable, max(0.0, low - net_demand))
            if (abs(final_balance_error) <= 1e-6 and abs(next_shed - load_shedding) <= 1e-6
                    and abs(next_curtail - curtail) <= 1e-6):
                break
            if final_balance_error < 0 and load_shedding >= load and not background_shed:
                background_shed = self._limit_background_load(zone_snapshot)
                if background_shed:
                    emergency_pf = pf
                    load_shedding = curtail = 0.0
                    continue
            if iteration + 1 >= limit:
                load_shedding, curtail, damping = self._damped_recourse(
                    load_shedding, curtail, next_shed, next_curtail, damping)
            else:
                load_shedding, curtail = next_shed, next_curtail
        else:
            raise RuntimeError(
                f"Power balance did not converge for {self.zone_name} at step "
                f"{self.current_step}, residual {final_balance_error:.8g} kW"
            )
        return dict(pf=pf, bus_inj=bus_inj, grid_power=grid_power, load_shedding=load_shedding,
                    curtailment=curtail, background_load_shedding_kw=background_shed,
                    emergency_pf=emergency_pf)

    def step(self, action, *, joint=None):
        proposal = None if joint is None else joint.get("proposal")
        if proposal is None:
            proposal = self.propose(action)
        result = self._local_settlement(proposal) if joint is None else joint
        pf, bus_inj = result["pf"], result["bus_inj"]
        zone = proposal["zone_snapshot"][self.zone_name]
        pv, wind, load = zone["pv_kw"], zone["wind_kw"], zone["load_kw"]
        price = proposal["price"]
        bounds, target_action = proposal["bounds"], proposal["target_action"]
        diesel_power, batt_power = proposal["diesel_power"], proposal["battery_power"]
        load_shedding, curtail = result["load_shedding"], result["curtailment"]
        grid_power = result["grid_power"]
        background_shed = result.get("background_load_shedding_kw", 0.0)
        emergency_pf = result.get("emergency_pf")
        served_load = load - load_shedding
        internal_loss_kw = self._internal_loss_kw(pf)
        final_balance_error = (pv + wind - curtail + diesel_power + batt_power
                               + grid_power - served_load - internal_loss_kw)
        if not (0 <= load_shedding <= load and 0 <= curtail <= pv + wind
                and bounds["grid_min"] <= grid_power <= bounds["grid_max"]
                and bounds["diesel_min"] <= diesel_power <= bounds["diesel_max"]
                and bounds["battery_min"] <= batt_power <= bounds["battery_max"]
                and abs(final_balance_error) <= 1.0001e-6):
            raise ValueError(f"Invalid settlement at {self.zone_name}, step {self.current_step}: "
                             f"balance residual {final_balance_error:.9g} kW")
        self.last_pf = pf

        dsoc = (
            -(batt_power * self.time_step)
            / max(self.battery_capacity * self.battery_efficiency, 1e-6)
            if batt_power >= 0
            else (abs(batt_power) * self.time_step * self.battery_efficiency)
            / max(self.battery_capacity, 1e-6)
        )
        self.battery_soc = float(
            np.clip(self.battery_soc + dsoc, self.battery_soc_min, self.battery_soc_max)
        )

        fuel_used = diesel_power * self.fuel_consumption_rate * self.time_step
        self.diesel_fuel_level = float(
            100.0
            * max(
                0.0,
                self.diesel_fuel_capacity * self.diesel_fuel_level / 100.0 - fuel_used,
            )
            / max(self.diesel_fuel_capacity, 1e-6)
        )

        dispatch_capacity_excess = sum(
            max(0.0, abs(v) - cap)
            for v, cap in [
                (pv, self.line_capacity_pv * self.line_safety_margin),
                (wind, self.line_capacity_wind * self.line_safety_margin),
                (diesel_power, self.line_capacity_diesel * self.line_safety_margin),
                (batt_power, self.line_capacity_battery * self.line_safety_margin),
                (grid_power, self.line_capacity_grid * self.line_safety_margin),
                (served_load, self.line_capacity_load * self.line_safety_margin),
            ]
        )
        # Background emergency relief must never erase an observed overload.
        risk_cases = (pf,) if emergency_pf is None else (pf, emergency_pf)
        branch_capacity_excess = 1000.0 * self.branch_capacity_mva * max(
            sum(max(0.0, loading - self.line_safety_margin)
                for loading in case["line_loading_pu"].values())
            for case in risk_cases
        )
        capacity_excess = dispatch_capacity_excess + branch_capacity_excess
        line_penalty = self.capacity_violation_weight * capacity_excess

        current_sell_price = (
            price * (self.grid_sell_price / self.grid_buy_price)
            if self.grid_buy_price > 1e-6
            else 0.0
        )

        diesel_cost = diesel_power * self.diesel_cost * self.time_step
        grid_import_cost = max(grid_power, 0.0) * price * self.time_step
        grid_export_credit = max(-grid_power, 0.0) * current_sell_price * self.time_step

        voltage_penalty = max(c["voltage_violation_sum"] for c in risk_cases) * self.voltage_violation_weight
        network_loss_penalty = (
            pf["total_loss_kw"] * self.network_loss_penalty_coef * self.time_step
        )
        slack_import_penalty = (
            max(0.0, pf["slack_p_mw"]) * self.slack_import_cost_coef * self.time_step
        )
        imbalance_penalty = (
            abs(final_balance_error) * self.imbalance_penalty_coef * self.time_step
        )

        executed_policy_action = self._physical_action_to_policy_action(
            diesel_power, batt_power, grid_power, bounds
        )
        ramp_penalty = self.action_ramp_penalty_coef * float(
            np.sum(np.abs(np.asarray(executed_policy_action) - self.prev_action))
        )
        diesel_ramp_penalty = (
            self.diesel_ramp_penalty_coef
            * abs(diesel_power - self.prev_diesel_power)
            * self.time_step
        )
        grid_usage_penalty = (
            max(grid_power, 0.0) * self.grid_import_penalty_coef * self.time_step
            + max(-grid_power, 0.0) * self.grid_export_penalty_coef * self.time_step
        )
        soc_deviation_penalty = self.soc_deviation_penalty_coef * abs(
            self.battery_soc - self.soc_target
        )
        action_gap_penalty = self.action_gap_penalty_coef * float(
            np.sum(
                np.abs(
                    np.asarray(target_action)
                    - np.array([diesel_power, batt_power, grid_power])
                )
            )
        )

        operating_cost = diesel_cost + grid_import_cost - grid_export_credit
        recourse_cost = (
            curtail * self.curtailment_penalty * self.time_step
            + load_shedding * self.load_shedding_penalty * self.time_step
            + network_loss_penalty
        )
        shaping_cost = (
            slack_import_penalty
            + imbalance_penalty
            + ramp_penalty
            + diesel_ramp_penalty
            + grid_usage_penalty
            + soc_deviation_penalty
            + action_gap_penalty
        )
        economic_cost = operating_cost + recourse_cost + shaping_cost
        boundary_kw = self._boundary_import_kw(pf)
        voltage_samples = (np.asarray([v for _, _, v in pf["phase_voltage_rows"]])
                           if "phase_voltage_rows" in pf else pf["bus_voltage_pu"])
        voltage_violations = np.count_nonzero(
            (voltage_samples < self.voltage_min_pu) | (voltage_samples > self.voltage_max_pu)
        )
        reward = float(
            np.clip(
                self.reward_offset - self.reward_scale * economic_cost,
                self.reward_min,
                self.reward_max,
            )
        )
        constraint_cost = float(voltage_penalty + line_penalty)
        self.cumulative_cost += economic_cost

        self.balance_errors.append(abs(final_balance_error))

        self.operation_history.append(
            {
                "timestamp": self.data.index[self.current_step],
                "mg": self.zone_name,
                "pv_power": pv,
                "wind_power": wind,
                "load_demand": load,
                "served_load_demand": served_load,
                "battery_power": batt_power,
                "diesel_power": diesel_power,
                "grid_power": grid_power,
                "boundary_import_kw": boundary_kw,
                "boundary_minus_schedule_kw": boundary_kw - grid_power,
                "voltage_violations": int(voltage_violations),
                "voltage_samples": len(voltage_samples),
                "line_overloads": int(sum(x > 1.0 for x in pf["line_loading_pu"].values())),
                "line_samples": len(pf["line_loading_pu"]),
                "battery_soc": self.battery_soc,
                "fuel_level": self.diesel_fuel_level,
                "retail_price": price,
                "buy_price": price,
                "sell_price": current_sell_price,
                "curtailment": curtail,
                "load_shedding": load_shedding,
                "background_load_shedding_kw": background_shed,
                "pre_emergency_vmin_pu": None if emergency_pf is None else emergency_pf["v_min_pu"],
                "pre_emergency_vmax_pu": None if emergency_pf is None else emergency_pf["v_max_pu"],
                "pre_emergency_voltage_excess_pu": (
                    None if emergency_pf is None else emergency_pf["voltage_violation_sum"]
                ),
                "pre_emergency_max_loading_pu": (
                    None if emergency_pf is None else max(emergency_pf["line_loading_pu"].values())
                ),
                "power_balance_error": final_balance_error,
                "reward": reward,
                "cost": economic_cost,
                "economic_cost": economic_cost,
                "operating_cost": operating_cost,
                "recourse_cost": recourse_cost,
                "shaping_cost": shaping_cost,
                "constraint_cost": constraint_cost,
                "voltage_penalty": voltage_penalty,
                "line_penalty": line_penalty,
                "dispatch_capacity_excess_kw": dispatch_capacity_excess,
                "branch_capacity_excess_kw": branch_capacity_excess,
                "internal_network_loss_kw": internal_loss_kw,
                "network_total_loss_kw": pf["total_loss_kw"],
                "network_v_min_pu": pf["v_min_pu"],
                "network_v_max_pu": pf["v_max_pu"],
                "network_avg_voltage_dev_pu": pf["avg_voltage_dev_pu"],
                "network_voltage_violation_sum": pf["voltage_violation_sum"],
                "slack_p_mw": pf["slack_p_mw"],
                "slack_q_mvar": pf["slack_q_mvar"],
                "bus_voltage_pu": pf["bus_voltage_pu"].tolist(),
                "bus_p_load_kw": bus_inj["p_load_kw"].tolist(),
                "bus_q_load_kvar": bus_inj["q_load_kvar"].tolist(),
                "bus_p_gen_kw": bus_inj["p_gen_kw"].tolist(),
                "line_loading_pu": {
                    f"{k[0]}->{k[1]}": float(v)
                    for k, v in pf["line_loading_pu"].items()
                },
                "line_p_flow_mw": {
                    f"{k[0]}->{k[1]}": float(v) for k, v in pf["line_p_flow_mw"].items()
                },
                "line_q_flow_mvar": {
                    f"{k[0]}->{k[1]}": float(v)
                    for k, v in pf["line_q_flow_mvar"].items()
                },
                "line_loss_kw": {
                    f"{k[0]}->{k[1]}": float(v) for k, v in pf["line_loss_kw"].items()
                },
            }
        )

        if "inverters" in pf:
            self.operation_history[-1].update(
                inverters=pf["inverters"],
                bus_q_gen_kvar=pf["bus_q_gen_kvar"].tolist(),
                bus_q_net_kvar=pf["bus_q_net_kvar"].tolist(),
                volt_var_sweeps=pf["volt_var_sweeps"],
                volt_var_residual_pu=pf["volt_var_residual_pu"],
                inverter_q_kvar=float(sum(pf["bus_q_gen_kvar"][b-1] for b in self.buses)),
            )
        self.prev_action = executed_policy_action.astype(np.float32)
        self.prev_diesel_power = float(diesel_power)
        self.current_step += 1
        self.episode_step += 1
        done = self.current_step >= self.end_step

        if done:
            next_pv, next_wind, next_load, next_price = pv, wind, load, price
        else:
            next_pv, next_wind, next_load, next_price = self._zone_inputs()

        info = {
            "mg": self.zone_name,
            "cumulative_cost": self.cumulative_cost,
            "constraint_cost": constraint_cost,
            "economic_cost": economic_cost,
            "net_pen": constraint_cost,
        }
        next_sell_price = next_price * (self.grid_sell_price / self.grid_buy_price)
        obs = self._obs(
            next_pv,
            next_wind,
            next_load,
            diesel_power,
            grid_power,
            next_price,
            next_sell_price,
            pf,
        )
        return obs, reward, done, info
