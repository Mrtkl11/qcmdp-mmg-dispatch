"""Unbalanced IEEE 123-bus feeder using OpenDSS."""

import json
from pathlib import Path

import numpy as np

from .ieee33_mmg_env import Box, IEEE33SingleMGEnv


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "ieee123" / "IEEE123Master.dss"
GROUPS = ROOT / "configs" / "ieee123_groups.json"
OBS_LOW = np.array([0, 0, 0, 0, -1, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1],
                   dtype=np.float32)
OBS_HIGH = np.array([1, 1, 2, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 2, 1, 1, 1, 1],
                    dtype=np.float32)


class IEEE123SingleMGEnv(IEEE33SingleMGEnv):
    """Share dispatch and costs with IEEE 33, with section 5.4's 20 inputs."""

    def __init__(self, data_path, config, mg_id):
        self.profile_mode = config.get("profile_mode", "static")
        if self.profile_mode not in ("static", "daily"):
            raise ValueError("IEEE123 profile_mode must be 'static' or 'daily'")
        import opendssdirect as odd

        self.model = json.loads(GROUPS.read_text(encoding="utf-8"))
        self.dss = d = odd.NewContext()
        d.Basic.AllowChangeDir(False)
        d.Text.Command(f'Redirect "{MASTER}"')
        d.Solution.MaxIterations(int(config["power_flow_max_iterations"]))
        d.Solution.MaxControlIterations(int(config["max_control_iterations"]))
        d.Solution.Convergence(float(config["power_flow_tolerance"]))
        d.Solution.Solve()
        if not d.Solution.Converged() or not d.Solution.ControlActionsDone():
            raise RuntimeError("IEEE 123-bus base case failed to converge")

        self.bus_names = self.model["bus_names"]
        self.bus_index = {name: i for i, name in enumerate(self.bus_names)}
        if len(self.bus_index) != 132 or set(d.Circuit.AllBusNames()) != set(self.bus_names):
            raise ValueError("OpenDSS bus names differ from the configured feeder")
        d.Vsources.First()
        self.slack_bus = self.bus_index[d.CktElement.BusNames()[0].split(".")[0].lower()] + 1
        self.network_buses = list(range(1, len(self.bus_names) + 1))
        parts = self.model["partitions"]
        zones = [f"MG{i}" for i in range(1, 6)]
        if (set(parts) != set(zones) or set(self.model["device_map"]) != set(zones)
                or [len(parts[k]) for k in zones] != [27, 27, 26, 26, 26]):
            raise ValueError("Unexpected IEEE 123-bus control groups")
        if sorted(i for group in parts.values() for i in group) != self.network_buses:
            raise ValueError("Each bus must belong to exactly one control group")

        self.bus_p_base = np.zeros(len(self.bus_names))
        self.bus_q_base = np.zeros_like(self.bus_p_base)
        self.loads = []
        for name in d.Loads.AllNames():
            d.Loads.Name(name)
            bus = d.CktElement.BusNames()[0].split(".")[0].lower()
            i = self.bus_index[bus]
            kw, kvar = d.Loads.kW(), d.Loads.kvar()
            self.bus_p_base[i] += kw
            self.bus_q_base[i] += kvar
            self.loads.append((name, i, kw, kvar))

        self.injection_names = {}
        for zone, devices in self.model["device_map"].items():
            if set(devices) != {"pv_bus", "wind_bus", "diesel_bus", "bess_bus"}:
                raise ValueError(f"Incomplete device map for {zone}")
            for bus in devices.values():
                point = self.bus_names[bus - 1]
                d.Circuit.SetActiveBus(point)
                if (bus not in parts[zone] or d.Bus.kVBase() <= 1
                        or not {1, 2, 3}.issubset(d.Bus.Nodes())):
                    raise ValueError(f"Invalid connection for {zone} at {point}")
                if bus - 1 in self.injection_names:
                    continue
                name = f"rl_injection_{bus}"
                # DER are negative constant-P loads. Charging remains a positive load.
                d.Text.Command(
                    f"new load.{name} bus1={point}.1.2.3 phases=3 conn=wye "
                    f"kv={self.model['base_kv']} model=1 kw=0 kvar=0 vminpu=0.5 vmaxpu=1.5"
                )
                self.injection_names[bus - 1] = name

        self.base_taps = {}
        self.transformer_edges = {}
        for name in d.Transformers.AllNames():
            d.Transformers.Name(name)
            pair = tuple(self.bus_index[t.split(".")[0].lower()] + 1
                         for t in d.CktElement.BusNames()[:2])
            self.transformer_edges[name] = pair, d.CktElement.NumConductors()
            for winding in range(1, d.Transformers.NumWindings() + 1):
                d.Transformers.Wdg(winding)
                self.base_taps[name, winding] = d.Transformers.Tap()
        self.line_data = {}
        for name in d.Lines.AllNames():
            d.Lines.Name(name)
            key = tuple(
                self.bus_index[t.split(".")[0].lower()] + 1
                for t in d.CktElement.BusNames()[:2]
            )
            self.line_data[key] = (name, d.CktElement.NumConductors(), d.Lines.NormAmps())
        if len(self.line_data) != len(d.Lines.AllNames()):
            raise ValueError("Ambiguous line endpoints in IEEE 123-bus model")
        self.branch_order = list(self.line_data)
        self.phase_nodes = [
            (bus, int(phase))
            for bus, phase in (node.rsplit(".", 1) for node in d.Circuit.AllNodeNames())
        ]
        self.phase_bus_indices = np.array([self.bus_index[b] for b, _ in self.phase_nodes])
        self.zone_indices = {k: np.array(parts[k]) - 1 for k in zones}
        cfg = dict(
            config,
            base_kv=self.model["base_kv"],
            zone_load_weights=[float(self.bus_p_base[idx].sum()) for idx in self.zone_indices.values()],
        )
        super().__init__(data_path, cfg, mg_id)
        self.observation_space = Box(low=OBS_LOW.copy(), high=OBS_HIGH.copy(), dtype=np.float32)

    def _all_zone_inputs(self):
        if self.profile_mode == "static":
            return super()._all_zone_inputs()

        # The archived 96-step cycle starts at midnight, including on sliced days.
        row = self.data.iloc[self.current_step]
        stamp = self.data.index[self.current_step]
        quarter = 4 * stamp.hour + stamp.minute // 15
        phase = quarter / 96.0 + np.array([0.0, 0.2, 0.45, 0.65, 0.85])

        def allocate(total_kw, weights, modulation):
            adjusted = weights * modulation
            return total_kw * (adjusted / adjusted.sum())

        load = allocate(float(row["household_power"]) * 1000.0 * self.load_demand_scale,
                        self.zone_load_weights, 1 + 0.08 * np.sin(2 * np.pi * phase))
        pv = allocate(float(row["solar_power"]) * 1000.0, self.zone_pv_weights,
                      np.clip(1 + 0.12 * np.cos(2 * np.pi * phase), 0.7, 1.3))
        wind = allocate(float(row["wind_power"]) * 1000.0, self.zone_wind_weights,
                        np.clip(1 + 0.15 * np.sin(2 * np.pi * (phase + 0.1)), 0.6, 1.4))
        return (np.minimum(pv, self.config["pv_capacity"]),
                np.minimum(wind, self.config["wind_capacity"]), load, float(row["EUR/kWh"]))

    def _obs(self, pv, wind, load, diesel_power, grid_power, buy_price, sell_price, pf):
        """Use the archived feature order, including battery-first action history."""
        step = min(self.current_step, self.end_step - 1)
        stamp = self.data.index[step]
        future = pv, wind, load, buy_price
        if step + 1 < self.end_step:
            next_stamp = self.data.index[step + 1]
            if (next_stamp.date() == stamp.date() and
                    (next_stamp - stamp).total_seconds() == self.time_step * 3600):
                saved = self.current_step
                try:
                    self.current_step = step + 1
                    future = self._zone_inputs()
                finally:
                    self.current_step = saved
        max_load = max(self.pv_capacity + self.wind_capacity + self.diesel_capacity
                       + self.line_capacity_grid, 1e-6)
        power_max = max(self.battery_capacity * self.battery_max_power_ratio, 1e-6)
        loss_ref = max(300.0, self.bus_p_base.sum() * self.load_demand_scale)
        price_ref = self.price_normalization_reference
        batt = balance = 0.0
        if self.operation_history:
            last = self.operation_history[-1]
            batt = last["battery_power"]
            # Archived supply minus served demand, before subtracting line losses.
            balance = (last["pv_power"] + last["wind_power"] - last["curtailment"]
                       + last["diesel_power"] + batt + last["grid_power"]
                       - last["served_load_demand"])
        pv_ref, wind_ref = max(self.pv_capacity, 1e-6), max(self.wind_capacity, 1e-6)
        obs = np.array([
            pv / pv_ref, wind / wind_ref, load / max_load, self.battery_soc,
            batt / power_max, buy_price / price_ref, stamp.hour / 24, stamp.month / 12,
            balance / max_load, pf["v_min_pu"], pf["v_max_pu"],
            10 * pf["avg_voltage_dev_pu"], pf["total_loss_kw"] / loss_ref,
            future[0] / pv_ref, future[1] / wind_ref, future[2] / max_load,
            future[3] / price_ref, *self.prev_action[[1, 0, 2]],
        ], dtype=np.float32)
        # Keep negative prices in the next-step forecast.
        return np.clip(obs, OBS_LOW, OBS_HIGH)

    def _init_network_model(self):
        # The 33-bus initializer installs its own map before calling this hook.
        self.bus_partitions = self.config["bus_partitions"] = self.model["partitions"]
        self.device_map = self.config["device_map"] = self.model["device_map"]
        self.buses = self.bus_partitions[self.zone_name]
        self.devices = self.device_map[self.zone_name]
        self.bus_load_weights_within_mg = {}
        for zone, idx in self.zone_indices.items():
            weights = self.bus_p_base[idx]
            if weights.sum() <= 0:
                raise ValueError(f"No active load in {zone}")
            self.bus_load_weights_within_mg[zone] = weights / weights.sum()

    def _build_bus_injections(self, zone_snapshot, current_actions):
        p, g = np.zeros_like(self.bus_p_base), np.zeros_like(self.bus_p_base)
        for zone, idx in self.zone_indices.items():
            profile, dev = zone_snapshot[zone], self.device_map[zone]
            demand = profile["load_kw"]
            if zone == self.zone_name:
                demand -= max(0.0, current_actions.get("load_shedding_kw", 0.0))
            p[idx] = max(0.0, demand) * self.bus_load_weights_within_mg[zone]
            renewable = profile["pv_kw"] + profile["wind_kw"]
            fraction = 1.0
            if zone == self.zone_name and renewable > 0:
                fraction -= np.clip(current_actions.get("curtailment_kw", 0.0) / renewable, 0, 1)
            for kind in ("pv", "wind"):
                g[dev[kind + "_bus"] - 1] += fraction * profile[kind + "_kw"]
        g[self.devices["diesel_bus"] - 1] += max(0.0, current_actions.get("diesel_power_kw", 0.0))
        g[self.devices["bess_bus"] - 1] += current_actions.get("battery_power_kw", 0.0)
        q = np.divide(
            p * self.bus_q_base, self.bus_p_base, out=np.zeros_like(p), where=self.bus_p_base > 0,
        ) * self.load_q_ratio_scale
        self._gross_load_kw = p
        return dict(p_load_kw=p, q_load_kvar=q, p_gen_kw=g,
                    p_net_mw=(p - g) / 1000, q_net_mvar=q / 1000)

    def _settlement_flow(self, bus, correction):
        return self._run_power_flow(bus["p_net_mw"], bus["q_net_mvar"], correction=correction)

    def _run_power_flow(self, p_net_mw, q_net_mvar, *, correction=False):
        d = self.dss
        # Scale the original individual phase loads proportionally at each bus.
        p = self._gross_load_kw
        q = np.asarray(q_net_mvar) * 1000
        g = p - np.asarray(p_net_mw) * 1000
        for name, i, kw, kvar in self.loads:
            d.Loads.Name(name)
            d.Loads.kW(kw * p[i] / self.bus_p_base[i] if self.bus_p_base[i] else 0.0)
            d.Loads.kvar(kvar * q[i] / self.bus_q_base[i] if self.bus_q_base[i] else 0.0)
        for i, name in self.injection_names.items():
            d.Loads.Name(name)
            d.Loads.kW(-float(g[i]))
            d.Loads.kvar(0.0)
        # Permit a regulator response per dispatch. Hold those taps during
        # internal PCC loss iterations to avoid switching across a deadband.
        if correction:
            d.Solution.SolveNoControl()
        else:
            for (name, winding), tap in self.base_taps.items():
                d.Transformers.Name(name)
                d.Transformers.Wdg(winding)
                d.Transformers.Tap(tap)
            d.Solution.Solve()
        if not d.Solution.Converged() or (not correction and not d.Solution.ControlActionsDone()):
            raise RuntimeError(f"IEEE 123-bus power flow failed at step {self.current_step}")

        phase = np.asarray(d.Circuit.AllBusMagPu())
        self.phase_voltage_rows = [
            (bus, n, float(v)) for (bus, n), v in zip(self.phase_nodes, phase)
        ]
        v = np.full(len(self.bus_names), np.inf)
        np.minimum.at(v, self.phase_bus_indices, phase)
        if not np.isfinite(v).all():
            raise RuntimeError("Missing or nonfinite IEEE 123-bus voltage")
        excess = np.maximum(0, self.voltage_min_pu - phase) + np.maximum(0, phase - self.voltage_max_pu)
        flows, reactive, loading, currents, losses = {}, {}, {}, {}, {}
        for key, (name, n, amps) in self.line_data.items():
            d.Lines.Name(name)
            power = d.CktElement.Powers()[:2 * n]
            flows[key] = sum(power[::2]) / 1000
            reactive[key] = sum(power[1::2]) / 1000
            loading[key] = float(np.hypot(flows[key], reactive[key]) / self.branch_capacity_mva)
            currents[key] = max(d.CktElement.CurrentsMagAng()[:2 * n:2]) / max(amps, 1e-9)
            losses[key] = d.CktElement.Losses()[0] / 1000
        # Regulator banks can have parallel one-phase transformers on the same
        # bus pair. Include them in boundary flows without adding line features.
        branch_flows, branch_losses = dict(flows), dict(losses)
        for name, (pair, n) in self.transformer_edges.items():
            d.Transformers.Name(name)
            kw = sum(d.CktElement.Powers()[:2 * n:2])
            branch_flows[pair] = branch_flows.get(pair, 0.0) + kw / 1000
            branch_losses[pair] = branch_losses.get(pair, 0.0) + d.CktElement.Losses()[0] / 1000
        slack = d.Circuit.TotalPower()
        actual_p = np.zeros_like(p)
        for name, i, _, _ in self.loads:
            d.Loads.Name(name)
            n = d.CktElement.NumConductors()
            actual_p[i] += sum(d.CktElement.Powers()[:2*n:2])
        return dict(
            load_response_kw=actual_p-p,
            bus_voltage_pu=v, phase_voltage_rows=self.phase_voltage_rows,
            line_p_flow_mw=flows, line_q_flow_mvar=reactive,
            line_loading_pu=loading, line_current_pu=currents, line_loss_kw=losses,
            branch_p_flow_mw=branch_flows, branch_loss_kw=branch_losses,
            total_loss_kw=d.Circuit.Losses()[0] / 1000,
            slack_p_mw=-slack[0] / 1000, slack_q_mvar=-slack[1] / 1000,
            v_min_pu=float(phase.min()), v_max_pu=float(phase.max()),
            avg_voltage_dev_pu=float(np.abs(phase - 1).mean()),
            voltage_violation_sum=float(excess.sum()),
        )

    def step(self, action, *, joint=None):
        result = super().step(action, joint=joint)
        self.phase_voltage_rows = self.last_pf["phase_voltage_rows"]
        response = float(self.last_pf["load_response_kw"][self.zone_indices[self.zone_name]].sum())
        gap = self.operation_history[-1]["boundary_minus_schedule_kw"]
        self.operation_history[-1].update(
            load_response_kw=response, boundary_residual_kw=gap-response,
            bus_names=self.bus_names,
            phase_voltage_rows=self.phase_voltage_rows,
            line_current_pu={
                f"{a}->{b}": v for (a, b), v in self.last_pf["line_current_pu"].items()
            },
        )
        return result
