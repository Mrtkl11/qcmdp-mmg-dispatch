"""Dispatch the five microgrids on one electrical network at a common time."""
import numpy as np
import torch


def joint_step(envs, actions):
    if len(actions) != 5 or [env.mg_id for env in envs] != [1, 2, 3, 4, 5]:
        raise ValueError("Expected MG1 through MG5, in order")
    if len({type(env) for env in envs}) != 1 or any(
        e.bus_partitions != envs[0].bus_partitions or e.device_map != envs[0].device_map
        for e in envs[1:]
    ):
        raise ValueError("All clients must use the same network and sites")
    if len({env.data.index[env.current_step] for env in envs}) != 1:
        raise ValueError("The five clocks must agree")
    proposals = [e.propose(a) for e, a in zip(envs, actions)]
    if any(p["zone_snapshot"] != proposals[0]["zone_snapshot"] or p["price"] != proposals[0]["price"]
           for p in proposals[1:]):
        raise ValueError("All clients must use the same time-series scenario")
    solver = envs[0]
    load = np.array([p["zone_snapshot"][e.zone_name]["load_kw"] for p, e in zip(proposals, envs)])
    renew = np.array([sum(p["zone_snapshot"][e.zone_name][k] for k in ("pv_kw", "wind_kw"))
                      for p, e in zip(proposals, envs)])
    residual = load - renew - np.array([p["battery_power"] + p["diesel_power"] for p in proposals])
    lo = np.array([p["bounds"]["grid_min"] for p in proposals])
    hi = np.array([p["bounds"]["grid_max"] for p in proposals])
    low, high = np.array([solver._exchange_limits(p, 0.) for p in proposals]).T
    shed = np.clip(residual - high, 0, load)
    curtail = np.clip(low - residual, 0, renew)
    # Only each partition's own nodes are taken from its injection vector.
    # Each network loss is solved once for the complete set of injections.
    limit = solver.power_flow_max_iterations
    damping = (None, .5)
    # Only the optional Volt-VAR case may require a second, damped pass.
    for iteration in range(limit * (2 if getattr(solver, "_vv", None) is not None else 1)):
        bus = None
        for i, (env, proposal) in enumerate(zip(envs, proposals)):
            local = env._build_bus_injections(
                proposal["zone_snapshot"],
                dict(diesel_power_kw=proposal["diesel_power"],
                     battery_power_kw=proposal["battery_power"],
                     curtailment_kw=curtail[i], load_shedding_kw=shed[i]))
            if bus is None:
                bus = {name: np.zeros_like(value) for name, value in local.items()}
            idx = np.asarray(env.buses, dtype=int) - 1
            for name in bus:
                bus[name][idx] = local[name][idx]
        if hasattr(solver, "_gross_load_kw"):
            solver._gross_load_kw = bus["p_load_kw"]
        pf = solver._settlement_flow(bus, iteration > 0)
        losses = np.array([e._internal_loss_kw(pf) for e in envs])
        demand = residual + losses
        low, high = np.array([solver._exchange_limits(p, loss)
                              for p, loss in zip(proposals, losses)]).T
        required = demand + curtail - shed
        grid = np.clip(required, lo, hi)
        next_shed = np.clip(demand - high, 0, load)
        next_curtail = np.clip(low - demand, 0, renew)
        if (np.max(np.abs(required - grid)) <= 1e-6
                and np.max(np.abs(next_shed - shed)) <= 1e-6
                and np.max(np.abs(next_curtail - curtail)) <= 1e-6):
            break
        if iteration + 1 >= limit and getattr(solver, "_vv", None) is not None:
            shed, curtail, damping = solver._damped_recourse(
                shed, curtail, next_shed, next_curtail, damping)
        else:
            shed, curtail = next_shed, next_curtail
    else:
        raise RuntimeError(f"Joint PCC balance did not converge at step {solver.current_step}")
    return [e.step(a, joint=dict(pf=pf, bus_inj=bus, load_shedding=float(shed[i]),
                                 curtailment=float(curtail[i]), grid_power=float(grid[i]),
                                 proposal=proposals[i]))
            for i, (e, a) in enumerate(zip(envs, actions))]


@torch.no_grad()
def joint_dispatch(trainer, envs, states=None):
    obs = joint_reset(envs)
    steps = envs[0].episode_horizon
    for t in range(steps):
        if states is not None:
            states.append(obs[0].copy())
        x = torch.as_tensor(np.stack(obs), device=trainer.device, dtype=torch.float32)
        actions, _ = trainer.actor.act(x, deterministic=True)
        step = joint_step(envs, actions.cpu().numpy())
        if any(bool(done) != (t == steps - 1) for _, _, done, _ in step):
            raise RuntimeError("Joint episode length differs from episode_horizon")
        obs = [s[0] for s in step]
    return [env.operation_history for env in envs]


def joint_reset(envs):
    """Select one common day, even when the training frame spans many days."""
    if len(envs) != 5 or any(e.episode_horizon != envs[0].episode_horizon
                             or not e.data.index.equals(envs[0].data.index) for e in envs[1:]):
        raise ValueError("Joint reset requires five clients with identical time indices and horizons")
    first = envs[0].reset()
    return [first] + [env.reset(start_step=envs[0].start_step) for env in envs[1:]]
