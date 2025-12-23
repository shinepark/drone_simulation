import numpy as np
import matplotlib.pyplot as plt

# Field (meters)
FIELD_LENGTH = 500.0   # x-direction
FIELD_WIDTH  = 300.0   # y-direction

SWATH_WIDTH  = 20.0    # distance between passes (m)

# drone parameters 
MASS_KG          = 4.0       # with payload
V_CRUISE_MEAN    = 5.0       # m/s, nominal cruise
V_CRUISE_STD     = 0.7       # m/s, random variation per trial

HOVER_POWER_MEAN = 350.0     # W, nominal hover power
HOVER_POWER_STD  = 40.0      # W, variation due to mass/wind/etc.

K_DRAG_MEAN      = 5.0       # W / (m/s)^2
K_DRAG_STD       = 1.0       # variation

BATTERY_CAPACITY_AH = 7.0    # 7000 mAh
BATTERY_VOLTAGE_V   = 22.2   # 6S LiPo, ~22.2 V nominal
USABLE_FRACTION     = 0.8    # use 80% of rated capacity

# Simulation
DT = 0.5  # time step in seconds

# safety factors
MIN_SEPARATION = 10.0  # m, minimum allowed distance between drones

# Monte Carlo
N_TRIALS = 200   # number of Monte Carlo runs


def battery_energy_joules(capacity_ah, voltage_v, usable_fraction=1.0):
    capacity_as = capacity_ah * 3600.0  # Ah -> As
    energy_j = capacity_as * voltage_v * usable_fraction
    return energy_j


def power_forward_flight(speed, p_hover, k_drag):
    return p_hover + k_drag * speed**2


def generate_lawnmower_path(field_length, field_width, swath_width):
    waypoints = []
    num_strips = int(np.ceil(field_width / swath_width))

    y = 0.0
    direction = 1  # 1: 0 -> L, -1: L -> 0

    for i in range(num_strips):
        if direction == 1:
            waypoints.append([0.0, field_length])
        else:
            waypoints.append([field_length, y])
            waypoints.append([0.0, y])

        y_next = min(field_width, y + swath_width)
        waypoints.append([waypoints[-1][0], y_next])

        y = y_next
        direction *= -1

    return np.array(waypoints, dtype=float)

def simulate_single_drone(path, v_cruise, dt, energy_joules,
                          p_hover, k_drag):
    pos_hist = []
    t_hist   = []

    energy = energy_joules
    t = 0.0

    current_pos = np.array(path[0], dtype=float)
    pos_hist.append(current_pos.copy())
    t_hist.append(t)

    for i in range(1, len(path)):
        target = np.array(path[i], dtype=float)
        segment_vec = target - current_pos
        segment_dist = np.linalg.norm(segment_vec)
        if segment_dist < 1e-6:
            continue

        direction = segment_vec / segment_dist
        remaining = segment_dist

        while remaining > 0:
            step_dist = v_cruise * dt
            if step_dist > remaining:
                step_dist = remaining

            current_pos = current_pos + direction * step_dist
            remaining -= step_dist

            P = power_forward_flight(v_cruise, p_hover, k_drag)
            dE = P * dt
            energy -= dE

            t += dt
            pos_hist.append(current_pos.copy())
            t_hist.append(t)

            if energy <= 0:
                return np.array(pos_hist), np.array(t_hist), 0.0, False

    return np.array(pos_hist), np.array(t_hist), energy, True


def assign_strips_to_drones(path, num_drones):
    strips = []
    for i in range(0, len(path) - 2, 3):
        strips.append(path[i:i+3])

    drone_paths = [[] for _ in range(num_drones)]

    for s_idx, strip in enumerate(strips):
        d_idx = s_idx % num_drones
        drone_paths[d_idx].extend(strip)

    drone_paths = [np.array(p) if len(p) > 0 else np.empty((0, 2)) for p in drone_paths]
    return drone_paths


def simulate_two_drones(path, v_cruise, dt, energy_joules,
                        min_sep, p_hover, k_drag):
    num_drones = 2
    drone_paths = assign_strips_to_drones(path, num_drones)

    positions = [None] * num_drones
    targets   = [None] * num_drones
    indices   = [0] * num_drones
    energy    = [energy_joules, energy_joules]
    done      = [False, False]

    for d in range(num_drones):
        if len(drone_paths[d]) == 0:
            done[d] = True
            continue
        positions[d] = np.array(drone_paths[d][0], dtype=float)
        indices[d]   = 1
        if indices[d] < len(drone_paths[d]):
            targets[d] = np.array(drone_paths[d][indices[d]], dtype=float)
        else:
            targets[d] = positions[d].copy()
            done[d] = True

    pos_hist = [[] for _ in range(num_drones)]
    t_hist   = []
    t = 0.0
    min_distance = np.inf

    while not all(done):
        v_drones = [v_cruise, v_cruise]

        if not done[0] and not done[1]:
            dist = np.linalg.norm(positions[0] - positions[1])
            min_distance = min(min_distance, dist)
            if dist < min_sep:
                v_drones[1] = 0.5 * v_cruise

        for d in range(num_drones):
            if done[d]:
                if positions[d] is not None:
                    pos_hist[d].append(positions[d].copy())
                continue

            direction_vec = targets[d] - positions[d]
            dist_to_target = np.linalg.norm(direction_vec)

            if dist_to_target < 1e-6:
                indices[d] += 1
                if indices[d] >= len(drone_paths[d]):
                    done[d] = True
                    pos_hist[d].append(positions[d].copy())
                    continue
                targets[d] = np.array(drone_paths[d][indices[d]], dtype=float)
                direction_vec = targets[d] - positions[d]
                dist_to_target = np.linalg.norm(direction_vec)

            direction = direction_vec / dist_to_target
            step_dist = v_drones[d] * dt
            if step_dist > dist_to_target:
                step_dist = dist_to_target

            positions[d] = positions[d] + direction * step_dist

            P = power_forward_flight(v_drones[d], p_hover, k_drag)
            dE = P * dt
            energy[d] -= dE

            if energy[d] <= 0:
                done[d] = True

            pos_hist[d].append(positions[d].copy())

        t += dt
        t_hist.append(t)

        if t > 3600 * 2:
            break

    pos_hist = [np.array(h) for h in pos_hist]
    t_hist = np.array(t_hist)
    return pos_hist, t_hist, energy, min_distance


def monte_carlo_two_drones(path, n_trials):
    """
    Run many simulations, each time drawing random parameters
    (cruise speed, hover power, drag) from normal distributions.

    Returns dictionaries of arrays for post‑processing/plotting.
    """
    E_batt = battery_energy_joules(BATTERY_CAPACITY_AH,
                                   BATTERY_VOLTAGE_V,
                                   usable_fraction=USABLE_FRACTION)

    success_flags = []
    mission_times = []
    min_seps      = []
    energy1_final = []
    energy2_final = []

    for k in range(n_trials):
        # random parameters (clip to avoid negative/too small values)
        v_cruise = max(1.0, np.random.normal(V_CRUISE_MEAN, V_CRUISE_STD))
        p_hover  = max(50.0, np.random.normal(HOVER_POWER_MEAN, HOVER_POWER_STD))
        k_drag   = max(0.1, np.random.normal(K_DRAG_MEAN, K_DRAG_STD))

        pos_two, t_two, E_rem_two, min_dist = simulate_two_drones(
            path, v_cruise, DT, E_batt, MIN_SEPARATION, p_hover, k_drag
        )

        # success if both drones are not energy‑depleted and both reached end
        # here, simply check both energies > 0 and at least one waypoint per drone
        success = (E_rem_two[0] > 0) and (E_rem_two[1] > 0) \
                  and len(pos_two[0]) > 0 and len(pos_two[1]) > 0

        success_flags.append(success)
        mission_times.append(t_two[-1] if len(t_two) > 0 else np.nan)
        min_seps.append(min_dist)
        energy1_final.append(E_rem_two[0])
        energy2_final.append(E_rem_two[1])

    return {
        "success": np.array(success_flags),
        "mission_time": np.array(mission_times),
        "min_separation": np.array(min_seps),
        "energy1": np.array(energy1_final),
        "energy2": np.array(energy2_final),
    }


if __name__ == "__main__":
    E_batt = battery_energy_joules(BATTERY_CAPACITY_AH,
                                   BATTERY_VOLTAGE_V,
                                   usable_fraction=USABLE_FRACTION)
    print(f"Battery energy (usable): {E_batt:.1f} J")

    path = generate_lawnmower_path(FIELD_LENGTH, FIELD_WIDTH, SWATH_WIDTH)
    print(f"Generated {len(path)} waypoints.")

    # one
    v_nominal = V_CRUISE_MEAN
    p_hover_nominal = HOVER_POWER_MEAN
    k_drag_nominal  = K_DRAG_MEAN

    pos_single, t_single, E_rem, success = simulate_single_drone(
        path, v_nominal, DT, E_batt, p_hover_nominal, k_drag_nominal
    )
    print(f"Single drone success: {success}, final energy: {E_rem:.1f} J, "
          f"sim time: {t_single[-1]:.1f} s")

    plt.figure()
    plt.plot(pos_single[:, 0], pos_single[:, 1], label="Drone 1 path")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("Single‑Drone Lawn‑mower Coverage (Nominal)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    #two
    pos_two, t_two, E_rem_two, min_dist = simulate_two_drones(
        path, v_nominal, DT, E_batt, MIN_SEPARATION,
        p_hover_nominal, k_drag_nominal
    )
    print(f"Two‑drone final energies: {E_rem_two}, min distance: {min_dist:.2f} m, "
          f"sim time: {t_two[-1]:.1f} s")

    plt.figure()
    for d in range(2):
        if len(pos_two[d]) > 0:
            plt.plot(pos_two[d][:, 0], pos_two[d][:, 1], label=f"Drone {d+1}")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("Two‑Drone Coverage with Simple Avoidance (Nominal)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()

    # Monte Carlo 
    results = monte_carlo_two_drones(path, N_TRIALS)
    success_rate = np.mean(results["success"])
    print(f"Monte Carlo: {success_rate*100:.1f}% of trials completed "
          "with both drones above 0 energy.")

    # Histograms
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.hist(results["mission_time"][~np.isnan(results["mission_time"])], bins=20,
             edgecolor='black')
    plt.xlabel("Mission time [s]")
    plt.ylabel("Count")
    plt.title("Mission Time Distribution")
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.hist(results["min_separation"], bins=20, edgecolor='black')
    plt.xlabel("Min separation [m]")
    plt.title("Min Separation Distribution")
    plt.grid(True)

    plt.subplot(1, 3, 3)
    plt.hist(results["energy1"]/E_batt, bins=20, alpha=0.6, label="Drone 1")
    plt.hist(results["energy2"]/E_batt, bins=20, alpha=0.6, label="Drone 2")
    plt.xlabel("Final energy / initial")
    plt.title("Final Energy Fraction")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
