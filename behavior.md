from _future_ import annotations

from dataclasses import dataclass, field
from collections import deque
import math
import random


UNKNOWN = -1
FREE = 0
BLOCKED = 1
HAZARD = 2


@dataclass
class Point:
    x: int
    y: int

    def neighbors(self, width: int, height: int) -> list["Point"]:
        candidates = [
            Point(self.x + 1, self.y),
            Point(self.x - 1, self.y),
            Point(self.x, self.y + 1),
            Point(self.x, self.y - 1),
        ]
        return [
            p for p in candidates
            if 0 <= p.x < width and 0 <= p.y < height
        ]


@dataclass
class Anomaly:
    kind: str
    location: Point
    confidence: float


@dataclass
class Drone:
    drone_id: int
    pos: Point
    battery: int = 100
    assigned_frontier: Point | None = None
    local_map: list[list[int]] = field(default_factory=list)
    route: list[Point] = field(default_factory=list)
    alive: bool = True

    def init_local_map(self, width: int, height: int) -> None:
        self.local_map = [[UNKNOWN for _ in range(width)] for _ in range(height)]


@dataclass
class World:
    width: int
    height: int
    truth_map: list[list[int]]
    anomalies: list[Anomaly]


@dataclass
class SharedState:
    merged_map: list[list[int]]
    detected_anomalies: list[Anomaly] = field(default_factory=list)
    explored_cells: set[tuple[int, int]] = field(default_factory=set)


def make_demo_world(width: int = 20, height: int = 12) -> World:
    grid = [[FREE for _ in range(width)] for _ in range(height)]

    obstacles = [
        (5, 2), (5, 3), (5, 4), (5, 5),
        (10, 6), (11, 6), (12, 6), (13, 6),
        (15, 2), (15, 3), (15, 4),
    ]
    hazards = [(8, 8), (9, 8), (14, 9)]

    for x, y in obstacles:
        grid[y][x] = BLOCKED
    for x, y in hazards:
        grid[y][x] = HAZARD

    anomalies = [
        Anomaly("gas_leak", Point(17, 3), 0.0),
        Anomaly("corrosion", Point(3, 9), 0.0),
        Anomaly("standing_water", Point(14, 9), 0.0),
    ]
    return World(width=width, height=height, truth_map=grid, anomalies=anomalies)


def init_shared_map(width: int, height: int) -> list[list[int]]:
    return [[UNKNOWN for _ in range(width)] for _ in range(height)]


def sense(world: World, drone: Drone, radius: int = 2) -> list[tuple[Point, int]]:
    observations = []
    for y in range(max(0, drone.pos.y - radius), min(world.height, drone.pos.y + radius + 1)):
        for x in range(max(0, drone.pos.x - radius), min(world.width, drone.pos.x + radius + 1)):
            p = Point(x, y)
            cell_value = world.truth_map[y][x]
            observations.append((p, cell_value))
    return observations


def update_maps(drone: Drone, shared: SharedState, observations: list[tuple[Point, int]]) -> None:
    for p, cell_value in observations:
        drone.local_map[p.y][p.x] = cell_value
        shared.merged_map[p.y][p.x] = cell_value
        shared.explored_cells.add((p.x, p.y))


def detect_anomalies(world: World, drone: Drone, shared: SharedState, detection_radius: int = 1) -> None:
    for anomaly in world.anomalies:
        if any(
            existing.kind == anomaly.kind
            and existing.location == anomaly.location
            for existing in shared.detected_anomalies
        ):
            continue

        dist = abs(drone.pos.x - anomaly.location.x) + abs(drone.pos.y - anomaly.location.y)
        if dist <= detection_radius:
            confidence = min(0.95, 0.6 + 0.1 * (detection_radius - dist + 1))
            shared.detected_anomalies.append(
                Anomaly(anomaly.kind, anomaly.location, confidence)
            )


def is_frontier(shared_map: list[list[int]], p: Point) -> bool:
    if shared_map[p.y][p.x] != FREE:
        return False

    height = len(shared_map)
    width = len(shared_map[0])
    return any(
        shared_map[n.y][n.x] == UNKNOWN
        for n in p.neighbors(width, height)
    )


def find_frontiers(shared_map: list[list[int]]) -> list[Point]:
    height = len(shared_map)
    width = len(shared_map[0])
    frontiers = []
    for y in range(height):
        for x in range(width):
            p = Point(x, y)
            if is_frontier(shared_map, p):
                frontiers.append(p)
    return frontiers


def assign_frontiers(drones: list[Drone], frontiers: list[Point]) -> None:
    unclaimed = frontiers[:]
    for drone in drones:
        if not drone.alive:
            continue
        if drone.assigned_frontier in unclaimed:
            unclaimed.remove(drone.assigned_frontier)
            continue

        if not unclaimed:
            drone.assigned_frontier = None
            continue

        unclaimed.sort(key=lambda f: manhattan(drone.pos, f))
        drone.assigned_frontier = unclaimed.pop(0)


def manhattan(a: Point, b: Point) -> int:
    return abs(a.x - b.x) + abs(a.y - b.y)


def astar(shared_map: list[list[int]], start: Point, goal: Point) -> list[Point]:
    height = len(shared_map)
    width = len(shared_map[0])

    open_set = [start]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score = {(start.x, start.y): 0}
    f_score = {(start.x, start.y): manhattan(start, goal)}

    while open_set:
        current = min(open_set, key=lambda p: f_score.get((p.x, p.y), math.inf))
        if current == goal:
            return reconstruct_path(came_from, current)

        open_set.remove(current)

        for neighbor in current.neighbors(width, height):
            cell = shared_map[neighbor.y][neighbor.x]
            if cell == BLOCKED:
                continue

            # Unknown is traversable with penalty in sim so swarm can probe edges.
            step_cost = 1 if cell == FREE else 3
            if cell == HAZARD:
                step_cost = 6

            tentative_g = g_score[(current.x, current.y)] + step_cost
            nk = (neighbor.x, neighbor.y)

            if tentative_g < g_score.get(nk, math.inf):
                came_from[nk] = (current.x, current.y)
                g_score[nk] = tentative_g
                f_score[nk] = tentative_g + manhattan(neighbor, goal)
                if neighbor not in open_set:
                    open_set.append(neighbor)

    return []


def reconstruct_path(came_from: dict[tuple[int, int], tuple[int, int]], current: Point) -> list[Point]:
    path = [current]
    ck = (current.x, current.y)

    while ck in came_from:
        ck = came_from[ck]
        path.append(Point(*ck))

    path.reverse()
    return path


def step_drone(world: World, drone: Drone, shared: SharedState) -> None:
    if not drone.alive or drone.battery <= 0:
        drone.alive = False
        return

    # Sense and merge map.
    observations = sense(world, drone)
    update_maps(drone, shared, observations)
    detect_anomalies(world, drone, shared)

    # Replan if needed.
    if drone.assigned_frontier is None:
        return

    if not drone.route or drone.route[-1] != drone.assigned_frontier:
        drone.route = astar(shared.merged_map, drone.pos, drone.assigned_frontier)

    if len(drone.route) <= 1:
        return

    next_pos = drone.route[1]
    true_cell = world.truth_map[next_pos.y][next_pos.x]

    # If the route hits a real obstacle the map didn't know about, replan next tick.
    if true_cell == BLOCKED:
        shared.merged_map[next_pos.y][next_pos.x] = BLOCKED
        drone.route = []
        return

    drone.pos = next_pos
    drone.route = drone.route[1:]
    drone.battery -= 1

    if drone.battery <= 0:
        drone.alive = False


def run_simulation(steps: int = 60, swarm_size: int = 3, seed: int = 7) -> None:
    random.seed(seed)
    world = make_demo_world()
    shared = SharedState(merged_map=init_shared_map(world.width, world.height))

    drones = [
        Drone(drone_id=i, pos=Point(1, 1 + i * 2), battery=70)
        for i in range(swarm_size)
    ]
    for drone in drones:
        drone.init_local_map(world.width, world.height)

    for tick in range(steps):
        frontiers = find_frontiers(shared.merged_map)

        # If nothing is known yet, bias first drones to spread from entry.
        if not frontiers and tick == 0:
            for drone in drones:
                observations = sense(world, drone)
                update_maps(drone, shared, observations)

        frontiers = find_frontiers(shared.merged_map)
        assign_frontiers(drones, frontiers)

        for drone in drones:
            step_drone(world, drone, shared)

        print(f"\n--- tick {tick} ---")
        for drone in drones:
            target = drone.assigned_frontier
            print(
                f"drone={drone.drone_id} pos=({drone.pos.x},{drone.pos.y}) "
                f"battery={drone.battery} "
                f"target={None if target is None else (target.x, target.y)}"
            )

        if shared.detected_anomalies:
            print("detections:", [
                (a.kind, (a.location.x, a.location.y), round(a.confidence, 2))
                for a in shared.detected_anomalies
            ])

        if not frontiers:
            print("exploration complete")
            break


if _name_ == "_main_":
    run_simulation()
World

G = {(x, y, z) | x in {1,...,W}, y in {1,...,H}, z in {1,...,D}}

m(c) in {0, 1, 2}

m(c) = 0: unknown  
m(c) = 1: free  
m(c) = 2: occupied

h(c) in [0, infinity)

h(c) = hazard cost at cell c


Per-drone state

x_i(t) = [p_i(t), v_i(t)]

p_i(t) in R^3  
v_i(t) in R^3

p_i(t + dt) = p_i(t) + v_i(t) * dt

v_i(t + dt) = v_i(t) + a_i(t) * dt

||v_i(t)|| <= v_max  
||a_i(t)|| <= a_max

E_i(t + dt) = E_i(t) - dt * (a0 + a1 * ||v_i(t)|| + a2 * ||a_i(t)||)

E_i(t) >= E_return_i(t) + E_margin


Sensing radius

N_r(p_i) = {c in G | ||c - p_i||_2 <= r_s}


Occupancy update

L_i^(t+1)(c) = L_i^t(c) + l(c | z_i^t) - L_0

P_i^(t+1)(c) = 1 / (1 + exp(-L_i^(t+1)(c)))

m_i^(t+1)(c) =
- 2 if P_i^(t+1)(c) >= tau_occ
- 1 if P_i^(t+1)(c) <= tau_free
- 0 otherwise


Shared map fusion

L_shared^(t+1)(c) = sum over i of w_i(c) * L_i^(t+1)(c)

m_shared^(t+1)(c) =
- 2 if L_shared^(t+1)(c) >= lambda_occ
- 1 if L_shared^(t+1)(c) <= lambda_free
- 0 otherwise


Frontier definition

F^t = {c in G | m_shared^t(c) = 1 and there exists c' in A(c) such that m_shared^t(c') = 0}

A(c) = 6-neighborhood of c


Frontier clustering

F^t = union over k=1..K of F_k^t

g_k^t = (1 / |F_k^t|) * sum over c in F_k^t of c


Information gain of cluster k

I_k^t = sum over c in U(g_k^t, R_I) of 1[m_shared^t(c) = 0]

U(g_k^t, R_I) = {c in G | ||c - g_k^t||_2 <= R_I}


Travel cost from drone i to cluster k

C_ik^t = AStarCost(p_i^t, g_k^t)


Hazard cost of cluster k

H_k^t = sum over c in U(g_k^t, R_H) of h(c)


Battery penalty

B_ik^t = max(0, (C_ik^t + C_return(g_k^t)) / E_i^t - beta_safe)


Cluster utility

U_ik^t = alpha * I_k^t - beta * C_ik^t - gamma * H_k^t - delta * B_ik^t


Assignment variables

a_ik^t in {0, 1}


Task assignment optimization

maximize sum over i,k of a_ik^t * U_ik^t

subject to:

sum over k of a_ik^t <= 1 for all i

sum over i of a_ik^t <= 1 for all k


Assigned target

g_i*^t = g_k^t where a_ik^t = 1


A* graph

V = {c in G | m_shared^t(c) != 2}

E = {(c, c') | c' in A(c), c in V, c' in V}


Edge weight

w(c, c') = ||c - c'||_2 + eta1 * h(c') + eta2 * 1[m_shared^t(c') = 0]


Path

pi_i^t = (q_0, q_1, ..., q_M)

q_0 = nearest grid cell to p_i^t  
q_M = g_i*^t

pi_i^t = argmin over pi of sum from j=0 to M-1 of w(q_j, q_{j+1})


Path smoothing

r_i^t(s) = Spline(pi_i^t), s in [0, 1]


Desired velocity field

v_des_i^t = v_max * (r_i^t(s + ds) - r_i^t(s)) / ||r_i^t(s + ds) - r_i^t(s)||_2


Inter-drone separation

d_ij^t = ||p_i^t - p_j^t||_2

d_ij^t >= d_min for all i != j


Repulsion term

v_rep_i^t = sum over j != i of:

- kappa * (1 / d_ij^t - 1 / d_min) * (p_i^t - p_j^t) / (d_ij^t)^3, if d_ij^t < d_min
- 0 otherwise


Obstacle repulsion

O_i^t = {c in G | m_shared^t(c) = 2 and ||c - p_i^t||_2 < d_o_min}

v_obs_i^t = sum over c in O_i^t of:

kappa_o * (1 / d_ic^t - 1 / d_o_min) * (p_i^t - c) / (d_ic^t)^3

where d_ic^t = ||p_i^t - c||_2


Total commanded velocity

v_cmd_i^t = v_des_i^t + v_rep_i^t + v_obs_i^t

||v_cmd_i^t||_2 <= v_max


Acceleration controller

a_i^t = K_p * (p_ref_i^t - p_i^t) + K_v * (v_cmd_i^t - v_i^t)

||a_i^t||_2 <= a_max


Anomaly channels

s_vis(c) in [0,1]  
s_therm(c) in [0,1]  
s_gas(c) in [0,1]

S(c) = lambda1 * s_vis(c) + lambda2 * s_therm(c) + lambda3 * s_gas(c)

anomaly at c if S(c) >= theta_a


Anomaly confidence temporal filter

Sbar_t(c) = rho * Sbar_(t-1)(c) + (1 - rho) * S_t(c)

confirmed anomaly at c if Sbar_t(c) >= theta_confirm


Loss-of-comms condition

q_i^t =
- 1 if comms active
- 0 if comms lost

If q_i^t = 0:
pi_i^t = ReturnToRelayOrBase(p_i^t)


Low-battery condition

If E_i^t < E_return_i^t + E_margin:
pi_i^t = ReturnToBase(p_i^t)


Blocked route condition

If there exists q_j in pi_i^t such that m_shared^t(q_j) = 2:
pi_i^t = Replan(p_i^t, g_i*^t)


Update loop at each timestep t

1. Estimate state:
xhat_i^t = state_estimation()

2. Update local occupancy map:
L_i^t(c) = occupancy_update(z_i^t)

3. Fuse all local maps:
L_shared^t(c) = fuse_maps({L_i^t(c)})

4. Extract frontier cells:
F^t = frontier_extraction(m_shared^t)

5. Cluster frontier cells:
{F_k^t} = cluster_frontiers(F^t)

6. Compute utility for each drone-cluster pair:
U_ik^t = alpha * I_k^t - beta * C_ik^t - gamma * H_k^t - delta * B_ik^t

7. Solve assignment:
a_ik^t = assign(U_ik^t)

8. Plan path:
pi_i^t = AStar(p_i^t, g_i*^t)

9. Compute commanded velocity:
v_cmd_i^t = v_des_i^t + v_rep_i^t + v_obs_i^t

10. Compute acceleration:
a_i^t = K_p * (p_ref_i^t - p_i^t) + K_v * (v_cmd_i^t - v_i^t)

11. Update dynamics:
p_i^(t+1), v_i^(t+1), E_i^(t+1)

12. Score anomalies:
S_t(c), Sbar_t(c)

13. If comms lost, battery low, or route blocked:
replan or return


Deterministic implementation constants

dt = 0.1  
v_max = 1.5  
a_max = 2.0  
r_s = 2.5

tau_free = 0.35  
tau_occ = 0.65

d_min = 1.2  
d_o_min = 1.0

alpha = 4.0  
beta = 1.0  
gamma = 2.0  
delta = 3.0

eta1 = 2.5  
eta2 = 1.5  
kappa = 0.8  
kappa_o = 1.0

K_p = 1.6  
K_v = 1.2

lambda1 = 0.45  
lambda2 = 0.30  
lambda3 = 0.25

theta_a = 0.65  
theta_confirm = 0.75  
rho = 0.7


Animation outputs per frame

For each drone i output:
- p_i^t
- pi_i^t
- g_i*^t
- E_i^t
- q_i^t

For the swarm output:
- m_shared^t
- F^t
- confirmed anomalies
- occupied cells
- hazard cells


Mission complete condition

If F^t = empty set and all drones have no anomaly target, mission complete


Exact stack

Occupancy-grid SLAM
-> frontier extraction
-> frontier clustering
-> utility scoring
-> multi-agent assignment
-> A* path planning
-> collision avoidance
-> velocity / acceleration control
-> anomaly confirmation

