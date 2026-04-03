const UNKNOWN = -1;
const FREE = 0;
const BLOCKED = 1;
const HAZARD = 2;

const width = 28;
const height = 16;
const base = { x: 2, y: 2 };

const alpha = 1.2;
const beta = 0.45;
const gamma = 0.7;
const delta = 7.8;
const betaSafe = 0.26;
const rho = 0.7;
const thetaAnomaly = 0.58;
const thetaConfirm = 0.72;

const DRONE_COLORS = ["#7ef9ff", "#3e8bff", "#b08cff", "#7fffc0", "#ff78a5"];

function createGrid(fill) {
  return Array.from({ length: height }, () => Array(width).fill(fill));
}

function cloneGrid(grid) {
  return grid.map((row) => [...row]);
}

function key(x, y) {
  return `${x},${y}`;
}

function point(x, y) {
  return { x, y };
}

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function manhattan(a, b) {
  return Math.abs(a.x - b.x) + Math.abs(a.y - b.y);
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function neighbors(cell) {
  const candidates = [
    point(cell.x + 1, cell.y),
    point(cell.x - 1, cell.y),
    point(cell.x, cell.y + 1),
    point(cell.x, cell.y - 1)
  ];

  return candidates.filter(
    (candidate) =>
      candidate.x >= 0 &&
      candidate.x < width &&
      candidate.y >= 0 &&
      candidate.y < height
  );
}

function worldSpec() {
  const truth = createGrid(FREE);

  [
    [5, 2],
    [5, 3],
    [5, 4],
    [5, 5],
    [10, 6],
    [11, 6],
    [12, 6],
    [13, 6],
    [15, 2],
    [15, 3],
    [15, 4],
    [18, 10],
    [18, 11],
    [19, 11],
    [20, 11],
    [22, 4],
    [22, 5],
    [22, 6]
  ].forEach(([x, y]) => {
    truth[y][x] = BLOCKED;
  });

  [
    [8, 8],
    [9, 8],
    [14, 9],
    [16, 12],
    [23, 9]
  ].forEach(([x, y]) => {
    truth[y][x] = HAZARD;
  });

  const anomalies = [
    {
      id: "A-17",
      kind: "gas_leak",
      location: point(17, 3),
      weights: { vis: 0.22, therm: 0.44, gas: 0.9 }
    },
    {
      id: "A-03",
      kind: "corrosion",
      location: point(3, 9),
      weights: { vis: 0.82, therm: 0.31, gas: 0.14 }
    },
    {
      id: "A-14",
      kind: "standing_water",
      location: point(14, 9),
      weights: { vis: 0.41, therm: 0.58, gas: 0.12 }
    }
  ];

  return { width, height, base, truth, anomalies };
}

function makeDrone(id, yOffset) {
  return {
    id,
    label: `DR-${id.toString().padStart(2, "0")}`,
    color: DRONE_COLORS[id % DRONE_COLORS.length],
    pos: point(base.x, base.y + yOffset),
    velocity: { x: 0, y: 0 },
    battery: 92 - id * 8,
    assignedClusterId: null,
    assignedTarget: null,
    route: [],
    alive: true,
    mode: "explore"
  };
}

function primeKnowledge(sim) {
  sim.drones.forEach((drone) => {
    const observations = sense(sim.world, drone.pos, 2);
    observations.forEach(({ x, y, value }) => {
      sim.sharedMap[y][x] = value;
      sim.explored.add(key(x, y));
    });
  });
}

function sense(world, origin, radius) {
  const results = [];
  for (let y = Math.max(0, origin.y - radius); y <= Math.min(height - 1, origin.y + radius); y += 1) {
    for (let x = Math.max(0, origin.x - radius); x <= Math.min(width - 1, origin.x + radius); x += 1) {
      results.push({ x, y, value: world.truth[y][x] });
    }
  }
  return results;
}

function isFrontier(sharedMap, cell) {
  if (sharedMap[cell.y][cell.x] !== FREE) {
    return false;
  }

  return neighbors(cell).some((neighbor) => sharedMap[neighbor.y][neighbor.x] === UNKNOWN);
}

function findFrontiers(sharedMap) {
  const frontiers = [];
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const cell = point(x, y);
      if (isFrontier(sharedMap, cell)) {
        frontiers.push(cell);
      }
    }
  }
  return frontiers;
}

function clusterFrontiers(frontiers, sharedMap, truth) {
  const frontierKeys = new Set(frontiers.map((cell) => key(cell.x, cell.y)));
  const visited = new Set();
  const clusters = [];

  frontiers.forEach((start) => {
    const startKey = key(start.x, start.y);
    if (visited.has(startKey)) {
      return;
    }

    const queue = [start];
    const cells = [];
    visited.add(startKey);

    while (queue.length) {
      const current = queue.shift();
      cells.push(current);

      neighbors(current).forEach((neighbor) => {
        const neighborKey = key(neighbor.x, neighbor.y);
        if (!frontierKeys.has(neighborKey) || visited.has(neighborKey)) {
          return;
        }

        visited.add(neighborKey);
        queue.push(neighbor);
      });
    }

    const centroid = point(
      Math.round(cells.reduce((sum, cell) => sum + cell.x, 0) / cells.length),
      Math.round(cells.reduce((sum, cell) => sum + cell.y, 0) / cells.length)
    );

    const infoGain = cells.reduce((sum, cell) => {
      const unknownNeighbors = neighbors(cell).filter(
        (neighbor) => sharedMap[neighbor.y][neighbor.x] === UNKNOWN
      ).length;
      return sum + unknownNeighbors;
    }, 0);

    let hazardCost = 0;
    for (let y = Math.max(0, centroid.y - 2); y <= Math.min(height - 1, centroid.y + 2); y += 1) {
      for (let x = Math.max(0, centroid.x - 2); x <= Math.min(width - 1, centroid.x + 2); x += 1) {
        if (truth[y][x] === HAZARD) {
          hazardCost += 1;
        }
      }
    }

    clusters.push({
      id: `CL-${clusters.length + 1}`,
      cells,
      centroid,
      infoGain,
      hazardCost,
      assignedDroneId: null
    });
  });

  return clusters.sort((a, b) => b.infoGain - a.infoGain).slice(0, 8);
}

function astar(sharedMap, start, goal) {
  const open = [start];
  const cameFrom = new Map();
  const gScore = new Map([[key(start.x, start.y), 0]]);
  const fScore = new Map([[key(start.x, start.y), manhattan(start, goal)]]);

  while (open.length) {
    open.sort((a, b) => (fScore.get(key(a.x, a.y)) ?? Infinity) - (fScore.get(key(b.x, b.y)) ?? Infinity));
    const current = open.shift();
    if (current.x === goal.x && current.y === goal.y) {
      return reconstructPath(cameFrom, current);
    }

    neighbors(current).forEach((neighbor) => {
      const cellType = sharedMap[neighbor.y][neighbor.x];
      if (cellType === BLOCKED) {
        return;
      }

      let stepCost = 1;
      if (cellType === UNKNOWN) {
        stepCost = 3;
      } else if (cellType === HAZARD) {
        stepCost = 6;
      }

      const currentKey = key(current.x, current.y);
      const neighborKey = key(neighbor.x, neighbor.y);
      const tentative = (gScore.get(currentKey) ?? Infinity) + stepCost;

      if (tentative >= (gScore.get(neighborKey) ?? Infinity)) {
        return;
      }

      cameFrom.set(neighborKey, current);
      gScore.set(neighborKey, tentative);
      fScore.set(neighborKey, tentative + manhattan(neighbor, goal));

      if (!open.some((candidate) => candidate.x === neighbor.x && candidate.y === neighbor.y)) {
        open.push(neighbor);
      }
    });
  }

  return [];
}

function reconstructPath(cameFrom, current) {
  const path = [current];
  let cursor = cameFrom.get(key(current.x, current.y));

  while (cursor) {
    path.push(cursor);
    cursor = cameFrom.get(key(cursor.x, cursor.y));
  }

  return path.reverse();
}

function pathCost(sharedMap, start, goal) {
  const route = astar(sharedMap, start, goal);
  if (!route.length) {
    return { route, cost: Infinity };
  }

  const cost = route.slice(1).reduce((sum, cell) => {
    const cellType = sharedMap[cell.y][cell.x];
    if (cellType === UNKNOWN) {
      return sum + 3;
    }
    if (cellType === HAZARD) {
      return sum + 6;
    }
    return sum + 1;
  }, 0);

  return { route, cost };
}

function lowBattery(drone) {
  const returnCost = manhattan(drone.pos, base) + 5;
  return drone.battery < returnCost + 8;
}

function assignClusters(sim, clusters) {
  const scoredPairs = [];

  sim.drones.forEach((drone) => {
    if (!drone.alive || lowBattery(drone)) {
      return;
    }

    clusters.forEach((cluster) => {
      const { route, cost } = pathCost(sim.sharedMap, drone.pos, cluster.centroid);
      if (!route.length || !Number.isFinite(cost)) {
        return;
      }

      const batteryPenalty = Math.max(
        0,
        (cost + manhattan(cluster.centroid, base)) / Math.max(drone.battery, 1) - betaSafe
      );

      const utility =
        alpha * cluster.infoGain -
        beta * cost -
        gamma * cluster.hazardCost -
        delta * batteryPenalty;

      scoredPairs.push({
        droneId: drone.id,
        clusterId: cluster.id,
        utility,
        route
      });
    });
  });

  scoredPairs.sort((a, b) => b.utility - a.utility);
  const claimedDrones = new Set();
  const claimedClusters = new Set();

  sim.drones.forEach((drone) => {
    drone.assignedClusterId = null;
    drone.assignedTarget = null;
    drone.mode = lowBattery(drone) ? "return" : "explore";
  });

  scoredPairs.forEach((pair) => {
    if (pair.utility <= 0) {
      return;
    }
    if (claimedDrones.has(pair.droneId) || claimedClusters.has(pair.clusterId)) {
      return;
    }

    const drone = sim.drones.find((candidate) => candidate.id === pair.droneId);
    const cluster = clusters.find((candidate) => candidate.id === pair.clusterId);
    if (!drone || !cluster) {
      return;
    }

    claimedDrones.add(pair.droneId);
    claimedClusters.add(pair.clusterId);
    cluster.assignedDroneId = pair.droneId;
    drone.assignedClusterId = pair.clusterId;
    drone.assignedTarget = { ...cluster.centroid };
    drone.route = pair.route;
  });

  sim.drones.forEach((drone) => {
    if (!drone.alive) {
      return;
    }

    if (drone.mode === "return") {
      drone.assignedTarget = { ...base };
      drone.route = astar(sim.sharedMap, drone.pos, base);
      return;
    }

    if (!drone.assignedTarget) {
      drone.assignedTarget = { ...base };
      drone.mode = "hold";
      drone.route = astar(sim.sharedMap, drone.pos, base);
    }
  });
}

function updateDetections(sim) {
  sim.world.anomalies.forEach((anomaly, anomalyIndex) => {
    const track = sim.anomalyTracks.get(anomaly.id) ?? {
      id: anomaly.id,
      kind: anomaly.kind,
      location: anomaly.location,
      score: 0,
      confidence: 0,
      confirmed: false,
      lastSeenTick: -1
    };

    let bestScore = 0.05 + 0.02 * Math.sin(sim.tick * 0.2 + anomalyIndex);

    sim.drones.forEach((drone, droneIndex) => {
      const d = distance(drone.pos, anomaly.location);
      const proximity = clamp(1 - d / 4.2, 0, 1);
      if (proximity <= 0) {
        return;
      }

      const sVis = anomaly.weights.vis * proximity;
      const sTherm = anomaly.weights.therm * (0.55 + 0.45 * Math.sin(sim.tick * 0.14 + droneIndex));
      const sGas = anomaly.weights.gas * (0.65 + 0.35 * Math.cos(sim.tick * 0.11 + anomalyIndex));
      const score = 0.28 * sVis + 0.34 * sTherm + 0.38 * sGas;
      bestScore = Math.max(bestScore, score);
      if (score >= thetaAnomaly) {
        track.lastSeenTick = sim.tick;
      }
    });

    track.score = rho * track.score + (1 - rho) * bestScore;
    track.confidence = clamp(track.score, 0, 0.99);
    track.confirmed = track.score >= thetaConfirm;
    sim.anomalyTracks.set(anomaly.id, track);
  });
}

function stepDrone(sim, drone) {
  if (!drone.alive) {
    return;
  }

  const observations = sense(sim.world, drone.pos, 2);
  observations.forEach(({ x, y, value }) => {
    sim.sharedMap[y][x] = value;
    sim.explored.add(key(x, y));
  });

  if (!drone.route.length || !drone.assignedTarget) {
    drone.velocity = { x: 0, y: 0 };
    drone.battery = clamp(drone.battery - 0.12, 0, 100);
    return;
  }

  if (drone.route.length === 1) {
    drone.velocity = { x: 0, y: 0 };
    drone.battery = clamp(drone.battery - 0.16, 0, 100);
    return;
  }

  const next = drone.route[1];
  const actualCell = sim.world.truth[next.y][next.x];
  if (actualCell === BLOCKED) {
    sim.sharedMap[next.y][next.x] = BLOCKED;
    drone.route = [];
    drone.velocity = { x: 0, y: 0 };
    return;
  }

  const localRepulsion = sim.drones.reduce(
    (repulsion, other) => {
      if (other.id === drone.id || !other.alive) {
        return repulsion;
      }

      const d = distance(drone.pos, other.pos);
      if (d === 0 || d >= 1.5) {
        return repulsion;
      }

      const scale = (1 / d - 1 / 1.5) * 0.18;
      return {
        x: repulsion.x + (drone.pos.x - other.pos.x) * scale,
        y: repulsion.y + (drone.pos.y - other.pos.y) * scale
      };
    },
    { x: 0, y: 0 }
  );

  const delta = {
    x: next.x - drone.pos.x + localRepulsion.x,
    y: next.y - drone.pos.y + localRepulsion.y
  };

  const magnitude = Math.hypot(delta.x, delta.y) || 1;
  const velocity = {
    x: clamp(delta.x / magnitude, -1, 1),
    y: clamp(delta.y / magnitude, -1, 1)
  };

  drone.velocity = velocity;
  drone.pos = point(next.x, next.y);
  drone.route = drone.route.slice(1);

  const hazardDrain = actualCell === HAZARD ? 0.85 : 0;
  const baseDrain = 0.82 + 0.16 * magnitude;
  drone.battery = clamp(drone.battery - baseDrain - hazardDrain, 0, 100);
  if (drone.battery <= 0) {
    drone.alive = false;
    drone.mode = "offline";
  }
}

function snapshot(sim, clusters) {
  const detections = [...sim.anomalyTracks.values()]
    .filter((track) => track.score >= thetaAnomaly * 0.8)
    .sort((a, b) => b.confidence - a.confidence);

  const frontiers = findFrontiers(sim.sharedMap);
  const exploredCount = sim.explored.size;
  const coverage = exploredCount / (width * height);
  const avgBattery =
    sim.drones.reduce((sum, drone) => sum + drone.battery, 0) / Math.max(sim.drones.length, 1);

  return {
    tick: sim.tick,
    world: {
      width,
      height,
      base,
      truth: sim.world.truth,
      sharedMap: cloneGrid(sim.sharedMap),
      frontiers
    },
    drones: sim.drones.map((drone) => ({
      id: drone.id,
      label: drone.label,
      color: drone.color,
      pos: { ...drone.pos },
      velocity: { ...drone.velocity },
      battery: Number(drone.battery.toFixed(1)),
      assignedClusterId: drone.assignedClusterId,
      assignedTarget: drone.assignedTarget ? { ...drone.assignedTarget } : null,
      alive: drone.alive,
      mode: drone.mode
    })),
    frontierClusters: clusters.map((cluster) => ({
      ...cluster,
      centroid: { ...cluster.centroid },
      cells: cluster.cells.map((cell) => ({ ...cell }))
    })),
    anomalies: detections.map((track) => ({
      ...track,
      location: { ...track.location }
    })),
    stats: {
      coverage: Number((coverage * 100).toFixed(1)),
      avgBattery: Number(avgBattery.toFixed(1)),
      activeClusters: clusters.length,
      confirmedAnomalies: detections.filter((track) => track.confirmed).length,
      activeDrones: sim.drones.filter((drone) => drone.alive).length
    }
  };
}

export function createSwarmSimulation() {
  const sim = {
    tick: 0,
    world: worldSpec(),
    sharedMap: createGrid(UNKNOWN),
    explored: new Set(),
    anomalyTracks: new Map(),
    drones: [makeDrone(1, 0), makeDrone(2, 2), makeDrone(3, 4), makeDrone(4, 6)]
  };

  primeKnowledge(sim);
  const initialClusters = clusterFrontiers(findFrontiers(sim.sharedMap), sim.sharedMap, sim.world.truth);
  assignClusters(sim, initialClusters);
  updateDetections(sim);

  return {
    getState() {
      return snapshot(sim, initialClusters);
    },
    step() {
      sim.tick += 1;

      const clusters = clusterFrontiers(findFrontiers(sim.sharedMap), sim.sharedMap, sim.world.truth);
      assignClusters(sim, clusters);
      sim.drones.forEach((drone) => stepDrone(sim, drone));
      updateDetections(sim);

      const refreshedClusters = clusterFrontiers(findFrontiers(sim.sharedMap), sim.sharedMap, sim.world.truth);
      assignClusters(sim, refreshedClusters);
      return snapshot(sim, refreshedClusters);
    }
  };
}

export const CELL_TYPES = { UNKNOWN, FREE, BLOCKED, HAZARD };
