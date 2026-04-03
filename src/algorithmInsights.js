const SENSOR_RADIUS = 2;
const ALPHA = 1.15;
const BETA = 0.42;
const GAMMA = 0.68;
const DELTA = 8.5;
const BATTERY_BUFFER = 0.26;

function key(x, y) {
  return `${x},${y}`;
}

function point(x, y) {
  return { x, y };
}

function manhattan(a, b) {
  return Math.abs(a.x - b.x) + Math.abs(a.y - b.y);
}

function neighbors(cell, world) {
  const candidates = [
    point(cell.x + 1, cell.y),
    point(cell.x - 1, cell.y),
    point(cell.x, cell.y + 1),
    point(cell.x, cell.y - 1)
  ];
  return candidates.filter(
    (candidate) =>
      candidate.x >= 0 &&
      candidate.x < world.width &&
      candidate.y >= 0 &&
      candidate.y < world.height
  );
}

function buildWorldSets(world) {
  return {
    blocked: new Set((world.blocked ?? []).map(([x, y]) => key(x, y))),
    hazards: new Set((world.hazards ?? []).map(([x, y]) => key(x, y)))
  };
}

function inferExplored(log, frameIndex) {
  const explored = new Set();
  const frameCount = Math.min(frameIndex + 1, log.frames.length);

  for (let index = 0; index < frameCount; index += 1) {
    const frame = log.frames[index];
    frame.drones.forEach((drone) => {
      for (let y = drone.position.y - SENSOR_RADIUS; y <= drone.position.y + SENSOR_RADIUS; y += 1) {
        for (let x = drone.position.x - SENSOR_RADIUS; x <= drone.position.x + SENSOR_RADIUS; x += 1) {
          if (x >= 0 && x < log.world.width && y >= 0 && y < log.world.height) {
            explored.add(key(x, y));
          }
        }
      }
    });
  }

  return explored;
}

function buildGridState(log, explored) {
  const { blocked, hazards } = buildWorldSets(log.world);
  const rows = [];

  for (let y = 0; y < log.world.height; y += 1) {
    const row = [];
    for (let x = 0; x < log.world.width; x += 1) {
      const cellKey = key(x, y);
      if (blocked.has(cellKey)) {
        row.push("blocked");
      } else if (hazards.has(cellKey)) {
        row.push(explored.has(cellKey) ? "hazard" : "unknown");
      } else if (explored.has(cellKey)) {
        row.push("free");
      } else {
        row.push("unknown");
      }
    }
    rows.push(row);
  }

  return rows;
}

function frontierCells(grid, world) {
  const frontiers = [];
  for (let y = 0; y < world.height; y += 1) {
    for (let x = 0; x < world.width; x += 1) {
      if (grid[y][x] !== "free") {
        continue;
      }
      const cell = point(x, y);
      if (neighbors(cell, world).some((neighbor) => grid[neighbor.y][neighbor.x] === "unknown")) {
        frontiers.push(cell);
      }
    }
  }
  return frontiers;
}

function clusterFrontiers(frontiers, grid, world) {
  const frontierLookup = new Set(frontiers.map((cell) => key(cell.x, cell.y)));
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

      neighbors(current, world).forEach((neighbor) => {
        const neighborKey = key(neighbor.x, neighbor.y);
        if (frontierLookup.has(neighborKey) && !visited.has(neighborKey)) {
          visited.add(neighborKey);
          queue.push(neighbor);
        }
      });
    }

    const centroid = point(
      Math.round(cells.reduce((sum, cell) => sum + cell.x, 0) / cells.length),
      Math.round(cells.reduce((sum, cell) => sum + cell.y, 0) / cells.length)
    );
    const infoGain = cells.reduce(
      (sum, cell) =>
        sum +
        neighbors(cell, world).filter((neighbor) => grid[neighbor.y][neighbor.x] === "unknown").length,
      0
    );

    const hazardPenalty = cells.reduce((sum, cell) => {
      const localHazards = neighbors(cell, world).filter((neighbor) => grid[neighbor.y][neighbor.x] === "hazard");
      return sum + localHazards.length;
    }, 0);

    clusters.push({
      id: `C${clusters.length + 1}`,
      cells,
      centroid,
      infoGain,
      hazardPenalty
    });
  });

  return clusters.sort((a, b) => b.infoGain - a.infoGain).slice(0, 6);
}

function astar(grid, world, start, goal) {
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

    neighbors(current, world).forEach((neighbor) => {
      const cell = grid[neighbor.y][neighbor.x];
      if (cell === "blocked") {
        return;
      }

      let stepCost = 1;
      if (cell === "unknown") {
        stepCost = 3;
      } else if (cell === "hazard") {
        stepCost = 5;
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

function routeCost(grid, path) {
  return path.slice(1).reduce((sum, cell) => {
    const value = grid[cell.y][cell.x];
    if (value === "unknown") {
      return sum + 3;
    }
    if (value === "hazard") {
      return sum + 5;
    }
    return sum + 1;
  }, 0);
}

function scoreUtilities(frame, clusters, grid, world) {
  const scoreRows = [];

  frame.drones.forEach((drone) => {
    clusters.forEach((cluster) => {
      const path = astar(grid, world, drone.position, cluster.centroid);
      if (!path.length) {
        return;
      }

      const cost = routeCost(grid, path);
      const returnCost = manhattan(cluster.centroid, world.base);
      const batteryPenalty = Math.max(0, (cost + returnCost) / Math.max(drone.battery, 1) - BATTERY_BUFFER);
      const utility =
        ALPHA * cluster.infoGain -
        BETA * cost -
        GAMMA * cluster.hazardPenalty -
        DELTA * batteryPenalty;

      scoreRows.push({
        droneId: drone.id,
        clusterId: cluster.id,
        droneLabel: drone.label,
        clusterCentroid: cluster.centroid,
        utility: Number(utility.toFixed(1)),
        infoGain: cluster.infoGain,
        path,
        cost
      });
    });
  });

  return scoreRows.sort((a, b) => b.utility - a.utility);
}

function assign(scoreRows) {
  const claimedDrones = new Set();
  const claimedClusters = new Set();
  const assignments = [];

  scoreRows.forEach((row) => {
    if (row.utility <= 0) {
      return;
    }
    if (claimedDrones.has(row.droneId) || claimedClusters.has(row.clusterId)) {
      return;
    }
    claimedDrones.add(row.droneId);
    claimedClusters.add(row.clusterId);
    assignments.push(row);
  });

  return assignments;
}

function metric(label, value, accent = "neutral") {
  return { label, value, accent };
}

function stageCopy(stageId, context) {
  const { frontiers, clusters, assignments, topUtility, frame } = context;
  const anomalyConfidence = frame.anomalies.length
    ? `${Math.round(frame.anomalies[0].confidence * 100)}%`
    : "0%";

  switch (stageId) {
    case "frontier":
      return {
        summary:
          `The system marks ${frontiers.length} frontier cells where known safe space touches the unknown, so every move pushes discovery instead of wandering.`,
        investor:
          "This matters because the swarm is not just flying more. It is spending time exactly where new information is most valuable, which means faster inspection cycles with the same hardware."
      };
    case "clustering":
      return {
        summary:
          `Those frontier cells collapse into ${clusters.length} opportunity zones, so operators see strategic areas rather than raw map noise.`,
        investor:
          "Clustering is impressive because it turns thousands of low-level sensor readings into a shortlist of actionable zones. That is the difference between raw telemetry and a product executives can trust."
      };
    case "utility":
      return {
        summary:
          `Each zone gets an upside-versus-cost score. Right now the best utility is ${topUtility}, balancing information gain, travel time, hazard exposure, and battery margin.`,
        investor:
          "This is where autonomy becomes capital efficient. The system automatically prioritizes the next best dollar of mission value instead of asking a human to micromanage every route."
      };
    case "assignment":
      return {
        summary:
          `${assignments.length} drones are assigned to distinct zones, preventing duplicate effort while keeping the fleet spread out.`,
        investor:
          "Investors care about throughput. Assignment logic means more area covered per mission and fewer redundant sorties, which directly improves utilization and operating economics."
      };
    case "path":
    default:
      return {
        summary:
          `Each assigned drone gets a collision-aware path that avoids blocked cells, discounts hazard-heavy routes, and preserves battery for safe return. Lead anomaly confidence is ${anomalyConfidence}.`,
        investor:
          "The impressive part here is reliability. The system is not only finding opportunities; it is converting them into executable, lower-risk routes that can scale beyond a single pilot."
      };
  }
}

export function buildAlgorithmStory(log, frameIndex) {
  const frame = log.frames[frameIndex] ?? log.frames[0];
  const explored = inferExplored(log, frameIndex);
  const grid = buildGridState(log, explored);
  const frontiers = frontierCells(grid, log.world);
  const clusters = clusterFrontiers(frontiers, grid, log.world);
  const scoreRows = scoreUtilities(frame, clusters, grid, log.world);
  const assignments = assign(scoreRows);
  const assignmentLookup = new Map(assignments.map((row) => [row.droneId, row]));
  const topUtility = scoreRows[0]?.utility ?? 0;
  const context = { frame, frontiers, clusters, assignments, topUtility };

  const stages = [
    {
      id: "frontier",
      title: "Frontier Extraction",
      metrics: [
        metric("Frontier Cells", frontiers.length, "cyan"),
        metric("Explored Space", `${Math.round(frame.summary.exploredPercent)}%`, "green")
      ],
      ...stageCopy("frontier", context)
    },
    {
      id: "clustering",
      title: "Clustering",
      metrics: [
        metric("Opportunity Zones", clusters.length, "violet"),
        metric("Best Zone Gain", clusters[0]?.infoGain ?? 0, "cyan")
      ],
      ...stageCopy("clustering", context)
    },
    {
      id: "utility",
      title: "Utility Scoring",
      metrics: [
        metric("Top Utility", topUtility, "orange"),
        metric("Scored Pairings", scoreRows.length, "violet")
      ],
      ...stageCopy("utility", context)
    },
    {
      id: "assignment",
      title: "Assignment",
      metrics: [
        metric("Assigned Drones", assignments.length, "green"),
        metric("Avoided Overlap", Math.max(frame.drones.length - assignments.length, 0), "cyan")
      ],
      ...stageCopy("assignment", context)
    },
    {
      id: "path",
      title: "Path Planning",
      metrics: [
        metric("Active Paths", assignments.length, "orange"),
        metric("Avg Path Cost", assignments.length ? Math.round(assignments.reduce((sum, row) => sum + row.cost, 0) / assignments.length) : 0, "green")
      ],
      ...stageCopy("path", context)
    }
  ];

  return {
    grid,
    explored,
    frontiers,
    clusters,
    scoreRows: scoreRows.slice(0, 6),
    assignments,
    paths: assignments.map((row) => ({
      droneId: row.droneId,
      clusterId: row.clusterId,
      points: row.path
    })),
    assignmentLookup,
    stages
  };
}
