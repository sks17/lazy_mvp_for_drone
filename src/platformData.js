import replayExample from "../examples/drone_replay_log.json";
import coverageExample from "../examples/coverage_grid.json";

function gridTruthToWorld(truth, base) {
  const blocked = [];
  const hazards = [];

  for (let y = 0; y < truth.length; y += 1) {
    for (let x = 0; x < truth[0].length; x += 1) {
      if (truth[y][x] === 1) {
        blocked.push([x, y]);
      } else if (truth[y][x] === 2) {
        hazards.push([x, y]);
      }
    }
  }

  return {
    width: truth[0]?.length ?? 0,
    height: truth.length,
    blocked,
    hazards,
    base
  };
}

export function estimateCoverage(frame, world) {
  const blocked = new Set((world.blocked ?? []).map(([x, y]) => `${x},${y}`));
  const sensed = new Set(
    (frame.drones ?? []).flatMap((drone) => {
      const cells = [];
      for (let y = drone.position.y - 2; y <= drone.position.y + 2; y += 1) {
        for (let x = drone.position.x - 2; x <= drone.position.x + 2; x += 1) {
          if (x >= 0 && x < world.width && y >= 0 && y < world.height && !blocked.has(`${x},${y}`)) {
            cells.push(`${x},${y}`);
          }
        }
      }
      return cells;
    })
  );

  const traversable = world.width * world.height - blocked.size;
  return Number(((sensed.size / Math.max(1, traversable)) * 100).toFixed(1));
}

export function normalizeReplayLog(raw) {
  const world = {
    width: raw?.world?.width ?? 20,
    height: raw?.world?.height ?? 12,
    blocked: raw?.world?.blocked ?? [],
    hazards: raw?.world?.hazards ?? [],
    base: raw?.world?.base ?? { x: 1, y: 1 }
  };

  const frames = (raw?.frames ?? []).map((frame, index) => ({
    time: frame.time ?? index,
    drones: (frame.drones ?? []).map((drone, droneIndex) => ({
      id: drone.id ?? `drone-${droneIndex + 1}`,
      label: drone.label ?? drone.id ?? `DR-${droneIndex + 1}`,
      color: drone.color ?? ["#71f6ff", "#4f8fff", "#9f7bff", "#6dffc7"][droneIndex % 4],
      position: drone.position ?? drone.pos ?? { x: 0, y: 0 },
      battery: drone.battery ?? 100,
      target: drone.target ?? null,
      status: drone.status ?? "active"
    })),
    anomalies: (frame.anomalies ?? []).map((anomaly, anomalyIndex) => ({
      id: anomaly.id ?? `anomaly-${anomalyIndex + 1}`,
      kind: anomaly.kind ?? "unknown",
      location: anomaly.location ?? { x: 0, y: 0 },
      confidence: anomaly.confidence ?? 0,
      active: anomaly.active ?? true
    })),
    summary: {
      exploredPercent:
        frame.summary?.exploredPercent ??
        frame.summary?.coverage ??
        estimateCoverage(frame, world),
      activeAssignments:
        frame.summary?.activeAssignments ??
        (frame.drones ?? []).filter((drone) => drone.target).length,
      anomalyCount: frame.summary?.anomalyCount ?? (frame.anomalies ?? []).length
    }
  }));

  return {
    metadata: {
      title: raw?.metadata?.title ?? "Uploaded Replay",
      mission: raw?.metadata?.mission ?? "Drone Log Playback",
      durationSeconds: raw?.metadata?.durationSeconds ?? Math.max(frames.length - 1, 0)
    },
    world,
    frames
  };
}

export function simulationSnapshotToReplayFrame(snapshot) {
  return {
    time: snapshot.tick,
    drones: snapshot.drones.map((drone) => ({
      id: `sim-${drone.id}`,
      label: drone.label,
      color: drone.color,
      position: drone.pos,
      battery: drone.battery,
      target: drone.assignedTarget,
      status: drone.mode
    })),
    anomalies: snapshot.anomalies.map((anomaly) => ({
      id: anomaly.id,
      kind: anomaly.kind,
      location: anomaly.location,
      confidence: anomaly.confidence,
      active: true
    })),
    summary: {
      exploredPercent: snapshot.stats.coverage,
      activeAssignments: snapshot.drones.filter((drone) => drone.assignedTarget).length,
      anomalyCount: snapshot.anomalies.length
    }
  };
}

export function simulationHistoryToReplayLog(history) {
  const first = history[0];
  if (!first) {
    return {
      metadata: { title: "Live Simulation", mission: "No frames", durationSeconds: 0 },
      world: { width: 0, height: 0, blocked: [], hazards: [], base: { x: 0, y: 0 } },
      frames: []
    };
  }

  return {
    metadata: {
      title: "Live Simulation",
      mission: "Autonomous Exploration",
      durationSeconds: history.length - 1
    },
    world: gridTruthToWorld(first.world.truth, first.world.base),
    frames: history.map(simulationSnapshotToReplayFrame)
  };
}

const replayDatasetA = normalizeReplayLog(replayExample);

const replayDatasetB = normalizeReplayLog({
  metadata: {
    title: "Port Inspection Sweep",
    mission: "Dockside Infrastructure Pass",
    durationSeconds: 36
  },
  world: {
    width: 24,
    height: 14,
    blocked: [[4, 3], [4, 4], [4, 5], [12, 8], [13, 8], [14, 8], [17, 2], [18, 2], [19, 2]],
    hazards: [[8, 10], [9, 10], [16, 6], [20, 11]],
    base: { x: 2, y: 2 }
  },
  frames: Array.from({ length: 37 }, (_, index) => ({
    time: index,
    drones: [
      {
        id: "dock-01",
        label: "DR-11",
        color: "#71f6ff",
        position: { x: Math.min(2 + index, 18), y: Math.min(2 + Math.floor(index / 7), 7) },
        battery: Math.max(41, 94 - index * 1.1),
        target: { x: 19, y: 7 },
        status: index > 20 ? "survey" : "transit"
      },
      {
        id: "dock-02",
        label: "DR-12",
        color: "#4f8fff",
        position: { x: Math.min(2 + Math.floor(index * 0.7), 15), y: Math.min(4 + Math.floor(index / 4), 12) },
        battery: Math.max(47, 90 - index * 0.9),
        target: { x: 16, y: 11 },
        status: index > 14 ? "mapping" : "transit"
      },
      {
        id: "dock-03",
        label: "DR-13",
        color: "#6dffc7",
        position: { x: Math.min(2 + Math.floor(index * 0.65), 21), y: Math.max(10 - Math.floor(index / 6), 4) },
        battery: Math.max(45, 89 - index * 0.95),
        target: { x: 21, y: 4 },
        status: index > 18 ? "inspection" : "transit"
      }
    ],
    anomalies: [
      {
        id: "dock-an-01",
        kind: "thermal_spike",
        location: { x: 16, y: 6 },
        confidence: Math.min(0.92, Math.max(0, (index - 10) * 0.06)),
        active: index >= 10
      },
      {
        id: "dock-an-02",
        kind: "structural_risk",
        location: { x: 9, y: 10 },
        confidence: Math.min(0.84, Math.max(0, (index - 17) * 0.05)),
        active: index >= 17
      }
    ].filter((item) => item.active),
    summary: {
      exploredPercent: Math.min(94, 12 + index * 1.8),
      activeAssignments: 3,
      anomalyCount: index >= 17 ? 2 : index >= 10 ? 1 : 0
    }
  }))
});

export const REPLAY_DATASETS = [
  {
    id: "replay-refinery",
    name: "Refinery Sector Sweep",
    description: "Four-drone replay with multi-anomaly detection.",
    log: replayDatasetA,
    rawJson: replayExample
  },
  {
    id: "replay-port",
    name: "Port Inspection Sweep",
    description: "Three-drone replay focused on dockside infrastructure.",
    log: replayDatasetB,
    rawJson: replayDatasetB
  }
];

export const JSON_LIBRARY = [
  {
    id: "json-refinery",
    name: "Replay Log: Refinery",
    category: "Replay",
    payload: replayExample
  },
  {
    id: "json-port",
    name: "Replay Log: Port Inspection",
    category: "Replay",
    payload: replayDatasetB
  },
  {
    id: "json-coverage",
    name: "Coverage Heatmap Input",
    category: "Analytics",
    payload: coverageExample
  }
];
