import { useEffect, useMemo, useRef, useState, startTransition } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Html, Line, OrbitControls, PerspectiveCamera, Stars } from "@react-three/drei";
import * as THREE from "three";
import { buildAlgorithmStory } from "./algorithmInsights";
import { createSwarmSimulation } from "./simulation/swarm";
import {
  JSON_LIBRARY,
  REPLAY_DATASETS,
  normalizeReplayLog,
  simulationHistoryToReplayLog
} from "./platformData";

const CAMERA_MODES = [
  { id: "command", label: "Command" },
  { id: "topdown", label: "Top Down" },
  { id: "escort", label: "Escort" }
];

const SPEED_OPTIONS = [0.25, 0.5, 1, 1.5, 2, 4];
const STAGE_COLORS = ["#6ef3ff", "#9b84ff", "#ffd16a", "#78ffbf", "#ff936b", "#6ec6ff"];

const SAMPLE_LOG = {
  metadata: {
    title: "Refinery Sector Sweep",
    mission: "North Quadrant Replay",
    durationSeconds: 48
  },
  world: {
    width: 28,
    height: 16,
    blocked: [
      [5, 2], [5, 3], [5, 4], [5, 5],
      [10, 6], [11, 6], [12, 6], [13, 6],
      [15, 2], [15, 3], [15, 4],
      [18, 10], [18, 11], [19, 11], [20, 11],
      [22, 4], [22, 5], [22, 6]
    ],
    hazards: [
      [8, 8], [9, 8], [14, 9], [16, 12], [23, 9]
    ],
    base: { x: 2, y: 2 }
  },
  frames: Array.from({ length: 49 }, (_, index) => {
    const t = index;
    const droneA = { x: Math.min(2 + t, 17), y: 2 + Math.floor(t / 7) };
    const droneB = { x: Math.min(2 + Math.floor(t * 0.7), 14), y: Math.min(4 + Math.floor(t / 3), 12) };
    const droneC = { x: Math.min(2 + Math.floor(t * 0.55), 22), y: Math.max(8 - Math.floor(t / 6), 3) };
    const droneD = { x: Math.min(2 + Math.floor(t * 0.5), 24), y: Math.min(10 + Math.floor(t / 8), 13) };
    return {
      time: index,
      drones: [
        {
          id: "dr-01",
          label: "DR-01",
          color: "#71f6ff",
          position: droneA,
          battery: Math.max(34, 96 - index * 1.15),
          target: { x: 18, y: 8 },
          status: index > 38 ? "survey" : "transit"
        },
        {
          id: "dr-02",
          label: "DR-02",
          color: "#4f8fff",
          position: droneB,
          battery: Math.max(42, 92 - index * 0.95),
          target: { x: 15, y: 13 },
          status: index > 24 ? "mapping" : "transit"
        },
        {
          id: "dr-03",
          label: "DR-03",
          color: "#9f7bff",
          position: droneC,
          battery: Math.max(40, 88 - index * 1.05),
          target: { x: 23, y: 3 },
          status: index > 18 ? "anomaly-watch" : "transit"
        },
        {
          id: "dr-04",
          label: "DR-04",
          color: "#6dffc7",
          position: droneD,
          battery: Math.max(46, 90 - index * 0.82),
          target: { x: 24, y: 13 },
          status: index > 28 ? "relay" : "transit"
        }
      ],
      anomalies: [
        {
          id: "an-17",
          kind: "gas_leak",
          location: { x: 17, y: 3 },
          confidence: Math.min(0.97, Math.max(0, (index - 18) * 0.06)),
          active: index >= 18
        },
        {
          id: "an-14",
          kind: "standing_water",
          location: { x: 14, y: 9 },
          confidence: Math.min(0.91, Math.max(0, (index - 12) * 0.045)),
          active: index >= 12
        },
        {
          id: "an-03",
          kind: "corrosion",
          location: { x: 3, y: 9 },
          confidence: Math.min(0.86, Math.max(0, (index - 25) * 0.052)),
          active: index >= 25
        }
      ].filter((anomaly) => anomaly.active),
      summary: {
        exploredPercent: Math.min(98, 14 + index * 1.55),
        activeAssignments: 4,
        anomalyCount: index >= 25 ? 3 : index >= 18 ? 2 : index >= 12 ? 1 : 0
      }
    };
  })
};

function gridToWorld(x, y, world) {
  return [x - world.width / 2 + 0.5, 0, y - world.height / 2 + 0.5];
}

function normalizeLog(raw) {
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
      anomalyCount:
        frame.summary?.anomalyCount ?? (frame.anomalies ?? []).length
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

function estimateCoverage(frame, world) {
  const blocked = new Set((world.blocked ?? []).map(([x, y]) => `${x},${y}`));
  const sensed = new Set((frame.drones ?? []).flatMap((drone) => {
    const cells = [];
    for (let y = drone.position.y - 2; y <= drone.position.y + 2; y += 1) {
      for (let x = drone.position.x - 2; x <= drone.position.x + 2; x += 1) {
        if (x >= 0 && x < world.width && y >= 0 && y < world.height && !blocked.has(`${x},${y}`)) {
          cells.push(`${x},${y}`);
        }
      }
    }
    return cells;
  }));
  const traversable = world.width * world.height - blocked.size;
  return Number(((sensed.size / Math.max(1, traversable)) * 100).toFixed(1));
}

function loadJsonFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        resolve(JSON.parse(String(reader.result)));
      } catch (error) {
        reject(error);
      }
    };
    reader.onerror = reject;
    reader.readAsText(file);
  });
}

function WorldGrid({ world }) {
  const blocked = new Set(world.blocked.map(([x, y]) => `${x},${y}`));
  const hazards = new Set(world.hazards.map(([x, y]) => `${x},${y}`));
  const cells = [];

  for (let y = 0; y < world.height; y += 1) {
    for (let x = 0; x < world.width; x += 1) {
      const [wx, , wz] = gridToWorld(x, y, world);
      const cellKey = `${x},${y}`;
      const isBlocked = blocked.has(cellKey);
      const isHazard = hazards.has(cellKey);
      cells.push(
        <mesh key={cellKey} position={[wx, isBlocked ? 0.18 : 0, wz]} rotation-x={-Math.PI / 2} receiveShadow>
          <planeGeometry args={[0.94, 0.94]} />
          <meshStandardMaterial
            color={isBlocked ? "#2a1620" : isHazard ? "#34250d" : "#091829"}
            emissive={isBlocked ? "#ff5a79" : isHazard ? "#ffb24f" : "#0e3858"}
            emissiveIntensity={isBlocked ? 0.5 : isHazard ? 0.35 : 0.22}
            metalness={0.48}
            roughness={0.62}
          />
        </mesh>
      );
    }
  }

  const [bx, , bz] = gridToWorld(world.base.x, world.base.y, world);

  return (
    <group>
      <mesh rotation-x={-Math.PI / 2} receiveShadow position={[0, -0.02, 0]}>
        <planeGeometry args={[world.width + 2.5, world.height + 2.5]} />
        <meshStandardMaterial color="#03111d" metalness={0.55} roughness={0.85} />
      </mesh>
      <gridHelper args={[world.width + 2, world.width + 2, "#164b67", "#0a2232"]} position={[0, -0.01, 0]} />
      {cells}
      <mesh position={[bx, 0.12, bz]}>
        <cylinderGeometry args={[0.38, 0.52, 0.24, 6]} />
        <meshStandardMaterial color="#6effd8" emissive="#6effd8" emissiveIntensity={1.15} />
      </mesh>
      <Html position={[bx, 0.72, bz]} center distanceFactor={12}>
        <div className="hud-label base">
          <span>BASE</span>
        </div>
      </Html>
    </group>
  );
}

function DroneNode({ drone, world, selected, onSelect }) {
  const groupRef = useRef(null);
  const ringRef = useRef(null);

  useFrame((state) => {
    if (!groupRef.current || !ringRef.current) {
      return;
    }

    const [x, , z] = gridToWorld(drone.position.x, drone.position.y, world);
    const hover = 0.66 + 0.14 * Math.sin(state.clock.elapsedTime * 2.9 + drone.label.length);
    groupRef.current.position.lerp(new THREE.Vector3(x, hover, z), 0.18);
    ringRef.current.scale.setScalar(selected ? 1.18 : 0.95 + 0.12 * Math.sin(state.clock.elapsedTime * 5.5));
  });

  return (
    <group ref={groupRef} onClick={() => onSelect(drone.id)}>
      <mesh castShadow>
        <sphereGeometry args={[selected ? 0.26 : 0.22, 32, 32]} />
        <meshStandardMaterial
          color={drone.color}
          emissive={drone.color}
          emissiveIntensity={selected ? 2.8 : 2.15}
          metalness={0.58}
          roughness={0.16}
        />
      </mesh>
      <mesh ref={ringRef} rotation-x={-Math.PI / 2} position={[0, -0.28, 0]}>
        <ringGeometry args={[0.32, 0.45, 40]} />
        <meshBasicMaterial color={drone.color} transparent opacity={selected ? 0.85 : 0.5} />
      </mesh>
      <Html distanceFactor={10} position={[0, 0.64, 0]} center>
        <div className={`hud-label ${selected ? "selected" : ""}`}>
          <span>{drone.label}</span>
          <strong>{Math.round(drone.battery)}%</strong>
        </div>
      </Html>
    </group>
  );
}

function TargetLinks({ drones, world }) {
  return drones.filter((drone) => drone.target).map((drone) => {
    const [x1, , z1] = gridToWorld(drone.position.x, drone.position.y, world);
    const [x2, , z2] = gridToWorld(drone.target.x, drone.target.y, world);
    return (
      <Line
        key={drone.id}
        points={[[x1, 0.66, z1], [x2, 0.2, z2]]}
        color={drone.color}
        dashed
        dashScale={6}
        dashSize={0.35}
        gapSize={0.18}
        transparent
        opacity={0.76}
        linewidth={1.5}
      />
    );
  });
}

function TargetPins({ drones, world }) {
  return drones.filter((drone) => drone.target).map((drone) => {
    const [x, , z] = gridToWorld(drone.target.x, drone.target.y, world);
    return (
      <group key={`target-${drone.id}`} position={[x, 0.14, z]}>
        <mesh>
          <cylinderGeometry args={[0.12, 0.12, 0.26, 18]} />
          <meshStandardMaterial color={drone.color} emissive={drone.color} emissiveIntensity={1.4} />
        </mesh>
      </group>
    );
  });
}

function AnomalyMarker({ anomaly, world }) {
  const ref = useRef(null);
  const [x, , z] = gridToWorld(anomaly.location.x, anomaly.location.y, world);

  useFrame((state) => {
    if (!ref.current) {
      return;
    }
    ref.current.position.y = 0.34 + 0.09 * Math.sin(state.clock.elapsedTime * 4 + anomaly.confidence * 9);
  });

  return (
    <group position={[x, 0.2, z]}>
      <mesh ref={ref}>
        <octahedronGeometry args={[0.18, 0]} />
        <meshStandardMaterial
          color={anomaly.confidence >= 0.8 ? "#ff7f63" : "#ffd268"}
          emissive={anomaly.confidence >= 0.8 ? "#ff5c5c" : "#ffbf56"}
          emissiveIntensity={2.4}
        />
      </mesh>
      <Html distanceFactor={11} position={[0, 0.74, 0]} center>
        <div className="hud-label anomaly">
          <span>{anomaly.kind.replaceAll("_", " ")}</span>
          <strong>{Math.round(anomaly.confidence * 100)}%</strong>
        </div>
      </Html>
    </group>
  );
}

function CameraRig({ mode, selectedDrone, world }) {
  const { camera } = useThree();

  useFrame(() => {
    let targetPosition = new THREE.Vector3(11, 15, 18);
    let lookAt = new THREE.Vector3(0, 0, 0);

    if (mode === "topdown") {
      targetPosition = new THREE.Vector3(0, 26, 0.01);
    } else if (mode === "escort" && selectedDrone) {
      const [x, , z] = gridToWorld(selectedDrone.position.x, selectedDrone.position.y, world);
      targetPosition = new THREE.Vector3(x + 3.6, 4.8, z + 4.8);
      lookAt = new THREE.Vector3(x, 0.6, z);
    }

    camera.position.lerp(targetPosition, 0.08);
    camera.lookAt(lookAt);
  });

  return null;
}

function ReplayScene({ log, frame, cameraMode, selectedDroneId, onSelectDrone }) {
  const selectedDrone = frame.drones.find((drone) => drone.id === selectedDroneId) ?? frame.drones[0] ?? null;

  return (
    <>
      <color attach="background" args={["#030711"]} />
      <fog attach="fog" args={["#030711", 14, 38]} />
      <PerspectiveCamera makeDefault position={[11, 15, 18]} fov={42} />
      <CameraRig mode={cameraMode} selectedDrone={selectedDrone} world={log.world} />
      <ambientLight intensity={0.46} color="#8cb4ff" />
      <hemisphereLight intensity={0.44} color="#5d92ff" groundColor="#040a14" />
      <pointLight position={[9, 16, 7]} intensity={68} color="#47b8ff" />
      <pointLight position={[-10, 8, -8]} intensity={30} color="#54ffd0" />
      <Stars radius={52} depth={22} count={2800} factor={2.7} saturation={0} speed={0.35} />
      <WorldGrid world={log.world} />
      <TargetLinks drones={frame.drones} world={log.world} />
      <TargetPins drones={frame.drones} world={log.world} />
      {frame.anomalies.map((anomaly) => (
        <AnomalyMarker key={anomaly.id} anomaly={anomaly} world={log.world} />
      ))}
      {frame.drones.map((drone) => (
        <DroneNode
          key={drone.id}
          drone={drone}
          world={log.world}
          selected={drone.id === selectedDrone?.id}
          onSelect={onSelectDrone}
        />
      ))}
      <OrbitControls enablePan={false} minDistance={12} maxDistance={36} maxPolarAngle={Math.PI / 2.1} />
    </>
  );
}

function StatCard({ label, value, accent }) {
  return (
    <div className="hud-stat">
      <span>{label}</span>
      <strong style={{ color: accent }}>{value}</strong>
    </div>
  );
}

function BatteryBar({ value }) {
  return (
    <div className="battery-bar">
      <div className="battery-fill" style={{ width: `${value}%` }} />
    </div>
  );
}

function AlgorithmMetric({ metric }) {
  const accentMap = {
    cyan: "#74efff",
    green: "#74ffca",
    violet: "#a391ff",
    orange: "#ffb36e",
    neutral: "#dcecff"
  };

  return (
    <div className="metric-pill">
      <span>{metric.label}</span>
      <strong style={{ color: accentMap[metric.accent] ?? accentMap.neutral }}>{metric.value}</strong>
    </div>
  );
}

function AlgorithmGrid({ log, frame, story, activeStageId, onSelectStage }) {
  const cellSize = 18;
  const width = log.world.width * cellSize;
  const height = log.world.height * cellSize;
  const stageIndex = story.stages.findIndex((stage) => stage.id === activeStageId);
  const stage = story.stages[stageIndex] ?? story.stages[0];

  return (
    <div className="algorithm-shell">
      <div className="algorithm-stage-tabs">
        {story.stages.map((item, index) => (
          <button
            key={item.id}
            className={`stage-tab ${item.id === activeStageId ? "active" : ""}`}
            onClick={() => onSelectStage(item.id)}
          >
            <i style={{ background: STAGE_COLORS[index] }} />
            {item.title}
          </button>
        ))}
      </div>

      <div className="algorithm-frame">
        <svg className="algorithm-grid" viewBox={`0 0 ${width} ${height}`}>
          {story.grid.flatMap((row, y) =>
            row.map((value, x) => {
              const isFrontier = story.frontiers.some((cell) => cell.x === x && cell.y === y);
              let fill = "#06111d";
              if (value === "blocked") {
                fill = "#311823";
              } else if (value === "hazard") {
                fill = "#4e3412";
              } else if (value === "free") {
                fill = "#11375a";
              }
              if (activeStageId === "frontier" && isFrontier) {
                fill = "#63eeff";
              }
              return (
                <rect
                  key={`${x}-${y}`}
                  x={x * cellSize}
                  y={y * cellSize}
                  width={cellSize - 1}
                  height={cellSize - 1}
                  className={`algo-cell stage-${activeStageId}`}
                  fill={fill}
                />
              );
            })
          )}

          {activeStageId !== "frontier" && story.clusters.map((cluster, index) => {
            const color = STAGE_COLORS[index % STAGE_COLORS.length];
            return (
              <g key={cluster.id} opacity={activeStageId === "utility" || activeStageId === "assignment" || activeStageId === "path" ? 0.45 : 0.9}>
                {cluster.cells.map((cell) => (
                  <rect
                    key={`${cluster.id}-${cell.x}-${cell.y}`}
                    x={cell.x * cellSize}
                    y={cell.y * cellSize}
                    width={cellSize - 1}
                    height={cellSize - 1}
                    fill={color}
                    fillOpacity={0.68}
                  />
                ))}
                <circle
                  cx={cluster.centroid.x * cellSize + cellSize / 2}
                  cy={cluster.centroid.y * cellSize + cellSize / 2}
                  r={cellSize / 3}
                  fill="#f4fbff"
                  stroke={color}
                  strokeWidth="2"
                />
              </g>
            );
          })}

          {activeStageId === "utility" && story.scoreRows.map((row, index) => {
            const drone = frame.drones.find((item) => item.id === row.droneId);
            if (!drone) {
              return null;
            }
            const color = STAGE_COLORS[index % STAGE_COLORS.length];
            return (
              <g key={`${row.droneId}-${row.clusterId}`}>
                <line
                  x1={drone.position.x * cellSize + cellSize / 2}
                  y1={drone.position.y * cellSize + cellSize / 2}
                  x2={row.clusterCentroid.x * cellSize + cellSize / 2}
                  y2={row.clusterCentroid.y * cellSize + cellSize / 2}
                  stroke={color}
                  strokeWidth="2"
                  strokeDasharray="6 5"
                  opacity="0.66"
                />
                <text
                  x={row.clusterCentroid.x * cellSize + 4}
                  y={row.clusterCentroid.y * cellSize - 2}
                  fill={color}
                  fontSize="9"
                  fontWeight="700"
                >
                  {row.utility}
                </text>
              </g>
            );
          })}

          {(activeStageId === "assignment" || activeStageId === "path") && story.assignments.map((row) => {
            const drone = frame.drones.find((item) => item.id === row.droneId);
            if (!drone) {
              return null;
            }
            const color = drone.color;
            return (
              <line
                key={`${row.droneId}-${row.clusterId}`}
                x1={drone.position.x * cellSize + cellSize / 2}
                y1={drone.position.y * cellSize + cellSize / 2}
                x2={row.clusterCentroid.x * cellSize + cellSize / 2}
                y2={row.clusterCentroid.y * cellSize + cellSize / 2}
                stroke={color}
                strokeWidth="3"
                strokeDasharray={activeStageId === "assignment" ? "8 6" : "0"}
                opacity="0.85"
              />
            );
          })}

          {activeStageId === "path" && story.paths.map((path, index) => {
            const drone = frame.drones.find((item) => item.id === path.droneId);
            if (!drone) {
              return null;
            }
            const points = path.points
              .map((cell) => `${cell.x * cellSize + cellSize / 2},${cell.y * cellSize + cellSize / 2}`)
              .join(" ");
            return (
              <polyline
                key={`path-${path.droneId}-${index}`}
                points={points}
                fill="none"
                stroke={drone.color}
                strokeWidth="4"
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            );
          })}

          {frame.drones.map((drone) => (
            <g key={drone.id}>
              <circle
                cx={drone.position.x * cellSize + cellSize / 2}
                cy={drone.position.y * cellSize + cellSize / 2}
                r={cellSize / 2.8}
                fill={drone.color}
              />
              <text
                x={drone.position.x * cellSize + cellSize / 2}
                y={drone.position.y * cellSize + cellSize / 2 + 3}
                textAnchor="middle"
                fill="#03121d"
                fontSize="8"
                fontWeight="700"
              >
                {drone.label.slice(-2)}
              </text>
            </g>
          ))}
        </svg>
      </div>

      <div className="algorithm-copy">
        <div>
          <span className="section-kicker">Step {stageIndex + 1}</span>
          <h3>{stage.title}</h3>
          <p>{stage.summary}</p>
        </div>
        <div className="metric-pill-row">
          {stage.metrics.map((metric) => (
            <AlgorithmMetric key={metric.label} metric={metric} />
          ))}
        </div>
      </div>
    </div>
  );
}

function ModeTabs({ mode, onChange }) {
  return (
    <div className="mode-tabs">
      <button className={`mode-tab ${mode === "simulate" ? "active" : ""}`} onClick={() => onChange("simulate")}>
        Live Simulation
      </button>
      <button className={`mode-tab ${mode === "replay" ? "active" : ""}`} onClick={() => onChange("replay")}>
        Replay Review
      </button>
    </div>
  );
}

function SceneHud({ mode, frame, activeStage, algorithmStory, selectedDrone, playbackLabel }) {
  const topAssignment = algorithmStory.assignments[0];
  const liveLine =
    mode === "simulate"
      ? "The live mission is exploring unknown space, grouping the most informative edge cells, and sending each drone toward a different high-value zone."
      : "This replay reconstructs how the mission evolved over time, so you can inspect exactly when coverage accelerated, when anomalies appeared, and why each drone moved.";

  const figureLine = selectedDrone
    ? `${selectedDrone.label} is ${selectedDrone.status} at (${selectedDrone.position.x}, ${selectedDrone.position.y}) with ${Math.round(selectedDrone.battery)}% battery remaining.`
    : "No drone is currently selected.";

  const assignmentLine = topAssignment
    ? `${topAssignment.droneLabel} currently has the strongest next move, because its assigned zone promises the best information gain for the travel cost and battery used.`
    : "No assignment has been made yet because the system is still collecting enough information to prioritize the map.";

  return (
    <div className="scene-hud">
      <div className="scene-hud-card primary">
        <span className="section-kicker">{mode === "simulate" ? "Simulation HUD" : "Replay HUD"}</span>
        <strong>{playbackLabel}</strong>
        <p>{liveLine}</p>
      </div>
      <div className="scene-hud-grid">
        <div className="scene-hud-card">
          <span className="section-kicker">Coverage Figure</span>
          <p>
            <strong>{frame.summary.exploredPercent}% mapped</strong> means this share of the traversable site is already known well enough to plan through with confidence.
          </p>
        </div>
        <div className="scene-hud-card">
          <span className="section-kicker">Assignment Figure</span>
          <p>{assignmentLine}</p>
        </div>
        <div className="scene-hud-card">
          <span className="section-kicker">Drone Figure</span>
          <p>{figureLine}</p>
        </div>
        <div className="scene-hud-card">
          <span className="section-kicker">Decision Step</span>
          <p>
            <strong>{activeStage.title}:</strong> {activeStage.summary}
          </p>
        </div>
      </div>
    </div>
  );
}

function JsonBrowser({ options, selectedId, onChange, payload }) {
  return (
    <div className="glass-card json-browser insight-card">
      <div className="card-title">
        <span className="section-kicker">JSON Browser</span>
        <h3>Readable Source Data</h3>
      </div>
      <label className="json-picker">
        <span className="picker-label">Dataset</span>
        <select value={selectedId} onChange={(event) => onChange(event.target.value)}>
          {options.map((option) => (
            <option key={option.id} value={option.id}>
              {option.category} | {option.name}
            </option>
          ))}
        </select>
      </label>
      <pre className="json-preview">{JSON.stringify(payload, null, 2)}</pre>
    </div>
  );
}

export default function App() {
  const simulatorRef = useRef(null);
  const playbackAccumulator = useRef(0);
  const [mode, setMode] = useState("simulate");
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [cameraMode, setCameraMode] = useState("command");
  const [activeStageId, setActiveStageId] = useState("frontier");
  const [error, setError] = useState("");
  const [selectedDroneId, setSelectedDroneId] = useState(null);
  const [replayFrameIndex, setReplayFrameIndex] = useState(0);
  const [replayDatasetId, setReplayDatasetId] = useState(REPLAY_DATASETS[0].id);
  const [uploadedReplay, setUploadedReplay] = useState(null);
  const [uploadedReplayRaw, setUploadedReplayRaw] = useState(null);
  const [selectedJsonId, setSelectedJsonId] = useState("active-simulation");
  const [simulationHistory, setSimulationHistory] = useState(() => {
    simulatorRef.current = createSwarmSimulation();
    return [simulatorRef.current.getState()];
  });

  const selectedReplayDataset = REPLAY_DATASETS.find((item) => item.id === replayDatasetId) ?? REPLAY_DATASETS[0];
  const replayLog = uploadedReplay ?? selectedReplayDataset.log;
  const replayRaw = uploadedReplayRaw ?? selectedReplayDataset.rawJson;
  const simulationLog = useMemo(() => simulationHistoryToReplayLog(simulationHistory), [simulationHistory]);
  const currentLog = mode === "simulate" ? simulationLog : replayLog;
  const currentFrameIndex = mode === "simulate" ? Math.max(simulationLog.frames.length - 1, 0) : replayFrameIndex;
  const frame = currentLog.frames[currentFrameIndex] ?? currentLog.frames[0];

  useEffect(() => {
    setSelectedDroneId(frame?.drones?.[0]?.id ?? null);
  }, [mode, replayDatasetId, uploadedReplay, simulationHistory.length, frame?.drones]);

  useEffect(() => {
    if (!playing) {
      return undefined;
    }

    if (mode === "simulate") {
      const timer = window.setInterval(() => {
        startTransition(() => {
          setSimulationHistory((history) => {
            const next = simulatorRef.current.step();
            return [...history, next].slice(-120);
          });
        });
      }, Math.max(90, 320 / speed));

      return () => window.clearInterval(timer);
    }

    if (replayLog.frames.length <= 1) {
      return undefined;
    }

    const timer = window.setInterval(() => {
      playbackAccumulator.current += speed;
      const delta = Math.floor(playbackAccumulator.current);
      if (delta <= 0) {
        return;
      }
      playbackAccumulator.current -= delta;
      startTransition(() => {
        setReplayFrameIndex((current) => Math.min(current + delta, replayLog.frames.length - 1));
      });
    }, 180);

    return () => window.clearInterval(timer);
  }, [mode, playing, replayLog.frames.length, speed]);

  useEffect(() => {
    if (mode === "replay" && replayFrameIndex >= replayLog.frames.length - 1 && playing) {
      setPlaying(false);
      playbackAccumulator.current = 0;
    }
  }, [mode, replayFrameIndex, replayLog.frames.length, playing]);

  useEffect(() => {
    const stages = ["frontier", "clustering", "utility", "assignment", "path"];
    const timer = window.setInterval(() => {
      setActiveStageId((current) => stages[(stages.indexOf(current) + 1) % stages.length]);
    }, 2600);
    return () => window.clearInterval(timer);
  }, []);

  const algorithmStory = useMemo(
    () => buildAlgorithmStory(currentLog, currentFrameIndex),
    [currentLog, currentFrameIndex]
  );

  const activeStage =
    algorithmStory.stages.find((stage) => stage.id === activeStageId) ?? algorithmStory.stages[0];

  const selectedDrone =
    frame?.drones?.find((drone) => drone.id === selectedDroneId) ?? frame?.drones?.[0] ?? null;

  const averageBattery = useMemo(() => {
    if (!frame?.drones?.length) {
      return "0.0";
    }
    return (
      frame.drones.reduce((sum, drone) => sum + drone.battery, 0) / frame.drones.length
    ).toFixed(1);
  }, [frame]);

  const jsonOptions = useMemo(
    () => [
      { id: "active-simulation", name: "Current Simulation Timeline", category: "Live" },
      { id: "active-replay", name: "Current Replay Source", category: "Replay" },
      ...JSON_LIBRARY.map(({ id, name, category }) => ({ id, name, category }))
    ],
    []
  );

  const selectedJsonPayload = useMemo(() => {
    if (selectedJsonId === "active-simulation") {
      return simulationLog;
    }
    if (selectedJsonId === "active-replay") {
      return replayRaw;
    }
    return JSON_LIBRARY.find((entry) => entry.id === selectedJsonId)?.payload ?? replayRaw;
  }, [selectedJsonId, simulationLog, replayRaw]);

  const playbackLabel =
    mode === "simulate"
      ? `Live tick ${simulationHistory.at(-1)?.tick ?? 0}`
      : `Replay frame ${currentFrameIndex + 1} of ${replayLog.frames.length}`;

  function resetSimulation() {
    simulatorRef.current = createSwarmSimulation();
    setSimulationHistory([simulatorRef.current.getState()]);
    setPlaying(true);
    playbackAccumulator.current = 0;
  }

  async function handleFileChange(event) {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }

    try {
      const raw = await loadJsonFile(file);
      const normalized = normalizeReplayLog(raw);
      if (!normalized.frames.length) {
        throw new Error("the uploaded replay does not contain any frames");
      }
      setUploadedReplayRaw(raw);
      setUploadedReplay(normalized);
      setReplayFrameIndex(0);
      setMode("replay");
      setPlaying(false);
      setError("");
    } catch (uploadError) {
      setError(`Could not parse replay log: ${uploadError.message}`);
    }
  }

  return (
    <div className="app-shell replay-shell">
      <div className="backdrop" />
      <header className="topbar">
        <div>
          <p className="eyebrow">Drone Operations Platform</p>
          <h1>Simulation, Replay, and Decision Guidance</h1>
          <p className="subtitle">
            {currentLog.metadata.title} | {currentLog.metadata.mission}
          </p>
          <ModeTabs
            mode={mode}
            onChange={(nextMode) => {
              setMode(nextMode);
              setPlaying(nextMode === "simulate");
              playbackAccumulator.current = 0;
            }}
          />
        </div>
        <div className="topbar-actions">
          <label className="upload-button">
            <input type="file" accept=".json,application/json" onChange={handleFileChange} />
            Upload Replay JSON
          </label>
          <button
            className="control-button"
            onClick={() => {
              setUploadedReplay(null);
              setUploadedReplayRaw(null);
              setReplayDatasetId(REPLAY_DATASETS[0].id);
              setReplayFrameIndex(0);
              setMode("replay");
              setPlaying(false);
              setError("");
            }}
          >
            Open Sample Replay
          </button>
          <button className="control-button ghost" onClick={resetSimulation}>
            Restart Simulation
          </button>
        </div>
      </header>
      <main className="dashboard replay-layout">
        <section className="scene-panel">
          <div className="panel-header">
            <div>
              <span className="section-kicker">{mode === "simulate" ? "Live Simulation" : "Replay Review"}</span>
              <h2>{mode === "simulate" ? "Autonomous Mission Feed" : "Mission Reconstruction"}</h2>
            </div>
            <div className="legend">
              <span><i className="legend-chip drones" /> Drones</span>
              <span><i className="legend-chip targets" /> Targets</span>
              <span><i className="legend-chip anomalies" /> Anomalies</span>
            </div>
          </div>
          <div className="scene-frame">
            <SceneHud
              mode={mode}
              frame={frame}
              activeStage={activeStage}
              algorithmStory={algorithmStory}
              selectedDrone={selectedDrone}
              playbackLabel={playbackLabel}
            />
            <Canvas shadows dpr={[1, 1.5]}>
              <ReplayScene
                log={currentLog}
                frame={frame}
                cameraMode={cameraMode}
                selectedDroneId={selectedDroneId}
                onSelectDrone={setSelectedDroneId}
              />
            </Canvas>
          </div>
        </section>

        <section className="side-column">
          <div className="glass-card">
            <p className="section-kicker">{mode === "simulate" ? "Simulation Controls" : "Replay Controls"}</p>
            <div className="controls-grid">
              <button className="control-button wide" onClick={() => setPlaying((current) => !current)}>
                {playing ? (mode === "simulate" ? "Pause Simulation" : "Pause Replay") : (mode === "simulate" ? "Run Simulation" : "Play Replay")}
              </button>
              <button
                className="control-button wide ghost"
                onClick={() => {
                  playbackAccumulator.current = 0;
                  if (mode === "simulate") {
                    resetSimulation();
                  } else {
                    setReplayFrameIndex(0);
                    setPlaying(false);
                  }
                }}
              >
                Reset
              </button>
            </div>

            {mode === "replay" ? (
              <>
                <div className="scrubber-block">
                  <div className="scrubber-header">
                    <span>Timestep</span>
                    <strong>{replayFrameIndex + 1} / {replayLog.frames.length}</strong>
                  </div>
                  <input
                    className="timeline"
                    type="range"
                    min="0"
                    max={Math.max(replayLog.frames.length - 1, 0)}
                    value={replayFrameIndex}
                    onChange={(event) => {
                      playbackAccumulator.current = 0;
                      setReplayFrameIndex(Number(event.target.value));
                      setPlaying(false);
                    }}
                  />
                </div>
                <label className="json-picker">
                  <span className="picker-label">Replay Dataset</span>
                  <select
                    value={uploadedReplay ? "uploaded" : replayDatasetId}
                    onChange={(event) => {
                      if (event.target.value === "uploaded") {
                        return;
                      }
                      setUploadedReplay(null);
                      setUploadedReplayRaw(null);
                      setReplayDatasetId(event.target.value);
                      setReplayFrameIndex(0);
                      setPlaying(false);
                    }}
                  >
                    {uploadedReplay ? <option value="uploaded">Uploaded Replay</option> : null}
                    {REPLAY_DATASETS.map((dataset) => (
                      <option key={dataset.id} value={dataset.id}>
                        {dataset.name}
                      </option>
                    ))}
                  </select>
                </label>
              </>
            ) : (
              <div className="mode-copy">
                <p>
                  Simulation mode runs the autonomy stack forward in time. Frontier cells, cluster priorities, assignments,
                  and paths are computed live from the evolving map rather than played back from a log.
                </p>
              </div>
            )}

            <div className="picker-row">
              <label>
                <span className="picker-label">Speed</span>
                <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
                  {SPEED_OPTIONS.map((option) => (
                    <option key={option} value={option}>
                      {option}x
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <span className="picker-label">Camera</span>
                <select value={cameraMode} onChange={(event) => setCameraMode(event.target.value)}>
                  {CAMERA_MODES.map((mode) => (
                    <option key={mode.id} value={mode.id}>
                      {mode.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {error ? <div className="error-banner">{error}</div> : null}
          </div>

          <div className="glass-card hero-card">
            <p className="section-kicker">Replay Summary</p>
            <div className="stats-grid">
              <StatCard label="Explored" value={`${frame.summary.exploredPercent}%`} accent="#74efff" />
              <StatCard label="Avg Battery" value={`${averageBattery}%`} accent="#74ffca" />
              <StatCard label="Assignments" value={frame.summary.activeAssignments} accent="#9faeff" />
              <StatCard label="Anomalies" value={frame.summary.anomalyCount} accent="#ffac78" />
            </div>
          </div>

          <div className="glass-card">
            <div className="card-title">
              <span className="section-kicker">Camera Focus</span>
              <h3>Tracked Drone</h3>
            </div>
            {selectedDrone ? (
              <div className="focus-card">
                <div className="focus-topline">
                  <strong style={{ color: selectedDrone.color }}>{selectedDrone.label}</strong>
                  <span>{selectedDrone.status}</span>
                </div>
                <BatteryBar value={selectedDrone.battery} />
                <p>Position ({selectedDrone.position.x}, {selectedDrone.position.y})</p>
                <p>
                  Target {selectedDrone.target ? `(${selectedDrone.target.x}, ${selectedDrone.target.y})` : "none"}
                </p>
              </div>
            ) : (
              <div className="empty-state">No drone is available in this frame.</div>
            )}
          </div>

          <div className="glass-card split-card">
            <div>
              <div className="card-title">
                <span className="section-kicker">Fleet State</span>
                <h3>Drones</h3>
              </div>
              <div className="list-stack">
                {frame.drones.map((drone) => (
                  <button
                    key={drone.id}
                    className={`list-row interactive ${selectedDrone?.id === drone.id ? "active" : ""}`}
                    onClick={() => setSelectedDroneId(drone.id)}
                  >
                    <div>
                      <strong>{drone.label}</strong>
                      <p>({drone.position.x}, {drone.position.y})</p>
                    </div>
                    <div className="list-metrics">
                      <span>{Math.round(drone.battery)}%</span>
                      <span>{drone.status}</span>
                    </div>
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="card-title">
                <span className="section-kicker">Event Stream</span>
                <h3>Anomalies</h3>
              </div>
              <div className="list-stack">
                {frame.anomalies.length ? (
                  frame.anomalies.map((anomaly) => (
                    <div key={anomaly.id} className="list-row">
                      <div>
                        <strong>{anomaly.kind.replaceAll("_", " ")}</strong>
                        <p>({anomaly.location.x}, {anomaly.location.y})</p>
                      </div>
                      <div className="list-metrics">
                        <span>{Math.round(anomaly.confidence * 100)}%</span>
                        <span>{anomaly.confidence >= 0.8 ? "confirmed" : "tracking"}</span>
                      </div>
                    </div>
                  ))
                ) : (
                  <div className="empty-state">No anomalies active in this timestep.</div>
                )}
              </div>
            </div>
          </div>
        </section>

        <section className="glass-card insight-card algorithm-card">
          <div className="panel-header">
            <div>
              <span className="section-kicker">Educational Animation</span>
              <h2>How The Autonomy Stack Makes Decisions</h2>
            </div>
          </div>
          <AlgorithmGrid
            log={currentLog}
            frame={frame}
            story={algorithmStory}
            activeStageId={activeStageId}
            onSelectStage={setActiveStageId}
          />
        </section>

        <section className="glass-card insight-card narrative-card">
          <div className="panel-header">
            <div>
              <span className="section-kicker">Operations Brief</span>
              <h2>How To Read The Figures On Screen</h2>
            </div>
          </div>

          <div className="narrative-grid">
            <div className="narrative-hero">
              <strong>{activeStage.title}</strong>
              <p>
                {activeStage.investor}
              </p>
            </div>

            <div className="narrative-callouts">
              <div className="callout-card">
                <span className="section-kicker">Coverage Figure</span>
                <strong>{frame.summary.exploredPercent}% of the reachable site is mapped</strong>
                <p>
                  This number measures how much of the environment is known well enough to route through. When it climbs
                  quickly, the fleet is learning the site efficiently instead of wasting flight time in already-known areas.
                </p>
              </div>

              <div className="callout-card">
                <span className="section-kicker">Assignment Figure</span>
                <strong>{algorithmStory.assignments.length} drones are pointed at different work zones</strong>
                <p>
                  This tells you whether the software is spreading the swarm intelligently. Different assignments mean less
                  duplication and more useful work completed per flight window.
                </p>
              </div>

              <div className="callout-card">
                <span className="section-kicker">Risk Figure</span>
                <strong>{frame.anomalies.length} anomaly streams are being monitored right now</strong>
                <p>
                  Each anomaly includes a confidence score. Higher confidence means multiple signals agree that something
                  deserves attention, so operators can focus first on the most credible issues.
                </p>
              </div>
            </div>

            <div className="explanation-stream">
              <div className="explanation-bubble">
                <span className="section-kicker">Current Step</span>
                <p>{activeStage.summary}</p>
              </div>
              <div className="explanation-bubble">
                <span className="section-kicker">Why It Is Impressive</span>
                <p>
                  The software does not just visualize drone locations. It explains where the fleet should go next, why
                  that choice is useful, and what the tradeoff is in energy and risk.
                </p>
              </div>
            </div>
          </div>
        </section>
        <JsonBrowser
          options={jsonOptions}
          selectedId={selectedJsonId}
          onChange={setSelectedJsonId}
          payload={selectedJsonPayload}
        />
      </main>
    </div>
  );
}
