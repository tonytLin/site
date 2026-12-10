import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const stage = document.getElementById('llm-viewport');
let expandAllHeads = false;
let flowTimer = null;
let flowRunning = false;
let flowPaused = false;
let flowStep = 0;
let flowSteps = [];
let flowActiveItems = [];
let flowDelay = 340;
let flowLayerTiles = new Map();
let flowHighlightedLayer = null;
let flowLayerCount = 0;
let branchView3D = false;
let lastLabelCull = 0;
let edgeLaneCounters = new Map();
let flowNodeItems = new Map();
let flowIncoming = new Map();
let flowEdgeVisuals = new Map();
let flowPulses = [];
const loading = document.getElementById('llm-loading');
const tooltip = document.getElementById('llm-tooltip');
const resetButton = document.getElementById('llm-reset');
const headToggleButton = document.getElementById('llm-head-toggle');
const flowToggleButton = document.getElementById('llm-flow-toggle');
const flowSpeedInput = document.getElementById('llm-flow-speed');
const branch3DButton = document.getElementById('llm-3d-toggle');
const flowStatus = document.getElementById('llm-flow-status');
const modelCard = document.getElementById('llm-model-card');
const panel = document.getElementById('llm-panel');
const panelToggle = document.getElementById('llm-panel-toggle');
const panelToggleIcon = panelToggle ? panelToggle.querySelector('.llm-panel-toggle-icon') : null;
const themeToggle = document.getElementById('llm-theme-toggle');
const nanoSampleButton = document.getElementById('llm-load-nano');
const gemmaSampleButton = document.getElementById('llm-load-gemma');
const deepseekSampleButton = document.getElementById('llm-load-deepseek');
const skeletonInput = document.getElementById('llm-skeleton-input');
const renderSkeletonButton = document.getElementById('llm-render-skeleton');
const openSkeletonButton = document.getElementById('llm-open-skeleton');
const skeletonFileInput = document.getElementById('llm-skeleton-file');
const NANO_SKELETON_URL = '/tools/llm/assets/skeletons/nano-gpt.json';
const GEMMA_SKELETON_URL = '/tools/llm/assets/skeletons/gemma-4-e4b.json';
const DEEPSEEK_SKELETON_URL = '/tools/llm/assets/skeletons/deepseek-v41-flash-1017.json';
const panelStatus = document.getElementById('llm-panel-status');

const COLORS = {
	weight: 0x111827,
	processed: 0x6b7280,
	line: 0x9aa4b2,
	lineStrong: 0x7d889a,
	flow: 0x6b7280,
};

const THEME_COLORS = {
	light: {
		weight: 0x111827,
		processed: 0x8e99a8,
		line: 0x9aa4b2,
		lineStrong: 0x7d889a,
		flow: 0x7b8798,
	},
	dark: {
		weight: 0xffffff,
		processed: 0x6b7280,
		line: 0x475569,
		lineStrong: 0x64748b,
		flow: 0x94a3b8,
	},
};



const SKELETON_COLORS = {
	light: { embedding: 0x9aa8ba, attention: 0x8496ad, mlp: 0x8b9d8f, output: 0xa69780 },
	dark: { embedding: 0x46566b, attention: 0x52647b, mlp: 0x4c5f52, output: 0x6a5b49 },
};

const SKELETON_WEIGHT_COLORS = {
	light: 0xd7b98c,
	dark: 0x6f5a3b,
};

const SCHEDULE_COLORS = {
	light: {
		sliding: { producer: 0x60a5fa, shared: 0x1d4ed8 },
		full: { producer: 0xfb923c, shared: 0x9a3412 },
		compressed: { producer: 0x2dd4bf, shared: 0x115e59 },
		engram: 0xdb2777,
	},
	dark: {
		sliding: { producer: 0x93c5fd, shared: 0x2563eb },
		full: { producer: 0xfdba74, shared: 0xc2410c },
		compressed: { producer: 0x5eead4, shared: 0x0f766e },
		engram: 0xff5cc8,
	},
};

const BLOCK_DEPTH = 1;
const MAX_CUBE_AXIS = 24;
const CUBE_SIZE = 0.42;
const CUBE_PITCH = 0.48;
const expandedCellGeometry = new THREE.BoxGeometry(1, 1, 1);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(28, 1, 1, 2000);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.setClearColor(0x000000, 0);
renderer.domElement.setAttribute('aria-hidden', 'true');
stage.appendChild(renderer.domElement);

const labelRenderer = new CSS2DRenderer();
labelRenderer.domElement.className = 'llm-label-layer';
labelRenderer.domElement.style.position = 'absolute';
labelRenderer.domElement.style.inset = '0';
labelRenderer.domElement.style.pointerEvents = 'none';
stage.appendChild(labelRenderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = false;
controls.rotateSpeed = 0.55;
controls.zoomSpeed = 2.0;
controls.panSpeed = 0.7;
controls.screenSpacePanning = true;
controls.minPolarAngle = 0.2;
controls.maxPolarAngle = Math.PI - 0.2;
controls.mouseButtons = {
	LEFT: THREE.MOUSE.PAN,
	MIDDLE: THREE.MOUSE.ROTATE,
	RIGHT: THREE.MOUSE.PAN,
};
if (THREE.TOUCH) {
	controls.touches = {
		ONE: THREE.TOUCH.PAN,
		TWO: THREE.TOUCH.DOLLY_PAN,
	};
}
controls.zoomToCursor = true;

scene.add(new THREE.HemisphereLight(0xffffff, 0xd9e1ef, 0.9));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.8);
keyLight.position.set(80, 120, 120);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xdce7ff, 0.6);
fillLight.position.set(-120, 30, -70);
scene.add(fillLight);
const rimLight = new THREE.DirectionalLight(0xffffff, 0.5);
rimLight.position.set(0, -100, 30);
scene.add(rimLight);

let modelGroup = new THREE.Group();
scene.add(modelGroup);
let viewBounds = new THREE.Box3(new THREE.Vector3(-64, -72, -12), new THREE.Vector3(78, 82, 12));

const blockMeshes = [];
const sectionLines = [];
let initialDistance = 1;
let hasInteracted = false;
let hovered = null;
let currentLabelScale = 1;
let currentSpec = null;
let currentView = 'skeleton';
let currentSkeleton = null;
let layerMode = 'collapsed';
let isDragging = false;

function addLabel(text, x, y, z, options = {}) {
	const element = document.createElement('div');
	element.className = 'llm-label';
	if (options.section) element.classList.add('llm-label--section');
	else element.classList.add(options.kind === 'weight' ? 'llm-label--weight' : 'llm-label--processed');
	if (options.sectionRight) element.classList.add('llm-label--section-right');
	if (options.key) element.classList.add('llm-label--key');
	if (!options.major && !options.section) {
		element.classList.add('llm-label--minor');
	}
	element.textContent = text;
	if (options.tone) {
		const chip = document.createElement('i');
		chip.className = 'llm-label-chip';
		element.prepend(chip);
		element.classList.add(`llm-label--tone-${options.tone}`);
	}
	if (options.shared) element.classList.add('llm-label--shared-kv');
	if (options.producer) element.classList.add('llm-label--producer');
	if (options.engram) element.classList.add('llm-label--engram');
	if (options.tileLetter) element.classList.add('llm-label--tile-letter');
	if (options.title) element.classList.add('llm-label--title');
	if (options.subtitle) element.classList.add('llm-label--subtitle');
	if (options.textColor) element.style.color = options.textColor;
	const length = String(text).length;
	if (options.section) {
		if (length > 14) element.classList.add('llm-label--long');
	} else if (length > 18) {
		element.classList.add('llm-label--very-long');
	} else if (length > 11) {
		element.classList.add('llm-label--long');
	}

	const label = new CSS2DObject(element);
	label.position.set(x, y, z);
	label.center.set(options.centerX ?? 0.5, options.centerY ?? 1);
	modelGroup.add(label);
	return label;
}

function addLayerDescription(title, subtitle, x, y, z) {
	const element = document.createElement('div');
	element.className = 'llm-layer-description-object';
	const heading = document.createElement('div');
	heading.className = 'llm-layer-description-object-title';
	heading.textContent = title;
	const detail = document.createElement('div');
	detail.className = 'llm-layer-description-object-subtitle';
	detail.textContent = subtitle;
	element.append(heading, detail);
	const label = new CSS2DObject(element);
	label.position.set(x, y, z);
	label.center.set(0.5, 1);
	modelGroup.add(label);
	return label;
}

const WEIGHT_LOG_REFERENCE = 6.7;
const WEIGHT_AREA_BASE = 90;

function weightArea(rows, cols) {
	const logCount = Math.log10(1 + rows * cols);
	return WEIGHT_AREA_BASE * Math.pow(logCount / WEIGHT_LOG_REFERENCE, 1.5);
}

function gridForDims(rows, cols) {
	rows = Math.max(1, Math.round(rows));
	cols = Math.max(1, Math.round(cols));
	const exact = rows <= MAX_CUBE_AXIS && cols <= MAX_CUBE_AXIS;
	let displayRows = rows;
	let displayCols = cols;
	if (!exact) {
		const scale = MAX_CUBE_AXIS / Math.max(rows, cols);
		displayRows = Math.max(1, Math.round(rows * scale));
		displayCols = Math.max(1, Math.round(cols * scale));
	}
	return {
		exact,
		rows: displayRows,
		cols: displayCols,
		w: displayCols * CUBE_PITCH,
		h: displayRows * CUBE_PITCH,
	};
}

function addExpandedBlock(name, kind, color, x, y, z, w, h, shape, options) {
	const dims = options.blockDims || options.weightDims;
	const grid = gridForDims(dims[0], dims[1]);
	const blockW = w;
	const blockH = h;
	const scaled = blockW > grid.w + 0.01 || blockH > grid.h + 0.01;
	let displayRows = grid.rows;
	let displayCols = grid.cols;
	if (scaled) {
		displayCols = Math.max(1, Math.round(blockW / CUBE_PITCH));
		displayRows = Math.max(1, Math.round(blockH / CUBE_PITCH));
		const maxCells = 1400;
		while (displayCols * displayRows > maxCells) {
			if (displayCols >= displayRows) displayCols--;
			else displayRows--;
		}
	}
	const exact = !scaled && grid.exact;
	const count = displayRows * displayCols;
	const material = new THREE.MeshStandardMaterial({
		color,
		roughness: 0.5,
		metalness: 0.06,
		emissive: new THREE.Color(color),
		emissiveIntensity: 0.055,
	});
	const cells = new THREE.InstancedMesh(expandedCellGeometry, material, count);
	const dummy = new THREE.Object3D();
	// Same cube size everywhere; the grid extent follows the tensor dimensions.
	const totalW = blockW;
	const totalH = blockH;
	const pitchX = blockW / displayCols;
	const pitchY = blockH / displayRows;
	let index = 0;
	for (let row = 0; row < displayRows; row++) {
		for (let col = 0; col < displayCols; col++) {
			dummy.position.set(
				-totalW / 2 + (col + 0.5) * pitchX,
				-totalH / 2 + (row + 0.5) * pitchY,
				0
			);
			dummy.scale.set(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE);
			dummy.updateMatrix();
			cells.setMatrixAt(index++, dummy.matrix);
		}
	}
	cells.instanceMatrix.needsUpdate = true;
	cells.position.set(x, y, z);
	cells.frustumCulled = false;
	modelGroup.add(cells);



	const hitbox = new THREE.Mesh(
		new THREE.BoxGeometry(blockW, blockH, BLOCK_DEPTH),
		new THREE.MeshBasicMaterial({
			transparent: true,
			opacity: 0,
			depthWrite: false,
			colorWrite: false,
		})
	);
	hitbox.position.set(x, y, z);
	const gridNote = exact ? '' : ` · grid ${displayRows}×${displayCols}`;
	const labelY = options.labelBelow ? y - blockH / 2 - 0.55 : y + blockH / 2 + 0.55;
	const labelX = options.labelSide === 'right' ? x + blockW / 2 + 0.7 : x;
	hitbox.userData = {
		name,
		kind,
		w: blockW,
		h: blockH,
		d: BLOCK_DEPTH,
		baseEmissive: 0.055,
		shape: `${shape}${gridNote}`,
		visualMaterial: material,
		visualMesh: cells,
	};
	modelGroup.add(hitbox);
	blockMeshes.push(hitbox);
	if (options.label !== false) {
		addLabel(options.labelText || name, labelX, labelY, z + BLOCK_DEPTH / 2 + 0.04, {
			kind,
			major: options.major !== false,
			key: options.key,
		});
	}
	return hitbox;
}

function addBlock(name, kind, options) {
	const { x, y, z = 0, w = 4, h = 2.4, major = true, label = true, shape = '', labelText = '', labelBelow = false, labelSide = 'center' } = options;
	const color = COLORS[kind];
	const expandedDims = options.blockDims || options.weightDims;
	if ((kind === 'weight' || kind === 'processed') && Array.isArray(expandedDims)) {
		return addExpandedBlock(name, kind, color, x, y, z, w, h, shape, {
			...options,
			label,
			major,
			labelText,
		});
	}
	const material = new THREE.MeshStandardMaterial({
		color,
		roughness: 0.52,
		metalness: 0.06,
		emissive: new THREE.Color(color),
		emissiveIntensity: 0.055,
	});
	const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, BLOCK_DEPTH), material);
	mesh.position.set(x, y, z);
	mesh.userData = {
		name,
		kind,
		w,
		h,
		d: BLOCK_DEPTH,
		baseEmissive: 0.055,
		shape,
	};
	modelGroup.add(mesh);
	blockMeshes.push(mesh);

	if (label) {
		addLabel(labelText || name, labelSide === 'right' ? x + w / 2 + 0.7 : x, labelBelow ? y - h / 2 - 0.55 : y + h / 2 + 0.55, z + BLOCK_DEPTH / 2 + 0.04, {
			kind,
			major,
			key: options.key,
		});
	}
	return mesh;
}

function addLine(points, color = COLORS.line, opacity = 0.5, z = 0) {
	const geometry = new THREE.BufferGeometry().setFromPoints(
		points.map(([x, y]) => new THREE.Vector3(x, y, z))
	);
	const material = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
	const line = new THREE.Line(geometry, material);
	modelGroup.add(line);
	return line;
}

function roundedElbow(from, to, radius = 2.4) {
	const path = new THREE.CurvePath();
	const dx = to.x - from.x;
	if (Math.abs(dx) < 0.01) {
		path.add(new THREE.LineCurve3(from, to));
		return path;
	}
	const drop = Math.min(2.2, Math.max(1.0, (from.y - to.y) * 0.18));
	const turnY = from.y - drop;
	const points = [
		from.clone(),
		new THREE.Vector3(from.x, turnY, from.z),
		new THREE.Vector3(to.x, turnY, from.z),
		to.clone(),
	];
	let current = points[0];
	for (let i = 1; i < points.length - 1; i++) {
		const corner = points[i];
		const previous = points[i - 1];
		const next = points[i + 1];
		const incoming = corner.clone().sub(previous).normalize();
		const outgoing = next.clone().sub(corner).normalize();
		const fillet = Math.min(
			radius,
			previous.distanceTo(corner) * 0.45,
			corner.distanceTo(next) * 0.45
		);
		const start = corner.clone().addScaledVector(incoming, -fillet);
		const end = corner.clone().addScaledVector(outgoing, fillet);
		path.add(new THREE.LineCurve3(current, start));
		path.add(new THREE.QuadraticBezierCurve3(start, corner, end));
		current = end;
	}
	path.add(new THREE.LineCurve3(current, to));
	return path;
}

function flowCurve(from, to) {
	const dx = to.x - from.x;
	const dy = to.y - from.y;
	const horizontal = Math.abs(dy) < 0.55 && Math.abs(dx) > 0.05;
	if (horizontal) {
		return new THREE.CubicBezierCurve3(
			from,
			new THREE.Vector3(from.x + dx * 0.45, from.y, from.z),
			new THREE.Vector3(to.x - dx * 0.45, to.y, to.z),
			to
		);
	}
	const midY = (from.y + to.y) / 2;
	return new THREE.CubicBezierCurve3(
		from,
		new THREE.Vector3(from.x, midY, from.z),
		new THREE.Vector3(to.x, midY, to.z),
		to
	);
}

function addCurvedLine(start, end, color = COLORS.flow, opacity = 0.72, radius = 0.065) {
	const from = new THREE.Vector3(start[0], start[1], start[2] ?? 0);
	const to = new THREE.Vector3(end[0], end[1], end[2] ?? 0);
	if (from.distanceToSquared(to) < 0.0001) return;
	const curve = flowCurve(from, to);
	const material = new THREE.MeshBasicMaterial({
		color,
		transparent: true,
		opacity,
		depthWrite: false,
	});
	const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 24, radius, 4, false), material);
	modelGroup.add(tube);
}

function addElbowLine(start, end, color = COLORS.flow, opacity = 0.72) {
	const from = new THREE.Vector3(start[0], start[1], start[2] ?? 0);
	const to = new THREE.Vector3(end[0], end[1], end[2] ?? 0);
	if (from.distanceToSquared(to) < 0.0001) return;
	const path = roundedElbow(from, to, 2.4);
	const material = new THREE.MeshBasicMaterial({
		color,
		transparent: true,
		opacity,
		depthWrite: false,
	});
	const tube = new THREE.Mesh(new THREE.TubeGeometry(path, 28, 0.1, 5, false), material);
	modelGroup.add(tube);
}

function addArrow(start, end, color = COLORS.line, opacity = 0.65, thickness = 0.1, headHeight = 0.5, headRadius = 0.18, depthTest = true) {
	const from = new THREE.Vector3(start[0], start[1], start[2] ?? 0);
	const to = new THREE.Vector3(end[0], end[1], end[2] ?? 0);
	const dx = to.x - from.x;
	const dy = to.y - from.y;
	if (Math.abs(dx) + Math.abs(dy) < 0.01) return;

	const horizontal = Math.abs(dy) < 0.55 && Math.abs(dx) > 0.05;

	const material = new THREE.MeshBasicMaterial({
		color,
		transparent: true,
		opacity,
		depthWrite: false,
		depthTest,
	});

	if (horizontal) {
		const curveToTip = flowCurve(from, to);
		const direction = curveToTip.getTangentAt(1).normalize();
		const tubeEnd = to.clone().addScaledVector(direction, -headHeight);
		const curve = new THREE.CubicBezierCurve3(from, curveToTip.v1, curveToTip.v2, tubeEnd);
		const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 24, thickness, 5, false), material);
		modelGroup.add(tube);
		const head = new THREE.Mesh(new THREE.ConeGeometry(headRadius, headHeight, 8), material);
		head.position.copy(to).addScaledVector(direction, -headHeight / 2);
		head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
		modelGroup.add(head);
		return;
	}

	// Vertical entry: hold a high horizontal run, then a tight rounded turn
	// down into the target.
	const direction = new THREE.Vector3(0, -1, 0);
	const tubeEnd = to.clone().addScaledVector(direction, -headHeight);
	const path = roundedElbow(from, tubeEnd, 2.4);
	const tube = new THREE.Mesh(new THREE.TubeGeometry(path, 28, thickness, 5, false), material);
	modelGroup.add(tube);
	const head = new THREE.Mesh(new THREE.ConeGeometry(headRadius, headHeight, 8), material);
	head.position.copy(to).addScaledVector(direction, -headHeight / 2);
	head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
	modelGroup.add(head);
}

function registerFlowEdge(flowKey, material, curve) {
	if (!flowEdgeVisuals.has(flowKey)) flowEdgeVisuals.set(flowKey, []);
	flowEdgeVisuals.get(flowKey).push({
		material,
		curve,
		baseColor: material.color.getHex(),
		baseOpacity: material.opacity,
	});
}

function clearFlowPulses() {
	for (const pulse of flowPulses) {
		modelGroup.remove(pulse.mesh);
		pulse.mesh.geometry.dispose();
		pulse.mesh.material.dispose();
	}
	flowPulses.length = 0;
}

function restoreFlowLayerTile() {
	if (flowHighlightedLayer === null) return;
	const tile = flowLayerTiles.get(flowHighlightedLayer);
	if (tile) tile.material.color.setHex(tile.baseColor);
	flowHighlightedLayer = null;
}

function highlightFlowLayer(layer) {
	if (layer === flowHighlightedLayer) return;
	restoreFlowLayerTile();
	if (!Number.isFinite(layer)) return;
	const tile = flowLayerTiles.get(layer);
	if (!tile) return;
	tile.material.color.setHex(0xffffff);
	flowHighlightedLayer = layer;
}

function resetFlowEdges() {
	for (const visuals of flowEdgeVisuals.values()) {
		for (const visual of visuals) {
			visual.material.color.setHex(visual.baseColor);
			visual.material.opacity = visual.baseOpacity;
		}
	}
}

function deactivateFlowItem(item) {
	if (!item) return;
	if (item.visualMaterial) {
		item.visualMaterial.emissiveIntensity = 0;
		if (item.flowBaseColor !== undefined) item.visualMaterial.color.setHex(item.flowBaseColor);
	}
	if (item.visualMesh) item.visualMesh.scale.setScalar(1);
	if (item.labelObject) item.labelObject.element.classList.remove('llm-label--flow-active');
}

function resetFlowVisuals() {
	clearFlowPulses();
	for (const item of flowNodeItems.values()) deactivateFlowItem(item);
	resetFlowEdges();
	restoreFlowLayerTile();
	flowActiveItems = [];
	flowStep = 0;
	flowRunning = false;
	flowPaused = false;
	if (flowToggleButton) flowToggleButton.textContent = 'Play flow';
	setFlowStatus('');
}

function setFlowStatus(message) {
	if (!flowStatus) return;
	flowStatus.hidden = !message;
	flowStatus.textContent = message || '';
}

function stopFlowTimer() {
	if (flowTimer) {
		clearInterval(flowTimer);
		flowTimer = null;
	}
}

function topoLevels(skeleton, nodeIds) {
	const subset = new Set(nodeIds);
	const outgoing = new Map(nodeIds.map((id) => [id, []]));
	const indegree = new Map(nodeIds.map((id) => [id, 0]));
	for (const edge of skeleton.graph.edges) {
		if (!subset.has(edge.from) || !subset.has(edge.to)) continue;
		outgoing.get(edge.from).push(edge.to);
		indegree.set(edge.to, (indegree.get(edge.to) || 0) + 1);
	}
	let current = nodeIds.filter((id) => (indegree.get(id) || 0) === 0);
	const levels = [];
	const seen = new Set();
	while (current.length) {
		const level = current.filter((id) => !seen.has(id));
		if (!level.length) break;
		levels.push(level);
		for (const id of level) seen.add(id);
		const next = [];
		for (const id of level) {
			for (const target of outgoing.get(id) || []) {
				indegree.set(target, indegree.get(target) - 1);
				if (indegree.get(target) === 0) next.push(target);
			}
		}
		current = next;
	}
	for (const id of nodeIds) if (!seen.has(id)) levels.push([id]);
	return levels;
}

function buildFlowPlan(skeleton) {
	const nodes = skeleton.graph.nodes;
	const nodeIds = new Set(nodes.map((node) => node.id));
	const incoming = new Map(nodes.map((node) => [node.id, []]));
	for (const edge of skeleton.graph.edges) {
		if (!nodeIds.has(edge.from) || !nodeIds.has(edge.to)) continue;
		incoming.get(edge.to).push(`${edge.from}->${edge.to}:${edge.tensor}`);
	}

	const model = skeleton.model || {};
	const schedule = Array.isArray(model.layer_schedule) ? model.layer_schedule : null;
	const details = model.layer_details || {};
	const steps = [];
	if (!schedule) {
		const levels = topoLevels(skeleton, nodes.map((node) => node.id));
		for (const level of levels) steps.push({ nodeIds: level });
		return { steps, incoming, layerCount: 0 };
	}

	const signature = (entry) => `${entry.attention || ''}|${entry.kv || 'none'}|${Boolean(entry.engram)}`;
	const detailBySig = new Map();
	for (const [layer, detail] of Object.entries(details)) {
		detailBySig.set(signature(detail), Number(layer));
	}
	const detailList = Object.entries(details).map(([layer, detail]) => ({ layer: Number(layer), ...detail }));
	const findTemplate = (entry) => {
		const exact = detailBySig.get(signature(entry));
		if (exact !== undefined) return exact;
		const byAttention = detailList.find((detail) => detail.attention === entry.attention);
		return byAttention ? byAttention.layer : detailList[0]?.layer ?? 0;
	};

	const embeddingNodes = nodes
		.filter((node) => node.section === 'embedding' && node.layer < 0)
		.map((node) => node.id);
	for (const level of topoLevels(skeleton, embeddingNodes)) steps.push({ nodeIds: level, phase: 'embedding' });

	for (const entry of schedule) {
		const template = findTemplate(entry);
		const layerNodes = nodes
			.filter((node) => node.layer === template && (
				node.section === 'attention' ||
				node.section === 'mlp' ||
				(node.section === 'embedding' && node.layer >= 0)
			))
			.map((node) => node.id);
		for (const level of topoLevels(skeleton, layerNodes)) {
			steps.push({
				nodeIds: level,
				phase: 'layer',
				actualLayer: entry.layer,
				templateLayer: template,
				attention: entry.attention,
			});
		}
	}

	const outputNodes = nodes.filter((node) => node.section === 'output').map((node) => node.id);
	for (const level of topoLevels(skeleton, outputNodes)) steps.push({ nodeIds: level, phase: 'output' });

	return { steps, incoming, layerCount: schedule.length };
}

function spawnFlowPulse(curve) {
	if (!curve) return;
	const material = new THREE.MeshBasicMaterial({ color: 0x86efac, transparent: true, opacity: 0.95 });
	const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.42, 12, 12), material);
	mesh.frustumCulled = false;
	modelGroup.add(mesh);
	flowPulses.push({ curve, mesh, start: performance.now(), duration: 520 });
}

function activateFlowNode(nodeId) {
	const item = flowNodeItems.get(nodeId);
	if (!item) return;
	if (item.visualMaterial) {
		if (item.flowBaseColor === undefined) item.flowBaseColor = item.visualMaterial.color.getHex();
		item.visualMaterial.color.setHex(0x4ade80);
		item.visualMaterial.emissive.setHex(0x22c55e);
		item.visualMaterial.emissiveIntensity = 0.9;
	}
	if (item.visualMesh) item.visualMesh.scale.setScalar(1.08);
	if (item.labelObject) item.labelObject.element.classList.add('llm-label--flow-active');
	for (const key of flowIncoming.get(nodeId) || []) {
		const visuals = flowEdgeVisuals.get(key);
		if (!visuals) continue;
		for (const visual of visuals) {
			visual.material.color.setHex(0x86efac);
			visual.material.opacity = 0.92;
		}
		const curve = visuals.find((visual) => visual.curve)?.curve;
		if (curve) spawnFlowPulse(curve);
	}
}

function flowStepForward() {
	if (flowStep >= flowSteps.length) {
		stopFlowTimer();
		flowRunning = false;
		flowPaused = false;
		if (flowToggleButton) flowToggleButton.textContent = 'Replay flow';
		setFlowStatus('Flow complete');
		return;
	}
	for (const item of flowActiveItems) deactivateFlowItem(item);
	flowActiveItems = [];
	resetFlowEdges();
	clearFlowPulses();
	const step = flowSteps[flowStep];
	const labels = [];
	for (const nodeId of step.nodeIds) {
		activateFlowNode(nodeId);
		const item = flowNodeItems.get(nodeId);
		if (item) flowActiveItems.push(item);
		if (item && item.node) labels.push(item.node.label);
	}
	if (Number.isFinite(step.actualLayer)) {
		highlightFlowLayer(step.actualLayer);
	}
	const visibleLabels = labels.slice(0, 3).join(' · ') + (labels.length > 3 ? ` +${labels.length - 3}` : '');
	if (Number.isFinite(step.actualLayer)) {
		setFlowStatus(`Layer ${step.actualLayer + 1}/${flowLayerCount} · ${step.attention} · ${visibleLabels}`);
	} else if (step.phase === 'embedding') {
		setFlowStatus(`Token input → token embedding · ${visibleLabels}`);
	} else {
		setFlowStatus(`Output · ${visibleLabels}`);
	}
	flowStep += 1;
}

function startFlow() {
	if (!flowSteps.length) return;
	if (flowStep >= flowSteps.length) resetFlowVisuals();
	flowRunning = true;
	flowPaused = false;
	if (flowToggleButton) flowToggleButton.textContent = 'Pause flow';
	stopFlowTimer();
	flowStepForward();
	flowTimer = setInterval(flowStepForward, flowDelay);
}

function pauseFlow() {
	stopFlowTimer();
	flowRunning = false;
	flowPaused = true;
	if (flowToggleButton) flowToggleButton.textContent = 'Resume flow';
	setFlowStatus('Flow paused');
}

function updateFlowSpeed() {
	const value = flowSpeedInput ? Number(flowSpeedInput.value) : 6;
	flowDelay = Math.max(80, 700 - value * 60);
	if (flowRunning) {
		stopFlowTimer();
		flowTimer = setInterval(flowStepForward, flowDelay);
	}
}

function setupFlow(skeleton, nodeItems) {
	stopFlowTimer();
	clearFlowPulses();
	flowNodeItems = nodeItems;
	const plan = buildFlowPlan(skeleton);
	flowSteps = plan.steps;
	flowIncoming = plan.incoming;
	flowLayerCount = plan.layerCount;
	flowStep = 0;
	flowRunning = false;
	flowPaused = false;
	flowActiveItems = [];
	if (flowToggleButton) flowToggleButton.textContent = 'Play flow';
	setFlowStatus('');
}

function updateFlowPulses(now) {
	for (let index = flowPulses.length - 1; index >= 0; index--) {
		const pulse = flowPulses[index];
		const t = (now - pulse.start) / pulse.duration;
		if (t >= 1) {
			modelGroup.remove(pulse.mesh);
			pulse.mesh.geometry.dispose();
			pulse.mesh.material.dispose();
			flowPulses.splice(index, 1);
			continue;
		}
		pulse.mesh.position.copy(pulse.curve.getPointAt(t));
	}
}

function addSection(text, x, top, bottom, side = 'left') {
	const middle = (top + bottom) / 2;
	const isLeft = side === 'left';
	addLabel(text, x + (isLeft ? -1.2 : 1.2), middle, 0, {
		section: true,
		sectionRight: !isLeft,
		centerX: isLeft ? 1 : 0,
		centerY: 0.5,
	});
	sectionLines.push(addLine([[x, top], [x, bottom]], COLORS.line, 0.32));
	sectionLines.push(addLine([[x, top], [x + (isLeft ? 1.6 : -1.6), top]], COLORS.line, 0.32));
	sectionLines.push(addLine([[x, bottom], [x + (isLeft ? 1.6 : -1.6), bottom]], COLORS.line, 0.32));
}

function addTokenRow(letters, y, sectionName, withSection = true) {
	const spacing = 3.4;
	const startX = -((letters.length - 1) * spacing) / 2;
	letters.split('').forEach((letter, index) => {
		const x = startX + index * spacing;
		const mesh = addBlock(`Token ${letter}`, 'processed', {
			x,
			y,
			w: 2.7,
			h: 2.2,
			d: 2.2,
			label: false,
		});
		mesh.userData.name = `Token ${letter}`;
		const element = document.createElement('div');
		element.className = 'llm-token-letter';
		element.textContent = letter;
		const label = new CSS2DObject(element);
		label.position.set(x, y, 1.2);
		label.center.set(0.5, 0.5);
		modelGroup.add(label);
	});
	if (withSection) addSection(sectionName, -47, y + 3.2, y - 3.2, 'left');
}

function setPanelStatus(message, isError = false) {
	if (!panelStatus) return;
	panelStatus.textContent = message;
	panelStatus.classList.toggle('is-error', isError);
}

function updateModelCard(title, lines) {
	if (!modelCard) return;
	const titleEl = modelCard.querySelector('.llm-model-title');
	const statsEl = modelCard.querySelector('.llm-model-stats');
	if (titleEl) titleEl.textContent = title;
	if (statsEl) {
		statsEl.replaceChildren();
		for (const line of lines) {
			const span = document.createElement('span');
			span.textContent = line;
			statsEl.append(span);
		}
	}
	showModelCard();
}

function clearScene() {
	hideTooltip();
	stopFlowTimer();
	flowEdgeVisuals.clear();
	edgeLaneCounters.clear();
	flowLayerTiles.clear();
	flowHighlightedLayer = null;
	flowNodeItems = new Map();
	flowSteps = [];
	flowIncoming = new Map();
	flowLayerCount = 0;
	flowActiveItems = [];
	scene.remove(modelGroup);
	modelGroup = new THREE.Group();
	scene.add(modelGroup);
	blockMeshes.length = 0;
	sectionLines.length = 0;
	labelRenderer.domElement.replaceChildren();
	hovered = null;
	isDragging = false;
}

function finalizeBuild() {
	hasInteracted = false;
	isDragging = false;
	currentLabelScale = 1;
	stage.style.setProperty('--label-scale', '1');
	showModelCard();
	resize();
}

function pickNumber(...values) {
	for (const value of values) {
		if (typeof value === 'number' && Number.isFinite(value)) return value;
		if (typeof value === 'string' && value.trim() !== '' && Number.isFinite(Number(value))) return Number(value);
	}
	return undefined;
}

function fmtNumber(value) {
	return typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString('en-US') : '—';
}

function titleCase(value) {
	return String(value || '')
		.replace(/[_-]+/g, ' ')
		.replace(/\b\w/g, (c) => c.toUpperCase());
}

function prettyActivation(value) {
	const raw = String(value || 'gelu').toLowerCase();
	if (raw.includes('gelu')) return raw.includes('tanh') ? 'GELU (tanh)' : 'GELU';
	if (raw.includes('silu') || raw.includes('swish')) return 'SiLU';
	if (raw.includes('relu')) return 'ReLU';
	if (raw.includes('tanh')) return 'Tanh';
	return titleCase(raw);
}

function normalizeConfig(raw) {
	if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
		throw new Error('Paste a JSON object, such as a Hugging Face config.json.');
	}
	const cfg = raw.text_config && typeof raw.text_config === 'object' ? raw.text_config : raw;
	const topType = typeof raw.model_type === 'string' ? raw.model_type : '';
	const modelType = typeof cfg.model_type === 'string' ? cfg.model_type : topType || 'transformer';
	const layers = pickNumber(cfg.num_hidden_layers, cfg.n_layer, cfg.num_layers, cfg.n_layers, cfg.num_transformer_layers, cfg.decoder_layers);
	const hidden = pickNumber(cfg.hidden_size, cfg.n_embd, cfg.d_model, cfg.dim, cfg.model_dim);
	const heads = pickNumber(cfg.num_attention_heads, cfg.n_head, cfg.num_heads, cfg.attention_heads);
	const kvHeads = pickNumber(cfg.num_key_value_heads, cfg.num_kv_heads, cfg.n_kv_heads, heads);
	const vocab = pickNumber(cfg.vocab_size, cfg.vocab_size_per_layer_input);
	const intermediate = pickNumber(cfg.intermediate_size, cfg.n_inner, cfg.ffn_dim, cfg.ffn_hidden_size, hidden ? hidden * 4 : undefined);
	if (!layers || !hidden || !heads || !vocab) {
		throw new Error('Could not find layer count, hidden size, attention heads, or vocabulary size in this config.');
	}
	const context = pickNumber(cfg.max_position_embeddings, cfg.n_positions, cfg.n_ctx, cfg.seq_length, cfg.max_seq_len);
	const headDim = pickNumber(cfg.head_dim, cfg.head_size, cfg.attention_head_dim, cfg.global_head_dim, hidden / heads) || Math.round(hidden / heads);
	const globalHeadDim = pickNumber(cfg.global_head_dim);
	const qDim = heads * headDim;
	const kvDim = kvHeads * headDim;
	const normName = pickNumber(cfg.rms_norm_eps, cfg.rms_norm_epsilon) !== undefined ? 'RMSNorm' : 'LayerNorm';
	const activation = prettyActivation(cfg.hidden_activation ?? cfg.hidden_act ?? cfg.activation_function);
	const tie = Boolean(cfg.tie_word_embeddings ?? raw.tie_word_embeddings);
	const layerTypes = Array.isArray(cfg.layer_types) ? cfg.layer_types : [];
	const slidingLayers = layerTypes.filter((t) => String(t).includes('sliding')).length;
	const fullLayers = layerTypes.filter((t) => String(t).includes('full')).length;
	let layerPattern = `${layers} layers`;
	if (slidingLayers && fullLayers) {
		const ratio = slidingLayers / fullLayers;
		layerPattern = Number.isInteger(ratio)
			? `${ratio} sliding : 1 full`
			: `${slidingLayers} sliding : ${fullLayers} full`;
	} else if (slidingLayers) {
		layerPattern = 'sliding attention';
	} else if (fullLayers) {
		layerPattern = 'full attention';
	}
	const perLayerHidden = pickNumber(cfg.hidden_size_per_layer_input, cfg.per_layer_input_dim);
	const perLayerVocab = pickNumber(cfg.vocab_size_per_layer_input);
	const hasPerLayer = Boolean(perLayerHidden && perLayerVocab);
	const hasQkNorm = cfg.qk_norm === true || /^gemma/.test(topType) || /^gemma/.test(modelType);
	const ropeParams = cfg.rope_parameters;
	const hasRope = Boolean(ropeParams || cfg.rope_theta || cfg.rope_scaling || /^(gemma|llama|mistral|mixtral|qwen|phi3)/.test(modelType));
	const partialRope = pickNumber(
		ropeParams && ropeParams.full_attention ? ropeParams.full_attention.partial_rotary_factor : undefined,
		cfg.partial_rotary_factor
	);
	const params = pickNumber(raw.n_params, raw.num_parameters, cfg.n_params, cfg.num_parameters);
	const vision = raw.vision_config && typeof raw.vision_config === 'object' ? raw.vision_config : null;
	const audio = raw.audio_config && typeof raw.audio_config === 'object' ? raw.audio_config : null;
	const titleMap = {
		gemma4: 'Gemma 4',
		gemma4_text: 'Gemma 4',
		gemma3: 'Gemma 3',
		gemma3_text: 'Gemma 3',
		gemma2: 'Gemma 2',
		gemma: 'Gemma',
		gpt2: 'GPT-2',
		gpt_neo: 'GPT-Neo',
		gptj: 'GPT-J',
		gpt_neox: 'GPT-NeoX',
		llama: 'Llama',
		mistral: 'Mistral',
		mixtral: 'Mixtral',
		qwen2: 'Qwen2',
		qwen3: 'Qwen3',
		phi: 'Phi',
		phi3: 'Phi-3',
		falcon: 'Falcon',
		mpt: 'MPT',
		opt: 'OPT',
		bloom: 'BLOOM',
	};
	const explicitName = [raw.name, raw.model_name, cfg.name, cfg.model_name].find((value) => typeof value === 'string' && value.trim());
	const title = explicitName ? explicitName.trim() : (titleMap[topType] || titleMap[modelType] || titleCase(modelType || topType));
	const architecture = Array.isArray(raw.architectures) && raw.architectures[0]
		? raw.architectures[0]
		: (Array.isArray(cfg.architectures) && cfg.architectures[0] ? cfg.architectures[0] : title);
	return {
		title,
		architecture,
		params,
		modelType,
		layers,
		hidden,
		heads,
		kvHeads,
		headDim,
		globalHeadDim,
		qDim,
		kvDim,
		intermediate,
		vocab,
		context,
		activation,
		normName,
		tie,
		layerTypes,
		slidingLayers,
		fullLayers,
		layerPattern,
		hasPerLayer,
		perLayerHidden,
		perLayerVocab,
		hasQkNorm,
		hasRope,
		partialRope,
		slidingWindow: pickNumber(cfg.sliding_window),
		kvShared: pickNumber(cfg.num_kv_shared_layers),
		numExperts: pickNumber(cfg.num_experts),
		multimodal: Boolean(vision || audio),
		vision,
		audio,
	};
}

function architectureStats(spec) {
	const stats = [];
	if (typeof spec.params === 'number') stats.push(`n_params = ${fmtNumber(spec.params)}`);
	stats.push(`${spec.layers} layers · ${spec.heads} Q heads · ${spec.kvHeads} KV heads`);
	stats.push(`${fmtNumber(spec.hidden)} hidden · ${fmtNumber(spec.vocab)} vocab`);
	if (spec.slidingLayers && spec.fullLayers) stats.push(spec.layerPattern);
	else if (spec.multimodal) stats.push('text backbone · vision + audio');
	return stats;
}

function parseConfigText(text) {
	if (!text || !text.trim()) throw new Error('Paste a config.json first.');
	let raw;
	try {
		raw = JSON.parse(text);
	} catch (error) {
		throw new Error(`Invalid JSON: ${error.message}`);
	}
	return normalizeConfig(raw);
}

function addOp(text, x, y, z = 0.8) {
	const element = document.createElement('div');
	element.className = 'llm-op';
	element.textContent = text;
	const label = new CSS2DObject(element);
	label.position.set(x, y, z);
	label.center.set(0.5, 0.5);
	modelGroup.add(label);
}

function buildArchitectureScene(spec) {
	const flowZ = CUBE_SIZE * 0.5 + 0.03;
	const layerCount = layerMode === 'expanded' ? spec.layers : 1;
	const hidden = spec.hidden;
	const qDim = spec.qDim;
	const kvDim = spec.kvDim;
	const attentionShape = `${spec.heads} Q heads · ${spec.kvHeads} KV heads${spec.slidingWindow ? ` · window ${fmtNumber(spec.slidingWindow)}` : ''}`;
	const qWeightShape = `${fmtNumber(hidden)} × ${fmtNumber(qDim)}`;
	const kvWeightShape = `${fmtNumber(hidden)} × ${fmtNumber(kvDim)}`;
	const qVectorShape = `6 × ${fmtNumber(qDim)}`;
	const kvVectorShape = `6 × ${fmtNumber(kvDim)}`;
	const attentionExtras = [spec.hasQkNorm ? 'QK-Norm' : null, spec.hasRope ? 'RoPE' : null].filter(Boolean).join(' · ');
	const matrixShape = `6 × 6 · ${spec.heads} heads${attentionExtras ? ` · ${attentionExtras}` : ''}`;
	const projectionShape = `${fmtNumber(qDim)} × ${fmtNumber(hidden)}`;
	const mlpUpShape = `${fmtNumber(hidden)} × ${fmtNumber(spec.intermediate)}`;
	const mlpDownShape = `${fmtNumber(spec.intermediate)} × ${fmtNumber(hidden)}`;
	const outputShape = `${fmtNumber(hidden)} × ${fmtNumber(spec.vocab)}`;

	const ranks = [];
	const allNodes = [];

	function addRank(nodes) {
		const rank = { nodes };
		ranks.push(rank);
		for (const node of nodes) allNodes.push(node);
		return rank;
	}

	function blockNode(id, name, kind, options = {}) {
		const dims = options.blockDims || options.weightDims;
		const node = {
			...options,
			id,
			name,
			kind,
			type: 'block',
			labelSpace: options.labelSpace ?? 1.8,
		};
		if (Array.isArray(dims)) {
			const grid = gridForDims(dims[0], dims[1]);
			const aspect = grid.w / grid.h;
			const area = Math.max(grid.w * grid.h, weightArea(dims[0], dims[1]));
			node.w = Math.sqrt(area * aspect);
			node.h = Math.sqrt(area / aspect);
		}
		return node;
	}

	function vectorNode(id, name, labelText, kind, count, vectorDim, shape, key = true) {
		const dims = [count, vectorDim];
		const node = {
			id,
			name,
			labelText,
			kind,
			type: 'vector',
			count,
			vectorDim,
			shape,
			key,
			labelSpace: 1.8,
		};
		const grid = gridForDims(dims[0], dims[1]);
		const aspect = grid.w / grid.h;
		const area = Math.max(grid.w * grid.h, weightArea(dims[0], dims[1]));
		node.w = Math.sqrt(area * aspect);
		node.h = Math.sqrt(area / aspect);
		return node;
	}

	function tokenNode(id, letters) {
		return {
			id,
			type: 'tokens',
			letters,
			w: (letters.length - 1) * 3.4 + 2.7,
			h: 2.2,
			labelSpace: 0.9,
		};
	}

	const inputNode = tokenNode('input', '012345');
	const embedNode = blockNode('embed', 'Token Embedding', 'weight', {
		w: 18,
		h: 4,
		shape: `${fmtNumber(spec.vocab)} × ${fmtNumber(hidden)}`,
		weightDims: [spec.vocab, hidden],
		key: true,
	});
	const tokensNode = vectorNode('tokens', 'Token Vectors', 'Token Vectors', 'processed', 6, hidden, `6 × ${fmtNumber(hidden)}`);
	const pre1Node = blockNode('pre1', `Pre-${spec.normName} 1`, 'processed', {
		w: 10,
		h: 2.6,
		shape: `${fmtNumber(hidden)}`,
		blockDims: [6, hidden],
		key: true,
	});
	const wqNode = blockNode('wq', 'Q Weights', 'weight', {
		w: 7,
		h: 6,
		shape: qWeightShape,
		weightDims: [hidden, qDim],
		labelText: 'W_Q',
		key: true,
	});
	const wkNode = blockNode('wk', 'K Weights', 'weight', {
		w: 7,
		h: 6,
		shape: kvWeightShape,
		weightDims: [hidden, kvDim],
		labelText: 'W_K',
		key: true,
	});
	const wvNode = blockNode('wv', 'V Weights', 'weight', {
		w: 7,
		h: 6,
		shape: kvWeightShape,
		weightDims: [hidden, kvDim],
		labelText: 'W_V',
		key: true,
	});
	const qNode = vectorNode('q', 'Q Vectors', 'Q', 'processed', 6, qDim, qVectorShape);
	const kNode = vectorNode('k', 'K Vectors', 'K', 'processed', 6, kvDim, kvVectorShape);
	const vNode = vectorNode('v', 'V Vectors', 'V', 'processed', 6, kvDim, kvVectorShape);
	const attnNode = blockNode('attn', 'Attention Matrix', 'processed', {
		w: 10,
		h: 7,
		shape: matrixShape,
		labelText: 'QKᵀ/√d',
		blockDims: [6, 6],
		key: true,
		labelSide: 'right',
	});
	const softmaxNode = blockNode('softmax', 'Attention Softmax', 'processed', {
		w: 8,
		h: 3,
		shape: matrixShape,
		labelText: 'softmax',
		blockDims: [6, 6],
		key: true,
	});
	const vweightedNode = vectorNode('vweighted', 'V Weighted', 'A · V', 'processed', 6, qDim, qVectorShape);
	const oprojNode = blockNode('oproj', 'Output Projection', 'weight', {
		w: 7,
		h: 7,
		shape: projectionShape,
		weightDims: [qDim, hidden],
		labelText: 'W_O',
		key: true,
	});
	const attnoutNode = vectorNode('attnout', 'Attention Output', 'Attention Output', 'processed', 6, hidden, `6 × ${fmtNumber(hidden)}`);
	const post1Node = blockNode('post1', `Post-${spec.normName} 1`, 'processed', {
		w: 10,
		h: 2.6,
		shape: `${fmtNumber(hidden)}`,
		blockDims: [6, hidden],
		key: true,
	});
	const pre2Node = blockNode('pre2', `Pre-${spec.normName} 2`, 'processed', {
		w: 10,
		h: 2.6,
		shape: `${fmtNumber(hidden)}`,
		blockDims: [6, hidden],
		key: true,
	});
	const wupNode = blockNode('wup', 'MLP Up', 'weight', {
		w: 9,
		h: 6,
		shape: mlpUpShape,
		weightDims: [hidden, spec.intermediate],
		labelText: 'W_up',
		key: true,
	});
	const actNode = vectorNode('act', 'MLP Activation', spec.activation, 'processed', 6, spec.intermediate, `6 × ${fmtNumber(spec.intermediate)}`);
	const wdownNode = blockNode('wdown', 'MLP Down', 'weight', {
		w: 9,
		h: 6,
		shape: mlpDownShape,
		weightDims: [spec.intermediate, hidden],
		labelText: 'W_down',
		key: true,
	});
	const mlpResultNode = vectorNode('mlpresult', 'MLP Result', 'MLP Result', 'processed', 6, hidden, `6 × ${fmtNumber(hidden)}`);
	const post2Node = blockNode('post2', `Post-${spec.normName} 2`, 'processed', {
		w: 10,
		h: 2.6,
		shape: `${fmtNumber(hidden)}`,
		blockDims: [6, hidden],
		key: true,
	});
	const finalNode = blockNode('final', `Final ${spec.normName}`, 'processed', {
		w: 10,
		h: 2.6,
		shape: `${fmtNumber(hidden)}`,
		blockDims: [6, hidden],
		key: true,
	});
	const headNode = blockNode('head', spec.tie ? 'Tied Output Head' : 'Output Head', 'weight', {
		w: 16,
		h: 5,
		shape: `${outputShape}${spec.tie ? ' · tied' : ''}`,
		weightDims: [hidden, spec.vocab],
		labelText: 'W_vocabᵀ',
		key: true,
	});
	const logitsNode = blockNode('logits', 'Logits', 'processed', {
		w: 12,
		h: 4,
		shape: `${fmtNumber(spec.vocab)}`,
		blockDims: [6, spec.vocab],
		key: true,
	});
	const outsoftmaxNode = blockNode('outsoftmax', 'Output Softmax', 'processed', {
		w: 10,
		h: 3,
		shape: 'vocab distribution',
		labelText: 'softmax',
		blockDims: [6, spec.vocab],
		key: true,
	});
	const outputNode = tokenNode('output', '......');

	const inputRank = addRank([inputNode]);
	const embedRank = addRank([embedNode]);
	const tokenRank = addRank([tokensNode]);
	const pre1Rank = addRank([pre1Node]);
	const qkvWRank = addRank([wqNode, wkNode, wvNode]);
	const qkvVRank = addRank([qNode, kNode, vNode]);
	const attnRank = addRank([attnNode]);
	const softmaxRank = addRank([softmaxNode]);
	const vweightedRank = addRank([vweightedNode]);
	const oprojRank = addRank([oprojNode]);
	const attnoutRank = addRank([attnoutNode]);
	const post1Rank = addRank([post1Node]);
	const pre2Rank = addRank([pre2Node]);
	const mlpRank = addRank([wupNode, actNode, wdownNode]);
	const mlpResultRank = addRank([mlpResultNode]);
	const post2Rank = addRank([post2Node]);
	let perLayerRank = null;
	let perembedNode = null;
	let perlayerNode = null;
	if (spec.hasPerLayer) {
		perembedNode = blockNode('perembed', 'Per-Layer Embedding', 'weight', {
			w: 10,
			h: 4,
			shape: `${fmtNumber(spec.perLayerVocab)} × ${fmtNumber(spec.perLayerHidden)}`,
			weightDims: [spec.perLayerVocab, spec.perLayerHidden],
			labelText: 'Per-Layer Emb.',
			key: true,
			labelBelow: true,
		});
		perlayerNode = vectorNode('perlayer', 'Per-Layer Add', 'Per-Layer Add', 'processed', 6, hidden, `6 × ${fmtNumber(hidden)}`);
		perLayerRank = addRank([perembedNode, perlayerNode]);
		perLayerRank.nodeGap = 34;
	}
	const transformerRanks = [
		pre1Rank,
		qkvWRank,
		qkvVRank,
		attnRank,
		softmaxRank,
		vweightedRank,
		oprojRank,
		attnoutRank,
		post1Rank,
		pre2Rank,
		mlpRank,
		mlpResultRank,
		post2Rank,
	];
	if (perLayerRank) transformerRanks.push(perLayerRank);
	const baseRefs = {
		pre1: pre1Node,
		wq: wqNode,
		wk: wkNode,
		wv: wvNode,
		q: qNode,
		k: kNode,
		v: vNode,
		attn: attnNode,
		softmax: softmaxNode,
		vweighted: vweightedNode,
		oproj: oprojNode,
		attnout: attnoutNode,
		post1: post1Node,
		pre2: pre2Node,
		wup: wupNode,
		act: actNode,
		wdown: wdownNode,
		mlpresult: mlpResultNode,
		post2: post2Node,
		perembed: perembedNode,
		perlayer: perlayerNode,
		exit: perlayerNode || post2Node,
	};
	const layers = [{
		refs: baseRefs,
		ranks: transformerRanks,
		index: 0,
		topRank: pre1Rank,
		bottomRank: perLayerRank || post2Rank,
	}];

	const finalRank = addRank([finalNode]);
	const headRank = addRank([headNode]);
	const logitsRank = addRank([logitsNode]);
	const outsoftmaxRank = addRank([outsoftmaxNode]);
	const outputRank = addRank([outputNode]);

	// Clone the representative transformer block for all remaining layers.
	if (layerCount > 1) {
		const extraRanks = [];
		for (let layerIndex = 1; layerIndex < layerCount; layerIndex++) {
			const suffix = `-L${layerIndex + 1}`;
			const cloneMap = new Map();
			for (const rank of transformerRanks) {
				for (const node of rank.nodes) {
					const clone = { ...node, id: `${node.id}${suffix}`, suppressLabel: true };
					cloneMap.set(node.id, clone);
					allNodes.push(clone);
				}
			}
			const cloneRanks = transformerRanks.map((rank) => ({
				nodes: rank.nodes.map((node) => cloneMap.get(node.id)),
				nodeGap: rank.nodeGap,
			}));
			const cloneRefs = {};
			for (const [key, node] of Object.entries(baseRefs)) {
				cloneRefs[key] = node ? cloneMap.get(node.id) : null;
			}
			const clonedLayer = {
				refs: cloneRefs,
				ranks: cloneRanks,
				index: layerIndex,
				topRank: cloneRanks[0],
				bottomRank: cloneRanks[cloneRanks.length - 1],
			};
			layers.push(clonedLayer);
			extraRanks.push(...cloneRanks);
		}
		const finalIndex = ranks.indexOf(finalRank);
		ranks.splice(finalIndex, 0, ...extraRanks);
	}

	// Relative layout: every rank gets its height from its blocks, every block
	// gets its position from its rank and neighbours.
	const RANK_GAP = 5.5;
	const NODE_GAP = 16;
	let cursor = 0;
	for (const rank of ranks) {
		rank.labelSpace = Math.max(...rank.nodes.map((node) => node.labelSpace ?? (node.type === 'tokens' ? 0.9 : 1.8)));
		rank.height = Math.max(...rank.nodes.map((node) => node.h));
		rank.blockTop = cursor - rank.labelSpace;
		rank.bottom = rank.blockTop - rank.height;
		rank.top = cursor;
		const nodeGap = rank.nodeGap ?? NODE_GAP;
		const width = rank.nodes.reduce((sum, node) => sum + node.w, 0) + nodeGap * (rank.nodes.length - 1);
		rank.left = -width / 2;
		rank.right = width / 2;
		let x = rank.left;
		for (const node of rank.nodes) {
			node.x = x + node.w / 2;
			node.y = rank.blockTop - rank.height / 2;
			node.left = node.x - node.w / 2;
			node.right = node.x + node.w / 2;
			x += node.w + nodeGap;
		}
		cursor = rank.bottom - RANK_GAP;
	}

	function drawNode(node) {
		if (node.type === 'tokens') {
			addTokenRow(node.letters, node.y, null, false);
			return;
		}
		if (node.type === 'vector') {
			addBlock(node.name, node.kind, {
				x: node.x,
				y: node.y,
				w: node.w,
				h: node.h,
				shape: node.shape,
				blockDims: [node.count, node.vectorDim],
				labelText: node.labelText,
				key: node.key,
				label: !node.suppressLabel,
			});
			return;
		}
		addBlock(node.name, node.kind, {
			x: node.x,
			y: node.y,
			w: node.w,
			h: node.h,
			shape: node.shape,
			labelText: node.labelText,
			key: node.key,
			weightDims: node.weightDims,
			blockDims: node.blockDims,
			labelBelow: node.labelBelow,
			labelSide: node.labelSide,
			label: !node.suppressLabel,
		});
	}

	for (const rank of ranks) {
		for (const node of rank.nodes) drawNode(node);
	}

	// Sections are derived from the same rank positions.
	const globalLeft = Math.min(...allNodes.map((node) => node.left));
	const sectionX = globalLeft - 7;
	addSection('Input', sectionX, inputRank.top, inputRank.bottom, 'left');
	addSection('Embedding', sectionX, embedRank.top, tokenRank.bottom, 'left');
	if (layerCount > 1) {
		addSection('Transformer', sectionX, layers[0].topRank.top, layers[0].bottomRank.bottom, 'left');
	} else {
		addSection(`Transformer ×${spec.layers}`, sectionX, layers[0].topRank.top, layers[0].bottomRank.bottom, 'left');
	}
	addSection('Output', sectionX, finalRank.top, outputRank.bottom, 'left');

	function connect(from, to, color = COLORS.flow, opacity = 0.8) {
		addArrow(
			[from.x, from.y - from.h / 2, flowZ],
			[to.x, to.y + to.h / 2, flowZ],
			color,
			opacity
		);
	}

	function wireLayer(layer, incoming) {
		const r = layer.refs;
		connect(incoming, r.pre1, COLORS.processed, 0.85);

		// Q/K/V projections.
		connect(r.pre1, r.wq, COLORS.flow, 0.75);
		connect(r.pre1, r.wk, COLORS.flow, 0.75);
		connect(r.pre1, r.wv, COLORS.flow, 0.75);
		connect(r.wq, r.q, COLORS.flow, 0.72);
		connect(r.wk, r.k, COLORS.flow, 0.72);
		connect(r.wv, r.v, COLORS.flow, 0.72);
		const qkvSources = [r.q, r.k, r.v];
		const sourceBottom = Math.min(...qkvSources.map((node) => node.y - node.h / 2));
		const attentionTop = r.attn.y + r.attn.h / 2;
		const convergeY = Math.max(attentionTop + 1.0, sourceBottom - 2.6);
		const converge = new THREE.Vector3(r.attn.x, convergeY, flowZ);
		for (const node of qkvSources) {
			addElbowLine(
				[node.x, node.y - node.h / 2, flowZ],
				[converge.x, converge.y, flowZ],
				COLORS.flow,
				0.72
			);
		}
		addArrow(
			[converge.x, converge.y, flowZ],
			[r.attn.x, r.attn.y + r.attn.h / 2, flowZ],
			COLORS.flow,
			0.8
		);

		// Attention arithmetic.
		connect(r.attn, r.softmax, COLORS.flow, 0.75);
		connect(r.softmax, r.vweighted, COLORS.flow, 0.75);
		connect(r.vweighted, r.oproj, COLORS.flow, 0.75);
		connect(r.oproj, r.attnout, COLORS.flow, 0.75);
		connect(r.attnout, r.post1, COLORS.processed, 0.85);

		if (layer.index === 0) {
			if (attentionExtras) addOp(attentionExtras, layer.ranks[2].left - 4, r.q.y, 0.8);
			addOp('+', 0, (r.attnout.y - r.attnout.h / 2 + r.post1.y + r.post1.h / 2) / 2, 0.8);
		}

		// MLP.
		connect(r.post1, r.pre2, COLORS.processed, 0.85);
		connect(r.pre2, r.wup, COLORS.flow, 0.75);
		addArrow(
			[r.wup.x + r.wup.w / 2, r.wup.y, flowZ],
			[r.act.x - r.act.w / 2, r.act.y, flowZ],
			COLORS.flow,
			0.75
		);
		addArrow(
			[r.act.x + r.act.w / 2, r.act.y, flowZ],
			[r.wdown.x - r.wdown.w / 2, r.wdown.y, flowZ],
			COLORS.flow,
			0.75
		);
		connect(r.wdown, r.mlpresult, COLORS.flow, 0.75);
		connect(r.mlpresult, r.post2, COLORS.processed, 0.85);
		if (layer.index === 0) {
			addOp('+', 0, (r.mlpresult.y - r.mlpresult.h / 2 + r.post2.y + r.post2.h / 2) / 2, 0.8);
		}

		// Optional per-layer embedding.
		if (r.perlayer) {
			connect(r.post2, r.perlayer, COLORS.processed, 0.8);
			addArrow(
				[r.perembed.x + r.perembed.w / 2, r.perembed.y, flowZ],
				[r.perlayer.x - r.perlayer.w / 2, r.perlayer.y, flowZ],
				COLORS.flow,
				0.75
			);
			if (layer.index === 0) addOp('⊕ layer', (r.perembed.right + r.perlayer.left) / 2, r.perlayer.y, 0.8);
			return r.perlayer;
		}
		return r.post2;
	}

	// Input → embedding → token vectors, then every transformer layer.
	connect(inputNode, embedNode, COLORS.processed, 0.85);
	connect(embedNode, tokensNode, COLORS.processed, 0.85);
	let previous = tokensNode;
	for (const layer of layers) {
		previous = wireLayer(layer, previous);
	}
	connect(previous, finalNode, COLORS.processed, 0.85);
	connect(finalNode, headNode, COLORS.flow, 0.8);
	connect(headNode, logitsNode, COLORS.flow, 0.8);
	connect(logitsNode, outsoftmaxNode, COLORS.flow, 0.8);
	connect(outsoftmaxNode, outputNode, COLORS.processed, 0.85);
}


function skeletonBlockSize(shape) {
	const dims = Array.isArray(shape) && shape.length ? shape : [1];
	let rows;
	let cols;
	if (dims.length === 1) {
		rows = 1;
		cols = dims[0];
	} else if (dims.length === 2) {
		rows = dims[0];
		cols = dims[1];
	} else {
		rows = dims.slice(0, -1).reduce((product, value) => product * value, 1);
		cols = dims[dims.length - 1];
	}
	rows = Math.max(1, rows);
	cols = Math.max(1, cols);
	return {
		w: THREE.MathUtils.clamp(3.2 + Math.log2(cols + 1) * 1.05, 4, 9.5),
		h: THREE.MathUtils.clamp(1.9 + Math.log2(rows + 1) * 1.05, 2.2, 6.8),
	};
}

function headStackDepth(item) {
	if (!item || !item.headInfo) return HEAD_STACK_DEPTH;
	return Math.max(HEAD_STACK_DEPTH, item.headInfo.slabs * 0.45);
}

function headStackZ(item, index) {
	if (!item || !item.headInfo) return 0.6;
	const depth = headStackDepth(item);
	const step = depth / item.headInfo.slabs;
	return -depth / 2 + (index + 0.5) * step;
}

function addSkeletonSkipArrow(source, target, sourceZ, targetZ, opacity, lane = 0, color = COLORS.flow, depthTest = true, thickness = 0.075) {
	const xOut = Math.max(source.x + source.w / 2, target.x + target.w / 2) + 5 + lane * 1.7;
	const from = new THREE.Vector3(source.x + source.w / 2, source.y, sourceZ);
	const to = new THREE.Vector3(target.x + target.w / 2, target.y, targetZ);
	const controlA = new THREE.Vector3(xOut, from.y, sourceZ);
	const controlB = new THREE.Vector3(xOut, to.y, targetZ);
	const curve = new THREE.CubicBezierCurve3(from, controlA, controlB, to);
	const direction = curve.getTangentAt(1).normalize();
	const headHeight = 0.46;
	const tip = to.clone();
	const tubeEnd = tip.clone().addScaledVector(direction, -headHeight);
	const tubeCurve = new THREE.CubicBezierCurve3(from, controlA, controlB, tubeEnd);
	const material = new THREE.MeshBasicMaterial({
		color,
		transparent: true,
		opacity,
		depthWrite: false,
		depthTest,
	});
	const tube = new THREE.Mesh(new THREE.TubeGeometry(tubeCurve, 28, thickness, 4, false), material);
	modelGroup.add(tube);
	const head = new THREE.Mesh(new THREE.ConeGeometry(color === COLORS.flow ? 0.15 : 0.22, headHeight, 8), material);
	head.position.copy(tip).addScaledVector(direction, -headHeight / 2);
	head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
	modelGroup.add(head);
}

function addRoutedArrow(points, color = 0xa9c6e8, opacity = 0.5, thickness = 0.08, headHeight = 0.42, headRadius = 0.16, flowKey = null) {
	if (!points || points.length < 2) return;
	const vectors = points.map((point) => new THREE.Vector3(point[0], point[1], point[2] ?? 0));
	const tip = vectors[vectors.length - 1];
	const previous = vectors[vectors.length - 2];
	const direction = tip.clone().sub(previous);
	if (direction.lengthSq() < 0.0001) return;
	direction.normalize();
	const tubeEnd = tip.clone().addScaledVector(direction, -headHeight);
	vectors[vectors.length - 1] = tubeEnd;
	const path = new THREE.CatmullRomCurve3(vectors, false, 'centripetal');
	const material = new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
	const tube = new THREE.Mesh(new THREE.TubeGeometry(path, 32, thickness, 4, false), material);
	modelGroup.add(tube);
	if (flowKey) registerFlowEdge(flowKey, material, path);
	const head = new THREE.Mesh(new THREE.ConeGeometry(headRadius, headHeight, 8), material);
	head.position.copy(tip).addScaledVector(direction, -headHeight / 2);
	head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
	modelGroup.add(head);
	return { curve: path, material };
}

class MinHeap {
	constructor() { this.items = []; }
	push(item) {
		const items = this.items;
		items.push(item);
		let index = items.length - 1;
		while (index > 0) {
			const parent = (index - 1) >> 1;
			if (items[parent].priority <= item.priority) break;
			items[index] = items[parent];
			index = parent;
		}
		items[index] = item;
	}
	pop() {
		const items = this.items;
		if (!items.length) return null;
		const top = items[0];
		const last = items.pop();
		if (items.length && last) {
			items[0] = last;
			let index = 0;
			while (true) {
				const left = index * 2 + 1;
				const right = left + 1;
				let smallest = index;
				if (left < items.length && items[left].priority < items[smallest].priority) smallest = left;
				if (right < items.length && items[right].priority < items[smallest].priority) smallest = right;
				if (smallest === index) break;
				[items[index], items[smallest]] = [items[smallest], items[index]];
				index = smallest;
			}
		}
		return top;
	}
	get length() { return this.items.length; }
}

function createRouter(items) {
	const step = 3.0;
	const margin = 1.6;
	const pad = 22;
	let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
	for (const item of items) {
		minX = Math.min(minX, item.x - item.w / 2);
		maxX = Math.max(maxX, item.x + item.w / 2);
		minY = Math.min(minY, item.y - item.h / 2);
		maxY = Math.max(maxY, item.y + item.h / 2);
	}
	minX -= pad; maxX += pad; minY -= pad; maxY += pad;
	const cols = Math.max(2, Math.ceil((maxX - minX) / step) + 1);
	const rows = Math.max(2, Math.ceil((maxY - minY) / step) + 1);
	const blocked = new Uint8Array(cols * rows);
	const usage = new Uint16Array(cols * rows);
	const indexOf = (x, y) => {
		const cx = Math.round((x - minX) / step);
		const cy = Math.round((y - minY) / step);
		return { cx: Math.min(cols - 1, Math.max(0, cx)), cy: Math.min(rows - 1, Math.max(0, cy)) };
	};
	const idOf = (cx, cy) => cy * cols + cx;
	const insideBlocked = (cx, cy) => cx < 0 || cy < 0 || cx >= cols || cy >= rows || blocked[idOf(cx, cy)] === 1;

	for (const item of items) {
		const left = item.x - item.w / 2 - margin;
		const right = item.x + item.w / 2 + margin;
		const top = item.y + item.h / 2 + margin;
		const bottom = item.y - item.h / 2 - margin;
		const a = indexOf(left, top);
		const b = indexOf(right, bottom);
		for (let cy = Math.min(a.cy, b.cy); cy <= Math.max(a.cy, b.cy); cy++) {
			for (let cx = Math.min(a.cx, b.cx); cx <= Math.max(a.cx, b.cx); cx++) {
				blocked[idOf(cx, cy)] = 1;
			}
		}
	}

	function nearestFree(x, y) {
		const base = indexOf(x, y);
		if (!insideBlocked(base.cx, base.cy)) return base;
		for (let radius = 1; radius < 14; radius++) {
			for (let dx = -radius; dx <= radius; dx++) {
				for (let dy = -radius; dy <= radius; dy++) {
					if (Math.abs(dx) !== radius && Math.abs(dy) !== radius) continue;
					const cx = base.cx + dx;
					const cy = base.cy + dy;
					if (!insideBlocked(cx, cy)) return { cx, cy };
				}
			}
		}
		return base;
	}

	function route(source, target) {
		const start = { x: source.x, y: source.y - source.h / 2 - 1.4 };
		const end = { x: target.x, y: target.y + target.h / 2 + 1.4 };
		const startCell = nearestFree(start.x, start.y);
		const endCell = nearestFree(end.x, end.y);
		const startId = idOf(startCell.cx, startCell.cy);
		const endId = idOf(endCell.cx, endCell.cy);
		const gScore = new Float32Array(cols * rows).fill(Infinity);
		const came = new Int32Array(cols * rows).fill(-1);
		const closed = new Uint8Array(cols * rows);
		gScore[startId] = 0;
		const heap = new MinHeap();
		heap.push({ id: startId, cx: startCell.cx, cy: startCell.cy, priority: Math.abs(startCell.cx - endCell.cx) + Math.abs(startCell.cy - endCell.cy) });
		while (heap.length) {
			const current = heap.pop();
			if (!current || closed[current.id]) continue;
			if (current.id === endId) break;
			closed[current.id] = 1;
			const neighbors = [
				[current.cx + 1, current.cy],
				[current.cx - 1, current.cy],
				[current.cx, current.cy + 1],
				[current.cx, current.cy - 1],
			];
			for (const [cx, cy] of neighbors) {
				if (insideBlocked(cx, cy)) continue;
				const id = idOf(cx, cy);
				if (closed[id]) continue;
				const congestion = Math.min(usage[id] * 0.14, 5);
				const tentative = gScore[current.id] + 1 + congestion;
				if (tentative < gScore[id]) {
					gScore[id] = tentative;
					came[id] = current.id;
					const heuristic = Math.abs(cx - endCell.cx) + Math.abs(cy - endCell.cy);
					heap.push({ id, cx, cy, priority: tentative + heuristic });
				}
			}
		}
		if (came[endId] < 0 && startId !== endId) return null;
		const cells = [];
		let cursor = endId;
		while (cursor >= 0) {
			const cx = cursor % cols;
			const cy = Math.floor(cursor / cols);
			cells.push({ x: minX + cx * step, y: minY + cy * step });
			if (cursor === startId) break;
			cursor = came[cursor];
		}
		cells.reverse();
		// Prefer lanes that do not overlap previous arrows.
		for (const cell of cells) {
			const { cx, cy } = indexOf(cell.x, cell.y);
			const id = idOf(cx, cy);
			usage[id] = Math.min(65535, usage[id] + 1);
		}
		const points = [{ x: start.x, y: start.y }, ...cells, { x: end.x, y: end.y }];
		const simplified = [points[0]];
		for (let index = 1; index < points.length - 1; index++) {
			const prev = simplified[simplified.length - 1];
			const current = points[index];
			const next = points[index + 1];
			const sameX = Math.abs(prev.x - current.x) < 0.01 && Math.abs(current.x - next.x) < 0.01;
			const sameY = Math.abs(prev.y - current.y) < 0.01 && Math.abs(current.y - next.y) < 0.01;
			if (sameX || sameY) continue;
			simplified.push(current);
		}
		simplified.push(points[points.length - 1]);
		return simplified;
	}

	return { route };
}

function addPathArrow(points, color = 0xa9c6e8, opacity = 0.5, thickness = 0.1, headHeight = 0.45, headRadius = 0.18, flowKey = null) {
	if (!points || points.length < 2) return;
	const vectors = points.map((point) => new THREE.Vector3(point[0], point[1], point[2] ?? 0));
	const tip = vectors[vectors.length - 1];
	const previous = vectors[vectors.length - 2];
	const direction = tip.clone().sub(previous);
	if (direction.lengthSq() < 0.0001) return;
	direction.normalize();
	const tubeEnd = tip.clone().addScaledVector(direction, -headHeight);
	vectors[vectors.length - 1] = tubeEnd;
	const path = new THREE.CurvePath();
	for (let index = 0; index < vectors.length - 1; index++) path.add(new THREE.LineCurve3(vectors[index], vectors[index + 1]));
	const material = new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
	const tube = new THREE.Mesh(new THREE.TubeGeometry(path, 32, thickness, 4, false), material);
	modelGroup.add(tube);
	if (flowKey) registerFlowEdge(flowKey, material, path);
	const head = new THREE.Mesh(new THREE.ConeGeometry(headRadius, headHeight, 8), material);
	head.position.copy(tip).addScaledVector(direction, -headHeight / 2);
	head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
	modelGroup.add(head);
}

function addWeightArrow(weight, target) {
	if (!weight || !target) return;
	const direction = target.x >= weight.x ? 1 : -1;
	addRoutedArrow([
		[weight.x + (weight.w / 2) * direction, weight.y, (weight.z || 0) + 0.55],
		[target.x - (target.w / 2) * direction, target.y, (target.z || 0) + 0.55],
	], 0xd7b98f, 0.36, 0.055, 0.28, 0.12);
}

function addSkeletonEdge(source, target, isWeight = false, flowKey = null, route = null) {
	if (!source || !target) return;
	const sourceHeads = source.headInfo ? source.headInfo.slabs : 1;
	const targetHeads = target.headInfo ? target.headInfo.slabs : 1;
	const bothHeads = Boolean(source.headInfo && target.headInfo);
	const count = (expandAllHeads && bothHeads) ? Math.max(1, Math.min(sourceHeads, targetHeads)) : 1;
	for (let index = 0; index < count; index++) {
		const sourceIndex = source.headInfo
			? (count === 1 ? Math.floor(sourceHeads / 2) : Math.round((index / (count - 1)) * (sourceHeads - 1)))
			: 0;
		const targetIndex = target.headInfo
			? (count === 1 ? Math.floor(targetHeads / 2) : Math.round((index / (count - 1)) * (targetHeads - 1)))
			: 0;
		const sourceZ = (source.z || 0) + (source.headInfo ? headStackZ(source, sourceIndex) : 0.6);
		const targetZ = (target.z || 0) + (target.headInfo ? headStackZ(target, targetIndex) : 0.6);
		if (route && route.length > 1) {
			const points3 = route.map((point, pointIndex) => {
				const ratio = pointIndex / (route.length - 1);
				return [point.x, point.y, sourceZ + (targetZ - sourceZ) * ratio];
			});
			addPathArrow(points3, 0xa9c6e8, count > 1 ? 0.42 : 0.55, count > 1 ? 0.06 : 0.1, 0.45, 0.18, flowKey);
		} else if (Math.abs(target.x - source.x) < 0.2) {
			addRoutedArrow([
				[source.x, source.y - source.h / 2, sourceZ],
				[target.x, target.y + target.h / 2, targetZ],
			], 0xa9c6e8, 0.5, 0.1, 0.45, 0.18, flowKey);
		} else {
			const laneY = Math.min(source.y - source.h / 2 - 1.2, Math.max(target.y + target.h / 2 + 1.6, (source.y + target.y) / 2));
			addRoutedArrow([
				[source.x, source.y - source.h / 2, sourceZ],
				[source.x, laneY, sourceZ],
				[target.x, laneY, targetZ],
				[target.x, target.y + target.h / 2, targetZ],
			], 0xa9c6e8, 0.5, 0.1, 0.45, 0.18, flowKey);
		}
	}
}

function addResidualArrow(source, target, sourceColumn, targetColumn, flowKey = null) {
	if (!source || !target || !sourceColumn || !targetColumn) return;
	const z = HEAD_STACK_DEPTH / 2 + 0.35;
	const gapX = (sourceColumn.right + targetColumn.left) / 2;
	const targetEdgeX = target.x - target.w / 2;
	const from = new THREE.Vector3(source.x + source.w / 2, source.y, z);
	const to = new THREE.Vector3(targetEdgeX, target.y, z);
	const points = [
		from,
		new THREE.Vector3(gapX, source.y, z),
		new THREE.Vector3(gapX, target.y, z),
		to,
	];
	const curve = new THREE.CatmullRomCurve3(points, false, 'catmullrom', 0.05);
	const direction = curve.getTangentAt(1).normalize();
	const headHeight = 0.48;
	const tip = to.clone();
	const tubeEnd = tip.clone().addScaledVector(direction, -headHeight);
	const tubePoints = points.slice(0, -1);
	tubePoints.push(tubeEnd);
	const tubeCurve = new THREE.CatmullRomCurve3(tubePoints, false, 'catmullrom', 0.05);
	const material = new THREE.MeshBasicMaterial({
		color: 0x38bdf8,
		transparent: true,
		opacity: 0.65,
		depthWrite: false,
	});
	const tube = new THREE.Mesh(new THREE.TubeGeometry(tubeCurve, 36, 0.12, 4, false), material);
	modelGroup.add(tube);
	if (flowKey) registerFlowEdge(flowKey, material, tubeCurve);
	const head = new THREE.Mesh(new THREE.ConeGeometry(0.18, headHeight, 8), material);
	head.position.copy(tip).addScaledVector(direction, -headHeight / 2);
	head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
	modelGroup.add(head);
}

function skeletonShortLabel(node) {
	const label = String(node.label || node.id).replace(/^Layer \d+ · /, '');
	const labels = {
		'Token embedding lookup': 'Token',
		'Position embedding lookup': 'Pos',
		'Embedding add': 'Embed +',
		'LayerNorm 1': 'LN1',
		'LayerNorm 2': 'LN2',
		'QKV projection': 'QKV',
		'Q slice': 'Q',
		'K slice': 'K',
		'V slice': 'V',
		'Q heads': 'Q h',
		'K heads': 'K h',
		'V heads': 'V h',
		'QKᵀ dot products': 'QKᵀ',
		'Scale 1/√d': 'scale',
		'Causal mask': 'mask',
		'Attention softmax': 'softmax',
		'A · V': 'A·V',
		'Concat heads': 'concat',
		'Attention output projection': 'attn out',
		'Attention residual': 'attn +',
		'MLP up': 'up',
		'GELU': 'GELU',
		'MLP down': 'down',
		'MLP residual': 'mlp +',
		'Final LayerNorm': 'final LN',
		'LM head': 'LM head',
		'Output softmax': 'softmax',
		'Argmax': 'argmax',
		'Pre-attn RMSNorm': 'pre-attn',
		'Post-attn RMSNorm': 'post-attn',
		'Pre-FFN RMSNorm': 'pre-ffn',
		'Post-FFN RMSNorm': 'post-ffn',
		'Q projection': 'Q proj',
		'K projection': 'K proj',
		'V projection': 'V proj',
		'Q RMSNorm': 'Q norm',
		'K RMSNorm': 'K norm',
		'V RMSNorm': 'V norm',
		'Q RoPE': 'Q rope',
		'K RoPE': 'K rope',
		'Repeat K heads': 'K rep',
		'Repeat V heads': 'V rep',
		'Attn output': 'O proj',
		'Gate projection': 'Gate',
		'Up projection': 'Up',
		'Down projection': 'Down',
		'Final RMSNorm': 'Final norm',
		'Logit softcap': 'Softcap',
		'PLE inject': 'PLE',
		'Shared K': 'K cache',
		'Shared V': 'V cache',
		'Sliding attention residual in': 'Sliding residual in',
		'Full attention residual in': 'Full residual in',
		'KV-shared · Q-only residual in': 'Shared residual in',
		'Q down-projection': 'Q down',
		'Q up-projection': 'Q up',
		'KV latent projection': 'KV latent',
		'KV RMSNorm': 'KV norm',
		'Attention RMSNorm': 'Attn norm',
		'Output up-projection': 'O up',
		'Grouped output A': 'O group A',
		'Group into 8': 'Group 8',
		'Flatten groups': 'Flatten',
		'Shared expert gate': 'Sh gate',
		'Shared expert up': 'Sh up',
		'Shared expert down': 'Sh down',
		'MoE router': 'Router',
		'sqrtsoftplus + top-6': 'Top-6',
		'384 routed experts · top-6': 'Experts',
		'Routed + shared expert': 'MoE +',
		'Compressed source + indexer': 'Compressed source',
		'Compressed consumer': 'Compressed consumer',
		'Sliding + Engram': 'Sliding + Engram',
	};
	return labels[label] || label;
}

function addSkeletonCrossArrow(source, target, flowKey = null) {
	if (!source || !target) return;
	const sourceRight = source.x + source.w / 2;
	const targetLeft = target.x - target.w / 2;
	const gapX = (sourceRight + targetLeft) / 2;
	const z = 0.6;
	addRoutedArrow([
		[sourceRight, source.y, z],
		[gapX, source.y, z],
		[gapX, target.y, z],
		[targetLeft, target.y, z],
	], 0xa9c6e8, 0.5, 0.09, 0.42, 0.16, flowKey);
}

function skeletonDetails(node, isWeight = false, tensorInfo = null) {
	const attrs = (node && node.attrs) || {};
	const label = (node && node.label) || 'Operation';
	const weightShape = tensorInfo && tensorInfo.shape ? `[${tensorInfo.shape.join(', ')}]` : '';
	if (isWeight) {
		return {
			description: `The learned parameter matrix for ${label}. Skeleton mode shows its shape only, not its values.`,
			formula: weightShape ? `W ∈ R${weightShape}` : 'W = learned parameter',
			meta: 'Fixed parameter · values omitted',
		};
	}
	const inputFeatures = attrs.input_features;
	const outputFeatures = attrs.output_features;
	const headCount = attrs.heads;
	const headDim = attrs.head_dim;
	const factor = attrs.factor;
	const epsilon = attrs.epsilon;
	const details = {
		kind: 'Operation',
		description: label,
		formula: '',
		meta: '',
	};
	switch (node.op) {
		case 'embedding_lookup':
			details.description = 'Gathers one learned embedding row for each token id. This is a lookup, not a matrix multiplication.';
			details.formula = 'E[token_ids]';
			details.meta = `${attrs.vocab_size ? `${Number(attrs.vocab_size).toLocaleString()} vocab × ` : ''}${attrs.embedding_dim || 'embedding'} channels`;
			break;
		case 'input':
			details.description = 'The residual-stream tensor entering this representative layer. It stands in for the output of the previous layer.';
			details.formula = 'x = residual_stream';
			break;
		case 'cache_read':
			details.description = 'Reads K or V from an earlier layer. Gemma 4 shared-KV layers compute queries only and reuse cached keys/values.';
			details.formula = 'K, V = shared_cache[layer]';
			break;
		case 'add':
			details.description = 'Adds two tensors elementwise. Every element is combined with the corresponding element in the other tensor.';
			details.formula = 'y = a + b';
			break;
		case 'layernorm':
			details.description = 'Normalizes each token vector to zero mean and unit variance, then applies a learned scale and bias.';
			details.formula = `y = (x - mean(x)) / sqrt(var(x) + ${epsilon ?? 'ε'}) * γ + β`;
			details.meta = epsilon ? `ε = ${epsilon}` : '';
			break;
		case 'rmsnorm':
			details.description = 'Normalizes each token vector by its root mean square, then applies a learned per-channel scale. Unlike LayerNorm, it does not subtract the mean.';
			details.formula = `y = x / sqrt(mean(x²) + ${epsilon ?? 'ε'}) * γ`;
			details.meta = epsilon ? `ε = ${epsilon}` : '';
			break;
		case 'linear':
			details.description = label.includes('Q') || label.includes('K') || label.includes('V')
				? 'Projects each token vector into query, key, or value space using a learned matrix.'
				: label.includes('LM head')
					? 'Projects the final hidden state into one logit per vocabulary token.'
					: 'Applies a learned linear projection to every token vector. This is the matrix multiplication shown as @.';
			details.formula = 'Y = X @ Wᵀ';
			details.meta = (Number.isFinite(inputFeatures) && Number.isFinite(outputFeatures))
				? `${inputFeatures} → ${outputFeatures} channels`
				: '';
			break;
		case 'slice':
			details.description = 'Selects a contiguous channel range from the fused QKV tensor. The three slices become the query, key, and value tensors.';
			details.formula = 'Q, K, V = split(QKV, axis=1)';
			details.meta = attrs.start !== undefined ? `channels ${attrs.start}–${attrs.stop}` : '';
			break;
		case 'reshape_heads':
			details.description = 'Splits the channel dimension into independent attention heads. Each head gets its own slice of the vector.';
			details.formula = `[T, ${headCount || 'H'} × ${headDim || 'D'}] → [${headCount || 'H'}, T, ${headDim || 'D'}]`;
			details.meta = headCount && headDim ? `${headCount} heads · head dim ${headDim}` : '';
			break;
		case 'repeat_kv':
			details.description = 'Repeats grouped key/value heads so there is one K/V head per query head. This is how grouped-query attention (GQA) matches shapes.';
			details.formula = `K, V: ${attrs.groups || 'G'} KV heads → ${headCount || 'H'} query heads`;
			details.meta = attrs.groups ? `${attrs.groups} query heads share each KV head` : '';
			break;
		case 'qk_dot':
			details.description = 'For every attention head, computes the dot product between each query vector and each key vector. The result is the attention score matrix before scaling and masking.';
			details.formula = 'S_h = Q_h @ K_hᵀ';
			details.meta = headCount && headDim ? `${headCount} heads · head dim ${headDim}` : '';
			break;
		case 'scale':
			details.description = 'Scales the attention logits by 1/√head_dim. This keeps the softmax from becoming too peaked as head size grows.';
			details.formula = `S' = S × ${factor ?? '1/√d'}`;
			details.meta = factor ? `factor = ${Number(factor).toFixed(4)}` : '';
			break;
		case 'causal_mask':
			details.description = attrs.sliding_window
				? `Masks future positions and limits each query to the previous ${attrs.sliding_window} tokens. This is the sliding-window attention pattern.`
				: 'Masks future positions so a token can only attend to itself and earlier tokens.';
			details.formula = attrs.sliding_window
				? `S'ᵢⱼ = -∞ if j > i or i-j ≥ ${attrs.sliding_window}`
				: 'S′ᵢⱼ = -∞ if j > i';
			details.meta = attrs.sliding_window ? `window = ${attrs.sliding_window}` : 'causal';
			break;
		case 'softmax':
			details.description = 'Exponentiates each row of attention scores and normalizes by the row sum, producing attention weights that sum to 1.';
			details.formula = 'A = exp(S - max(S)) / Σ exp(S - max(S))';
			break;
		case 'weighted_values':
			details.description = 'Uses the attention weights to mix value vectors. Each output token is a weighted average of the values it is allowed to attend to.';
			details.formula = 'O_h = A_h @ V_h';
			break;
		case 'concat_heads':
			details.description = 'Concatenates the independently computed head outputs back into one vector per token.';
			details.formula = 'O = concat(O_1, …, O_H)';
			break;
		case 'residual_add':
			details.description = 'Adds an operation output back into the residual stream. This shortcut carries information across layers and stabilizes gradients.';
			details.formula = 'x′ = x + f(x)';
			break;
		case 'gelu':
			details.description = 'Applies the GELU activation to each MLP channel. Positive values pass through; values near zero are smoothly suppressed.';
			details.formula = '0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))';
			details.meta = attrs.approximation ? `approximation = ${attrs.approximation}` : '';
			break;
		case 'multiply':
			details.description = 'Multiplies the GELU(gate) tensor by the up-projection tensor elementwise. This is the GeGLU gating operation.';
			details.formula = 'y = GELU(gate) ⊙ up';
			break;
		case 'rope':
			details.description = 'Rotates query/key channels by angles determined by token position, injecting relative position information.';
			details.formula = 'q, k = rotate(q, k; position)';
			details.meta = attrs.theta ? `θ = ${Number(attrs.theta).toLocaleString()}` : '';
			break;
		case 'per_layer_embedding':
			details.description = 'Injects a layer-specific embedding into the residual stream. Gemma 4 uses a gated per-layer embedding (PLE) for each decoder layer.';
			details.formula = 'x′ = x + W_out (gate ⊙ PLE)';
			details.meta = attrs.per_layer_dim ? `PLE dim = ${attrs.per_layer_dim}` : '';
			break;
		case 'softcap':
			details.description = 'Squashes the logits with tanh so extremely large logits cannot dominate the output distribution.';
			details.formula = `logits = tanh(logits / ${attrs.softcap || 30}) × ${attrs.softcap || 30}`;
			details.meta = attrs.softcap ? `cap = ${attrs.softcap}` : '';
			break;
		case 'argmax':
			details.description = 'Chooses the token with the highest probability.';
			details.formula = 'token = argmax(probabilities)';
			break;
		case 'expand_copies':
			details.description = 'Expands the embedding into multiple residual-stream copies used by Hyper-Connections.';
			details.formula = `x_hc = repeat(x, ${attrs.copies || 4})`;
			break;
		case 'hc_pre':
			details.description = 'Hyper-Connections collapse several residual copies into one sublayer input using learned, token-dependent mixing coefficients.';
			details.formula = 'x_sub = Σ pre_mix_h · x_h';
			details.meta = attrs.copies ? `${attrs.copies} residual copies` : '';
			break;
		case 'hc_post':
			details.description = 'Hyper-Connections expand the sublayer output and mix it back into the residual copies via a learned combination matrix.';
			details.formula = 'x′_h = post_h · y + Σ comb_hj · x_j';
			details.meta = attrs.copies ? `${attrs.copies} residual copies` : '';
			break;
		case 'compress_pool':
			details.description = 'Pools consecutive tokens into one compressed KV latent. A learned softmax gate weights the tokens in each group.';
			details.formula = 'latent = Σ softmax(score) ⊙ kv';
			details.meta = attrs.compress_ratio ? `compress ratio = ${attrs.compress_ratio}` : '';
			break;
		case 'sparse_attention':
			details.description = 'Attends over the sliding-window KV plus selected compressed KV positions. The indexer chooses which compressed positions each query can see.';
			details.formula = 'O = softmax(QKᵀ / √d) V';
			details.meta = attrs.window ? `window ${attrs.window} · top-k ${attrs.index_topk}` : '';
			break;
		case 'concat_kv':
			details.description = 'Concatenates the local sliding-window KV with the compressed KV positions into one attention key/value table.';
			details.formula = 'KV = concat(KV_window, KV_compressed)';
			details.meta = attrs.compress_ratio ? `compress ratio = ${attrs.compress_ratio}` : 'window only';
			break;
		case 'topk':
			details.description = 'Keeps the highest-scoring experts or compressed positions for each token.';
			details.formula = `top-k scores`;
			details.meta = attrs.top_k || attrs.topk ? `k = ${attrs.top_k || attrs.topk}` : '';
			break;
		case 'moe_experts':
			details.description = 'Routes each token to a small set of expert SwiGLU FFNs. Only the selected experts execute; the rest are skipped.';
			details.formula = 'y = Σ g_i · Expert_i(x)';
			details.meta = attrs.experts ? `${attrs.experts} experts · top-${attrs.active}` : '';
			break;
		case 'swiglu':
			details.description = 'The shared-expert SwiGLU: SiLU(gate) multiplied elementwise by the up projection, then projected down.';
			details.formula = 'y = down(SiLU(gate) ⊙ up)';
			break;
		case 'reshape_groups':
			details.description = 'Splits the concatenated attention output into groups before the grouped low-rank output projection.';
			details.formula = 'heads → groups × group_input';
			details.meta = attrs.groups ? `${attrs.groups} groups` : '';
			break;
		case 'engram_lookup':
			details.description = 'Looks up n-gram hash embeddings and gates them against the current residual stream. Engram adds token-history information beyond the attention context.';
			details.formula = 'v = W_kv · Embed(hash_ids)';
			details.meta = attrs.max_ngram_size ? `max n-gram = ${attrs.max_ngram_size}` : '';
			break;
		case 'engram_add':
			details.description = 'Adds the gated Engram value into the residual stream. This occurs only at selected layers.';
			details.formula = 'x′ = x + gate ⊙ v';
			break;
		default:
			details.description = `${label} performs the ${node.op || 'recorded'} operation on the incoming tensor.`;
			details.formula = attrs.operation || '';
			break;
	}
	const headInfo = tensorInfo && Array.isArray(tensorInfo.shape) ? skeletonHeadInfo(node, tensorInfo.shape) : null;
	if (headInfo && headInfo.heads > 16) {
		details.meta = headInfo.grouped
			? `${headInfo.heads} heads · ${headInfo.slabs} groups of ${headInfo.groupSize}`
			: `${headInfo.heads} heads · expanded individually`;
	}
	return details;
}

const HEAD_STACK_DEPTH = 4.4;
const HEAD_OPS = new Set([
	'reshape_heads', 'repeat_kv', 'qk_dot', 'scale', 'causal_mask',
	'softmax', 'weighted_values',
]);

function skeletonHeadInfo(node, shape) {
	if (!node || !Array.isArray(shape) || shape.length !== 3) return null;
	const attrs = node.attrs || {};
	let axis = -1;
	let heads = 0;
	if (Number.isFinite(attrs.head_axis)) {
		axis = attrs.head_axis;
		heads = shape[axis];
	} else if (Number.isFinite(attrs.heads) && shape[0] === attrs.heads) {
		axis = 0;
		heads = shape[0];
	} else if (HEAD_OPS.has(node.op) && shape[0] >= 2) {
		axis = 0;
		heads = shape[0];
	} else if (Number.isFinite(attrs.head_dim) && shape[0] >= 2) {
		axis = 0;
		heads = shape[0];
	}
	if (axis < 0 || heads < 2) return null;
	const grouped = heads > 16 && !expandAllHeads;
	const slabs = grouped ? 8 : heads;
	return {
		axis,
		heads,
		slabs,
		grouped,
		groupSize: heads / slabs,
		faceShape: shape.filter((_, index) => index !== axis),
	};
}

function maxSkeletonHeads(skeleton) {
	let maxHeads = 1;
	for (const node of skeleton.graph.nodes) {
		const info = skeleton.tensors[node.output];
		if (!info || !Array.isArray(info.shape) || info.shape.length !== 3) continue;
		const attrs = node.attrs || {};
		let heads = 0;
		if (Number.isFinite(attrs.head_axis)) heads = info.shape[attrs.head_axis];
		else if (Number.isFinite(attrs.heads) && info.shape[0] === attrs.heads) heads = attrs.heads;
		else if (HEAD_OPS.has(node.op) && info.shape[0] >= 2) heads = info.shape[0];
		else if (Number.isFinite(attrs.head_dim) && info.shape[0] >= 2) heads = info.shape[0];
		maxHeads = Math.max(maxHeads, heads);
	}
	return maxHeads;
}

function updateHeadToggle(skeleton) {
	if (!headToggleButton) return;
	const maxHeads = maxSkeletonHeads(skeleton);
	const hasLargeHeads = maxHeads > 16;
	headToggleButton.hidden = !hasLargeHeads;
	if (hasLargeHeads) {
		headToggleButton.textContent = expandAllHeads ? 'Group heads' : `Expand all ${maxHeads} heads`;
	}
}

function addLayerSchedule(schedule, model = {}) {
	if (!Array.isArray(schedule) || !schedule.length) return;
	const colors = SKELETON_COLORS[currentTheme] || SKELETON_COLORS.dark;
	const scheduleColors = SCHEDULE_COLORS[currentTheme] || SCHEDULE_COLORS.dark;
	const groupSize = 6;
	const cardW = 18.0;
	const cardH = 24.0;
	const cardGap = 5.0;
	const miniGap = 0.5;
	const tileY = 24.0;
	const groups = [];
	for (let start = 0; start < schedule.length; start += groupSize) {
		groups.push(schedule.slice(start, start + groupSize));
	}
	const totalWidth = groups.length * cardW + (groups.length - 1) * cardGap;
	let cursor = -totalWidth / 2;
	const cardCenters = [];
	for (let groupIndex = 0; groupIndex < groups.length; groupIndex++) {
		const group = groups[groupIndex];
		const left = cursor;
		const center = left + cardW / 2;
		cardCenters.push(center);
		const card = new THREE.Mesh(
			new THREE.BoxGeometry(cardW, cardH, 0.55),
			new THREE.MeshStandardMaterial({
				color: currentTheme === 'dark' ? 0x202a38 : 0xdde4ef,
				roughness: 0.8,
				metalness: 0.02,
				emissive: new THREE.Color(0x000000),
				emissiveIntensity: 0,
			})
		);
		card.position.set(center, tileY, -0.35);
		modelGroup.add(card);
		const miniW = (cardW - miniGap * (group.length - 1)) / group.length;
		const miniH = cardH - 4.0;
		for (let index = 0; index < group.length; index++) {
			const item = group[index];
			const layerIndex = item.layer;
			const x = left + miniW / 2 + index * (miniW + miniGap);
			const family = scheduleColors[item.attention] || scheduleColors.sliding;
			const shared = item.kv === 'shared';
			const color = shared ? family.shared : family.producer;
			const tile = new THREE.Mesh(
				new THREE.BoxGeometry(miniW, miniH, 0.75),
				new THREE.MeshStandardMaterial({
					color,
					roughness: 0.66,
					metalness: 0.03,
					emissive: new THREE.Color(0x9aa9c0),
					emissiveIntensity: 0,
				})
			);
			tile.position.set(x, tileY, 0);
			modelGroup.add(tile);
			flowLayerTiles.set(item.layer, {
				material: tile.material,
				baseColor: tile.material.color.getHex(),
			});
			const letter = item.attention === 'full' ? 'F' : item.attention === 'compressed' ? 'C' : 'S';
			addLabel(letter, x, tileY, 1.05, {
				section: true,
				centerX: 0.5,
				centerY: 0.5,
			});
			if (item.engram) {
				const outline = new THREE.LineSegments(
					new THREE.EdgesGeometry(new THREE.BoxGeometry(miniW + 0.08, miniH + 0.08, 0.82)),
					new THREE.LineBasicMaterial({ color: scheduleColors.engram, transparent: true, opacity: 0.95 })
				);
				outline.position.set(x, tileY, 0);
				modelGroup.add(outline);
			}
		}
		cursor += cardW + cardGap;
	}
	for (let index = 0; index < cardCenters.length - 1; index++) {
		const from = cardCenters[index] + cardW / 2;
		const to = cardCenters[index + 1] - cardW / 2;
		addArrow([from, tileY, 0.7], [to, tileY, 0.7], COLORS.flow, 0.65, 0.18, 0.95, 0.32);
	}
	addLabel('Embedding', -totalWidth / 2 - 14.0, tileY, 0.9, {
		section: true,
		centerX: 0.5,
		centerY: 0.5,
	});
	addArrow(
		[-totalWidth / 2 - 9.4, tileY, 1.2],
		[-totalWidth / 2 - 0.8, tileY, 1.2],
		COLORS.flow,
		0.72,
		0.16,
		0.8,
		0.24
	);
	addLabel('Output', totalWidth / 2 + 14.0, tileY, 0.9, {
		section: true,
		centerX: 0.5,
		centerY: 0.5,
	});
	addArrow(
		[totalWidth / 2 + 0.8, tileY, 1.2],
		[totalWidth / 2 + 9.4, tileY, 1.2],
		COLORS.flow,
		0.72,
		0.16,
		0.8,
		0.24
	);
	addLayerDescription(
		model.layer_map_title || `${schedule.length}-layer forward order`,
		model.layer_map_subtitle || 'Attention schedule',
		0,
		tileY + cardH / 2 + 1.6,
		1.35
	);
}

function renderSkeleton(skeleton) {
	currentSkeleton = skeleton;
	currentView = 'skeleton';
	clearScene();
	stage.classList.add('llm-skeleton-mode');
	stage.classList.toggle('llm-3d-mode', branchView3D);
	document.body.classList.add('llm-skeleton-active');
	const weightAccent = currentTheme === 'dark' ? 0xfbbf24 : 0xb45309;
	const nodes = skeleton.graph.nodes;
	const nodeById = new Map(nodes.map((node) => [node.id, node]));
	const producerByTensor = new Map();
	for (const node of nodes) producerByTensor.set(node.output, node.id);
	const config = (skeleton.model && skeleton.model.config) || {};
	const totalLayers = Number(config.num_hidden_layers || config.n_layer) || 1;
	const layerLabels = (skeleton.model && skeleton.model.layer_labels) || {};
	const presentLayers = [...new Set(
		nodes
			.filter((node) => node.layer >= 0 && (node.section === 'attention' || node.section === 'mlp'))
			.map((node) => node.layer)
	)].sort((a, b) => a - b);
	const columnKeyFor = (node) => {
		if (node.section === 'embedding') return 'embedding';
		if (node.section === 'output') return 'output';
		return `layer:${node.layer}`;
	};
	const branchFor = (node) => {
		const id = String(node.id || '').toLowerCase();
		if (node.section === 'mlp') return 'mlp';
		if (node.section === 'output' || node.section === 'embedding') return 'residual';
		if (/\.wq|\.q_|q_norm|q_rope|q_reshape|index_q/.test(id)) return 'q';
		if (/wkv|kv_|window_|\.k_|k_norm|k_reshape|k_repeat|compressed|ckv|cscore|index_k|compress/.test(id)) return 'k';
		if (/\.v_|v_norm|v_read|v_reshape|v_repeat/.test(id)) return 'v';
		if (/qk|score|softmax|weighted|concat|o_|attn_out|sparse_attn|attn_residual|ple|post_attn/.test(id)) return 'attention';
		return 'residual';
	};
	const branchZ = { q: -14, k: -8, v: -2, attention: 4, mlp: 10, residual: 0 };
	const columnOrder = [
		{ key: 'embedding', label: 'Embedding' },
		...presentLayers.map((index) => ({
			key: `layer:${index}`,
			label: layerLabels[String(index)] || layerLabels[`layer:${index}`] || `Layer ${index + 1}`,
		})),
		{ key: 'output', label: 'Output' },
	];
	const columns = new Map();
	for (const meta of columnOrder) columns.set(meta.key, { ...meta, nodes: [], items: [] });
	for (const node of nodes) {
		const key = columnKeyFor(node);
		if (!columns.has(key)) columns.set(key, { key, label: key, nodes: [], items: [] });
		columns.get(key).nodes.push(node);
	}

	const nodeItems = new Map();
	const weightItems = new Map();
	const columnGap = branchView3D ? 12 : 18;
	const rankGap = branchView3D ? 9.0 : 6.0;
	const labelSpace = 2.2;
	const itemGap = branchView3D ? 2.4 : 4.5;
	const headerHeight = 4.5;
	let totalWidth = 0;
	for (const meta of columnOrder) {
		const column = columns.get(meta.key);
		if (!column) continue;
		const nodeSet = new Set(column.nodes.map((node) => node.id));
		const localRank = new Map();
		for (const node of column.nodes) {
			let rank = 0;
			for (const input of node.inputs) {
				const producer = producerByTensor.get(input);
				if (producer && nodeSet.has(producer) && localRank.has(producer)) {
					rank = Math.max(rank, localRank.get(producer) + 1);
				}
			}
			localRank.set(node.id, rank);
		}
		const localGroups = new Map();
		for (const node of column.nodes) {
			const rank = localRank.get(node.id) || 0;
			if (!localGroups.has(rank)) localGroups.set(rank, []);
			localGroups.get(rank).push(node);
		}
		const rankNumbers = [...localGroups.keys()].sort((a, b) => a - b);
		let cursor = headerHeight;
		// Sugiyama ordering: real nodes plus dummy nodes for long edges.
		const orderByRank = new Map();
		const preds = new Map();
		const succs = new Map();
		const addOrderItem = (rank, id) => {
			if (!orderByRank.has(rank)) orderByRank.set(rank, []);
			if (!orderByRank.get(rank).includes(id)) orderByRank.get(rank).push(id);
		};
		for (const rank of rankNumbers) {
			orderByRank.set(rank, []);
			for (const node of localGroups.get(rank)) addOrderItem(rank, node.id);
		}
		for (const edge of skeleton.graph.edges) {
			if (!nodeSet.has(edge.from) || !nodeSet.has(edge.to)) continue;
			const sourceRank = localRank.get(edge.from);
			const targetRank = localRank.get(edge.to);
			if (sourceRank === undefined || targetRank === undefined || targetRank <= sourceRank) continue;
			if (targetRank - sourceRank === 1) {
				if (!preds.has(edge.to)) preds.set(edge.to, []);
				if (!succs.has(edge.from)) succs.set(edge.from, []);
				preds.get(edge.to).push(edge.from);
				succs.get(edge.from).push(edge.to);
				continue;
			}
			let previous = edge.from;
			for (let rank = sourceRank + 1; rank < targetRank; rank++) {
				const dummy = `__dummy__${edge.from}__${edge.to}__${rank}`;
				addOrderItem(rank, dummy);
				if (!preds.has(dummy)) preds.set(dummy, []);
				if (!succs.has(dummy)) succs.set(dummy, []);
				preds.get(dummy).push(previous);
				if (!succs.has(previous)) succs.set(previous, []);
				succs.get(previous).push(dummy);
				previous = dummy;
			}
			if (!preds.has(edge.to)) preds.set(edge.to, []);
			if (!succs.has(previous)) succs.set(previous, []);
			preds.get(edge.to).push(previous);
			succs.get(previous).push(edge.to);
		}
		const positionOf = (rank, id) => {
			const index = (orderByRank.get(rank) || []).indexOf(id);
			return index < 0 ? null : index;
		};
		for (let sweep = 0; sweep < 6; sweep++) {
			const down = sweep % 2 === 0;
			const ranks = down ? [...rankNumbers].slice(1) : [...rankNumbers].reverse().slice(0, -1);
			for (const rank of ranks) {
				const previousRank = down ? rank - 1 : rank + 1;
				const neighbors = down ? preds : succs;
				const order = orderByRank.get(rank) || [];
				order.sort((a, b) => {
					const bary = (id) => {
						const values = (neighbors.get(id) || [])
							.map((neighbor) => positionOf(previousRank, neighbor))
							.filter((value) => value !== null);
						return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
					};
					const av = bary(a), bv = bary(b);
					if (av === null && bv === null) return 0;
					if (av === null) return 1;
					if (bv === null) return -1;
					return av - bv;
				});
			}
		}
		const orderIndex = new Map();
		for (const [rank, ids] of orderByRank) {
			ids.forEach((id, index) => orderIndex.set(id, { rank, index }));
		}

		for (const rank of rankNumbers) {
			const groupNodes = localGroups.get(rank);
			groupNodes.sort((a, b) => (orderIndex.get(a.id)?.index ?? 0) - (orderIndex.get(b.id)?.index ?? 0));
			const groupItems = [];
			for (const node of groupNodes) {
				const outputInfo = skeleton.tensors[node.output];
				if (!outputInfo) continue;
				const headInfo = skeletonHeadInfo(node, outputInfo.shape);
				const size = skeletonBlockSize(headInfo ? headInfo.faceShape : outputInfo.shape);
				const shortLabel = skeletonShortLabel(node) + (headInfo ? ` ×${headInfo.heads}` : '');
				const main = {
					kind: 'node',
					node,
					tensorId: node.output,
					tensorInfo: outputInfo,
					headInfo,
					label: shortLabel,
					name: node.label,
					w: size.w,
					h: size.h,
					slotW: Math.max(size.w, Math.min(28, shortLabel.length * 2.0 + 1)),
					kindClass: 'processed',
					columnKey: meta.key,
					rank,
					branch: branchFor(node),
				};
				const weightId = node.attrs && node.attrs.weight;
				if (weightId && skeleton.tensors[weightId]) {
					const weightInfo = skeleton.tensors[weightId];
					const weightSize = skeletonBlockSize(weightInfo.shape);
					const weight = {
						kind: 'weight',
						node,
						tensorId: weightId,
						tensorInfo: weightInfo,
						label: 'W',
						name: `${node.label} weight`,
						w: Math.max(3.5, weightSize.w * 0.82),
						h: Math.max(2.1, weightSize.h * 0.82),
						slotW: Math.max(3.5, weightSize.w * 0.82),
						kindClass: 'weight',
						columnKey: meta.key,
						rank,
						};
					groupItems.push(weight);
					weightItems.set(node.id, weight);
				}
				groupItems.push(main);
				nodeItems.set(node.id, main);
			}
			const maxH = Math.max(...groupItems.map((item) => item.h));
			const centerY = -(cursor + labelSpace + maxH / 2);
			const groupWidth = groupItems.reduce((sum, item) => sum + (item.slotW || item.w), 0) + itemGap * (groupItems.length - 1);
			let itemX = -groupWidth / 2;
			for (const item of groupItems) {
				const slotW = item.slotW || item.w;
				item.relX = itemX + slotW / 2;
				item.y = centerY;
				item.z = 0;
				itemX += slotW + itemGap;
			}
			if (branchView3D) {
				const mainNodes = groupItems.filter((item) => item.kind === 'node');
				mainNodes.forEach((item, index) => {
					const offset = index - (mainNodes.length - 1) / 2;
					item.z = offset * 10.0;
					item.relX = 0;
				});
				for (const item of groupItems) {
					if (item.kind !== 'weight') continue;
					const main = mainNodes.find((node) => node.node.id === item.node.id);
					item.z = (main ? main.z : 0) - 4.0;
					item.relX = (main ? main.relX : 0) - 6.0;
				}
			}
			column.items.push(...groupItems);
			column.width = branchView3D ? 26 : Math.max(column.width || 0, groupWidth);
			cursor += labelSpace + maxH + rankGap;
		}
		column.height = cursor;
		totalWidth += column.width || 0;
	}
	totalWidth += columnGap * Math.max(0, columnOrder.length - 1);
	let columnX = -totalWidth / 2;
	for (const meta of columnOrder) {
		const column = columns.get(meta.key);
		if (!column) continue;
		column.centerX = columnX + (column.width || 0) / 2;
		column.left = columnX;
		column.right = columnX + (column.width || 0);
		for (const item of column.items) item.x = column.centerX + item.relX;
		columnX += (column.width || 0) + columnGap;
	}


	for (const item of [...nodeItems.values(), ...weightItems.values()]) {
		const sectionColor = item.kind === 'weight'
			? (SKELETON_WEIGHT_COLORS[currentTheme] || SKELETON_WEIGHT_COLORS.dark)
			: ((SKELETON_COLORS[currentTheme] || SKELETON_COLORS.dark)[item.node.section] || COLORS.processed);
		const material = new THREE.MeshStandardMaterial({
			color: sectionColor,
			roughness: 0.68,
			metalness: 0.03,
			emissive: new THREE.Color(0x9aa9c0),
			emissiveIntensity: 0,
		});
		const outlineColor = item.kind === 'weight' ? weightAccent : COLORS.line;
		let mesh;
		if (item.headInfo) {
			const stackDepth = headStackDepth(item);
			const step = stackDepth / item.headInfo.slabs;
			const slabDepth = Math.max(0.055, step * 0.24);
			const geometry = new THREE.BoxGeometry(item.w, item.h, slabDepth);
			mesh = new THREE.InstancedMesh(geometry, material, item.headInfo.slabs);
			const dummy = new THREE.Object3D();
			for (let index = 0; index < item.headInfo.slabs; index++) {
				dummy.position.set(0, 0, -stackDepth / 2 + (index + 0.5) * step);
				dummy.updateMatrix();
				mesh.setMatrixAt(index, dummy.matrix);
			}
			mesh.instanceMatrix.needsUpdate = true;
			const shade = new THREE.Color();
			for (let index = 0; index < item.headInfo.slabs; index++) {
				const amount = item.headInfo.slabs === 1 ? 1 : index / (item.headInfo.slabs - 1);
				shade.setScalar(0.72 + amount * 0.28);
				mesh.setColorAt(index, shade);
			}
			if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
			const wireGeometry = new THREE.BoxGeometry(item.w + 0.015, item.h + 0.015, slabDepth + 0.015);
			const wireMaterial = new THREE.MeshBasicMaterial({
				color: outlineColor,
				wireframe: true,
				transparent: true,
				opacity: 0.2,
				depthWrite: false,
			});
			const wire = new THREE.InstancedMesh(wireGeometry, wireMaterial, item.headInfo.slabs);
			for (let index = 0; index < item.headInfo.slabs; index++) {
				dummy.position.set(0, 0, -stackDepth / 2 + (index + 0.5) * step);
				dummy.updateMatrix();
				wire.setMatrixAt(index, dummy.matrix);
			}
			wire.instanceMatrix.needsUpdate = true;
			mesh.add(wire);
			mesh.computeBoundingSphere();
		} else {
			mesh = new THREE.Mesh(new THREE.BoxGeometry(item.w, item.h, 0.8), material);
		}
		mesh.position.set(item.x, item.y, item.z || 0);
		mesh.frustumCulled = false;
		const outlineDepth = item.headInfo ? headStackDepth(item) + 0.04 : 0.84;
		const outline = new THREE.LineSegments(
			new THREE.EdgesGeometry(new THREE.BoxGeometry(item.w + 0.035, item.h + 0.035, outlineDepth)),
			new THREE.LineBasicMaterial({
				color: outlineColor,
				transparent: true,
				opacity: item.kind === 'weight' ? 0.95 : (item.headInfo && item.headInfo.heads > 16 ? 0.72 : 0.5),
				depthWrite: false,
			})
		);
		outline.renderOrder = 2;
		mesh.add(outline);
		const details = skeletonDetails(item.node, item.kind === 'weight', item.tensorInfo);
		mesh.userData = {
			name: item.name || item.label,
			kind: item.kindClass,
			w: item.w,
			h: item.h,
			d: 0.8,
			shape: `[${item.tensorInfo.shape.join(', ')}]`,
			nodeOp: item.node && item.node.op ? item.node.op : 'parameter',
			description: details.description,
			formula: details.formula,
			meta: details.meta,
			baseEmissive: 0,
			visualMaterial: material,
			visualMesh: mesh,
		};
		modelGroup.add(mesh);
		blockMeshes.push(mesh);
		item.mesh = mesh;
		item.visualMaterial = material;
		item.visualMesh = mesh;
		item.labelObject = addLabel(item.label, item.x, item.y + item.h / 2 + 0.55, (item.z || 0) + 0.95, {
			kind: item.kindClass,
			major: item.kind === 'node' || item.kind === 'weight',
		});
	}

	const router = createRouter([...nodeItems.values(), ...weightItems.values()]);
	for (const edge of skeleton.graph.edges) {
		const source = nodeItems.get(edge.from);
		const target = nodeItems.get(edge.to);
		if (!source || !target) continue;
		const flowKey = `${edge.from}->${edge.to}:${edge.tensor}`;
		const rankDiff = Math.abs((target.rank || 0) - (source.rank || 0));
		const route = branchView3D ? null : (rankDiff > 1 ? router.route(source, target) : null);
		addSkeletonEdge(source, target, false, flowKey, route);
	}

	for (const node of nodes) {
		const target = nodeItems.get(node.id);
		if (!target) continue;
		const weight = weightItems.get(node.id);
		if (weight) addWeightArrow(weight, target);
	}

	const repeatDetails = (skeleton.model && skeleton.model.layer_details) || {};
	const repeatSchedule = (skeleton.model && Array.isArray(skeleton.model.layer_schedule)) ? skeleton.model.layer_schedule : [];
	const repeatSignature = (entry) => `${entry.attention || ''}|${entry.kv || 'none'}|${Boolean(entry.engram)}`;
	const templateBySignature = new Map(
		Object.entries(repeatDetails).map(([layer, detail]) => [repeatSignature(detail), Number(layer)])
	);
	const templateList = Object.entries(repeatDetails).map(([layer, detail]) => ({ layer: Number(layer), ...detail }));
	const templateFor = (entry) => {
		const exact = templateBySignature.get(repeatSignature(entry));
		if (exact !== undefined) return exact;
		const byAttention = templateList.find((detail) => detail.attention === entry.attention);
		return byAttention ? byAttention.layer : templateList[0]?.layer ?? 0;
	};
	const maxRun = new Map();
	let previousTemplate = null;
	let currentRun = 0;
	for (const entry of repeatSchedule) {
		const template = templateFor(entry);
		if (template === previousTemplate) currentRun += 1;
		else {
			previousTemplate = template;
			currentRun = 1;
		}
		maxRun.set(template, Math.max(maxRun.get(template) || 1, currentRun));
	}
	const repeatedTemplates = [...maxRun.entries()].filter(([, run]) => run > 1).map(([template]) => template);

	for (const template of repeatedTemplates) {
		const column = columns.get(`layer:${template}`);
		if (!column) continue;
		const sourceNode = [...column.nodes].reverse().find((node) => node.section === 'mlp' && (node.op === 'residual_add' || node.op === 'hc_post'));
		const targetNode = column.nodes.find((node) => node.op === 'input') ||
			[...column.nodes]
				.filter((node) => node.section === 'attention' || node.section === 'mlp')
				.sort((a, b) => (nodeItems.get(b.id)?.y || 0) - (nodeItems.get(a.id)?.y || 0))[0];
		if (!sourceNode || !targetNode) continue;
		const source = nodeItems.get(sourceNode.id);
		const target = nodeItems.get(targetNode.id);
		if (!source || !target || source === target) continue;
		const xOut = column.right + 5.0;
		const z = (source.z || 0) + 0.6;
		addRoutedArrow([
			[source.x + source.w / 2, source.y, z],
			[xOut, source.y, z],
			[xOut, target.y, z],
			[target.x + target.w / 2, target.y, z],
		], 0x38bdf8, 0.38, 0.07, 0.45, 0.18);
		addLabel(`repeat ×${maxRun.get(template)}`, xOut + 2.0, (source.y + target.y) / 2, 0.95, {
			section: true,
			centerX: 0.5,
			centerY: 0.5,
		});
	}

	setupFlow(skeleton, nodeItems);

	const scheduleByLayer = new Map(
		((skeleton.model && skeleton.model.layer_schedule) || []).map((item) => [item.layer, item])
	);
	const detailMeta = (skeleton.model && skeleton.model.layer_details) || {};
	for (const meta of columnOrder) {
		const column = columns.get(meta.key);
		if (!column) continue;
		const layerMatch = /^layer:(\d+)$/.exec(meta.key);
		const identity = layerMatch
			? (detailMeta[String(layerMatch[1])] || scheduleByLayer.get(Number(layerMatch[1])))
			: null;
		addLabel(meta.label, column.centerX, 3.8, 1.2, {
			section: true,
			centerX: 0.5,
			centerY: 0.5,
			tone: identity ? identity.attention : undefined,
			shared: Boolean(identity && identity.kv === 'shared'),
			producer: Boolean(identity && identity.kv === 'producer'),
			engram: Boolean(identity && identity.engram),
		});
		addLine(
			[
				[column.left, 2.8],
				[column.right, 2.8],
			],
			COLORS.line,
			0.32
		);
	}

	if (skeleton.model && Array.isArray(skeleton.model.layer_schedule)) {
		addLayerSchedule(skeleton.model.layer_schedule, skeleton.model);
	}

	const contentBounds = new THREE.Box3().setFromObject(modelGroup);
	if (!contentBounds.isEmpty()) {
		viewBounds.copy(contentBounds).expandByScalar(5);
		viewBounds.max.y += (skeleton.model && Array.isArray(skeleton.model.layer_schedule)) ? 50 : 50;
	}
	const tensorCount = Object.keys(skeleton.tensors).length;
	const modelName = (skeleton.model && (skeleton.model.name || skeleton.model.id)) || 'model';
	const sequenceLength = skeleton.input && Number.isFinite(skeleton.input.sequence_length) ? skeleton.input.sequence_length : '—';
	const representative = skeleton.model && skeleton.model.layer_mode === 'representative';
	const cardLines = skeleton.model && Array.isArray(skeleton.model.card_lines)
		? skeleton.model.card_lines
		: [
			`${totalLayers} layers · ${nodes.length} ops`,
			`${tensorCount} tensor shapes · weights + activations · no values`,
			`${representative ? `${presentLayers.length} operation variants · ${totalLayers}-layer order above` : `${presentLayers.length} layers shown`} · sequence ${sequenceLength}`,
		];
	updateModelCard(`${modelName} · data-flow skeleton`, cardLines);
	updateHeadToggle(skeleton);
	finalizeBuild();
	setPanelStatus(`Rendered data-flow skeleton · ${totalLayers} layers · ${nodes.length} ops · ${skeleton.graph.edges.length} edges · shape-only weights + activations.`);
}

function renderArchitecture(spec) {
	currentSpec = spec;
	currentView = 'architecture';
	document.body.classList.remove('llm-skeleton-active');
	clearScene();
	buildArchitectureScene(spec);
	const contentBounds = new THREE.Box3().setFromObject(modelGroup);
	if (!contentBounds.isEmpty()) {
		viewBounds.copy(contentBounds).expandByScalar(4);
		viewBounds.max.y += 22;
	}
	updateModelCard(spec.title, architectureStats(spec));
	finalizeBuild();
	setPanelStatus(
		`Rendered ${spec.title} · ${spec.layers} layers · ${fmtNumber(spec.hidden)} hidden${spec.multimodal ? ' · text backbone' : ''}${layerMode === 'expanded' ? ` · all ${spec.layers} layers shown` : ''}.`
	);
}

function configureCamera() {
	const isMobile = stage.clientWidth <= 800;
	const bounds = viewBounds.clone();
	for (const line of sectionLines) line.visible = !isMobile;
	const size = bounds.getSize(new THREE.Vector3());
	const center = bounds.getCenter(new THREE.Vector3());
	const verticalFov = THREE.MathUtils.degToRad(camera.fov);
	const fitHeight = size.y / (2 * Math.tan(verticalFov / 2));
	const fitWidth = size.x / (2 * Math.tan(verticalFov / 2) * camera.aspect);
	const distance = Math.max(fitHeight, fitWidth) * 1.08;
	const direction = branchView3D ? new THREE.Vector3(1.55, 0.5, 1.35).normalize() : new THREE.Vector3(1.1, 0.35, 0.9).normalize();
	camera.position.copy(center).add(direction.multiplyScalar(distance));
	controls.target.copy(center);
	controls.minDistance = distance * 0.01;
	controls.maxDistance = distance * 2.8;
	camera.near = Math.max(0.05, distance * 0.0003);
	camera.far = Math.max(3000, distance * 6);
	camera.updateProjectionMatrix();
	controls.update();
	initialDistance = distance;
	hasInteracted = false;
	currentLabelScale = 1;
	stage.style.setProperty('--label-scale', '1');
}

function resize() {
	const width = stage.clientWidth;
	const height = stage.clientHeight;
	if (!width || !height) return;
	renderer.setSize(width, height, false);
	labelRenderer.setSize(width, height);
	camera.aspect = width / height;
	camera.updateProjectionMatrix();
	const isMobile = width <= 800;
	stage.classList.toggle('llm-compact-labels', width < 1200);
	for (const line of sectionLines) line.visible = !isMobile;
	if (!hasInteracted) configureCamera();
}

function resetView() {
	hideTooltip();
	showModelCard();
	hasInteracted = false;
	configureCamera();
}

function setHovered(mesh) {
	if (hovered === mesh) return;
	if (hovered) {
		const material = hovered.userData.visualMaterial || hovered.material;
		const visual = hovered.userData.visualMesh || hovered;
		material.emissiveIntensity = Number.isFinite(hovered.userData.baseEmissive) ? hovered.userData.baseEmissive : 0;
		visual.scale.setScalar(1);
	}
	hovered = mesh;
	if (hovered) {
		const material = hovered.userData.visualMaterial || hovered.material;
		const visual = hovered.userData.visualMesh || hovered;
		material.emissiveIntensity = 0.3;
		visual.scale.setScalar(1.018);
	}
}

function showTooltip(mesh, event) {
	const rect = stage.getBoundingClientRect();
	tooltip.replaceChildren();
	const name = document.createElement('strong');
	name.textContent = mesh.userData.name;
	const kind = document.createElement('span');
	kind.textContent = mesh.userData.kind === 'weight' ? 'Fixed parameter' : 'Operation';
	tooltip.append(name, kind);
	if (mesh.userData.shape) {
		const shape = document.createElement('span');
		shape.className = 'llm-tooltip-shape';
		shape.textContent = mesh.userData.shape;
		tooltip.append(shape);
	}
	if (mesh.userData.nodeOp) {
		const op = document.createElement('span');
		op.className = 'llm-tooltip-op';
		op.textContent = `op: ${mesh.userData.nodeOp}`;
		tooltip.append(op);
	}
	if (mesh.userData.description) {
		const description = document.createElement('div');
		description.className = 'llm-tooltip-description';
		description.textContent = mesh.userData.description;
		tooltip.append(description);
	}
	if (mesh.userData.formula) {
		const formula = document.createElement('code');
		formula.className = 'llm-tooltip-formula';
		formula.textContent = mesh.userData.formula;
		tooltip.append(formula);
	}
	if (mesh.userData.meta) {
		const meta = document.createElement('span');
		meta.className = 'llm-tooltip-meta';
		meta.textContent = mesh.userData.meta;
		tooltip.append(meta);
	}
	tooltip.classList.add('is-visible');
	const tooltipWidth = tooltip.offsetWidth;
	const tooltipHeight = tooltip.offsetHeight;
	let x = event.clientX - rect.left + 12;
	let y = event.clientY - rect.top + 12;
	if (x + tooltipWidth > rect.width - 8) x = event.clientX - rect.left - tooltipWidth - 12;
	if (y + tooltipHeight > rect.height - 8) y = event.clientY - rect.top - tooltipHeight - 12;
	tooltip.style.left = `${Math.max(8, x)}px`;
	tooltip.style.top = `${Math.max(8, y)}px`;
}

function hideTooltip() {
	tooltip.classList.remove('is-visible');
	setHovered(null);
}

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let pointerDown = null;

function pick(event) {
	const rect = renderer.domElement.getBoundingClientRect();
	pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
	pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
	raycaster.setFromCamera(pointer, camera);
	const hits = raycaster.intersectObjects(blockMeshes, false);
	return hits.length ? hits[0].object : null;
}

renderer.domElement.addEventListener('pointermove', (event) => {
	if (event.pointerType === 'touch' || isDragging) return;
	const mesh = pick(event);
	if (mesh) {
		setHovered(mesh);
		showTooltip(mesh, event);
	} else {
		hideTooltip();
	}
});

renderer.domElement.addEventListener('wheel', hideModelCard, { passive: true });

renderer.domElement.addEventListener('pointerleave', (event) => {
	if (event.pointerType === 'mouse') hideTooltip();
});

renderer.domElement.addEventListener('pointerdown', (event) => {
	pointerDown = { x: event.clientX, y: event.clientY };
	hasInteracted = true;
});

renderer.domElement.addEventListener('pointerup', (event) => {
	if (event.pointerType !== 'touch' || !pointerDown) return;
	const travelled = Math.hypot(event.clientX - pointerDown.x, event.clientY - pointerDown.y);
	pointerDown = null;
	if (travelled > 6) return;
	const mesh = pick(event);
	if (mesh) {
		setHovered(mesh);
		showTooltip(mesh, event);
		window.setTimeout(() => {
			if (hovered === mesh) hideTooltip();
		}, 2800);
	} else {
		hideTooltip();
	}
});

function hideModelCard() {
	if (modelCard) modelCard.classList.add('is-hidden');
}

function showModelCard() {
	if (modelCard) modelCard.classList.remove('is-hidden');
}

controls.addEventListener('start', () => {
	isDragging = true;
	hasInteracted = true;
	hideTooltip();
	hideModelCard();
});

controls.addEventListener('end', () => {
	isDragging = false;
});

function setPanelCollapsed(collapsed) {
	if (!panel || !panelToggle) return;
	panel.classList.toggle('is-collapsed', collapsed);
	panelToggle.setAttribute('aria-expanded', String(!collapsed));
	const label = collapsed ? 'Expand architecture panel' : 'Minimize architecture panel';
	panelToggle.setAttribute('aria-label', label);
	panelToggle.title = label;
	if (panelToggleIcon) panelToggleIcon.textContent = collapsed ? '›' : '‹';
	window.setTimeout(resize, 240);
}

if (panelToggle) {
	panelToggle.addEventListener('click', () => {
		setPanelCollapsed(!panel.classList.contains('is-collapsed'));
	});
}

if (window.matchMedia('(max-width: 800px)').matches) {
	setPanelCollapsed(true);
}

resetButton.addEventListener('click', resetView);

if (headToggleButton) {
	headToggleButton.addEventListener('click', () => {
		expandAllHeads = !expandAllHeads;
		if (currentSkeleton) renderSkeleton(currentSkeleton);
	});
}

if (flowToggleButton) {
	flowToggleButton.addEventListener('click', () => {
		if (flowRunning) {
			pauseFlow();
		} else {
			startFlow();
		}
	});
}

if (flowSpeedInput) {
	flowSpeedInput.addEventListener('input', updateFlowSpeed);
}

if (branch3DButton) {
	branch3DButton.addEventListener('click', () => {
		branchView3D = !branchView3D;
		if (branch3DButton) branch3DButton.textContent = branchView3D ? 'Flat layout' : '3D QKV stack';
		if (currentSkeleton) renderSkeleton(currentSkeleton);
	});
}

function validateSkeleton(skeleton) {
	if (!skeleton || typeof skeleton !== 'object') throw new Error('Skeleton must be a JSON object.');
	if (!skeleton.graph || !Array.isArray(skeleton.graph.nodes)) throw new Error('Skeleton is missing graph.nodes.');
	if (!skeleton.tensors || typeof skeleton.tensors !== 'object') throw new Error('Skeleton is missing tensors.');
	return skeleton;
}

async function fetchSkeletonData(url) {
	const response = await fetch(url, { cache: 'no-store' });
	if (!response.ok) throw new Error(`Could not load ${url} (${response.status}).`);
	const text = await response.text();
	return { text, data: validateSkeleton(JSON.parse(text)) };
}

function previewSkeletonText(text) {
	if (!skeletonInput) return;
	skeletonInput.value = text;
	skeletonInput.scrollTop = 0;
	skeletonInput.scrollLeft = 0;
}

async function loadSkeletonSource(source, label = 'skeleton') {
	const text = String(source || '').trim();
	if (!text) throw new Error('Paste a skeleton JSON object or URL first.');
	setPanelStatus(`Loading ${label}…`);
	let skeleton;
	let raw = text;
	if (text.startsWith('{')) {
		skeleton = validateSkeleton(JSON.parse(text));
	} else {
		const loaded = await fetchSkeletonData(text);
		skeleton = loaded.data;
		raw = loaded.text;
	}
	previewSkeletonText(raw);
	renderSkeleton(skeleton);
	return skeleton;
}

async function loadSampleSkeleton(url, label) {
	setPanelStatus(`Loading ${label} skeleton…`);
	const { text, data } = await fetchSkeletonData(url);
	previewSkeletonText(text);
	renderSkeleton(data);
}

if (nanoSampleButton) {
	nanoSampleButton.addEventListener('click', async () => {
		nanoSampleButton.disabled = true;
		try {
			await loadSampleSkeleton(NANO_SKELETON_URL, 'nano-gpt');
		} catch (error) {
			console.error(error);
			setPanelStatus(error && error.message ? error.message : 'Could not load the nano-gpt skeleton.', true);
		} finally {
			nanoSampleButton.disabled = false;
		}
	});
}

if (gemmaSampleButton) {
	gemmaSampleButton.addEventListener('click', async () => {
		gemmaSampleButton.disabled = true;
		try {
			await loadSampleSkeleton(GEMMA_SKELETON_URL, 'Gemma 4');
		} catch (error) {
			console.error(error);
			setPanelStatus(error && error.message ? error.message : 'Could not load the Gemma 4 skeleton.', true);
		} finally {
			gemmaSampleButton.disabled = false;
		}
	});
}

if (deepseekSampleButton) {
	deepseekSampleButton.addEventListener('click', async () => {
		deepseekSampleButton.disabled = true;
		try {
			await loadSampleSkeleton(DEEPSEEK_SKELETON_URL, 'DeepSeek V4.1');
		} catch (error) {
			console.error(error);
			setPanelStatus(error && error.message ? error.message : 'Could not load the DeepSeek V4.1 skeleton.', true);
		} finally {
			deepseekSampleButton.disabled = false;
		}
	});
}

if (renderSkeletonButton) {
	renderSkeletonButton.addEventListener('click', async () => {
		renderSkeletonButton.disabled = true;
		try {
			await loadSkeletonSource(skeletonInput ? skeletonInput.value : '', 'skeleton');
		} catch (error) {
			console.error(error);
			setPanelStatus(error && error.message ? error.message : 'Could not load this skeleton.', true);
		} finally {
			renderSkeletonButton.disabled = false;
		}
	});
}

if (openSkeletonButton && skeletonFileInput) {
	openSkeletonButton.addEventListener('click', () => skeletonFileInput.click());
	skeletonFileInput.addEventListener('change', async () => {
		const file = skeletonFileInput.files && skeletonFileInput.files[0];
		if (!file) return;
		openSkeletonButton.disabled = true;
		try {
			const text = await file.text();
			setPanelStatus(`Loading ${file.name}…`);
			const skeleton = validateSkeleton(JSON.parse(text));
			previewSkeletonText(text);
			renderSkeleton(skeleton);
		} catch (error) {
			console.error(error);
			setPanelStatus(error && error.message ? error.message : 'Could not read this skeleton file.', true);
		} finally {
			openSkeletonButton.disabled = false;
			skeletonFileInput.value = '';
		}
	});
}

function cull3DLabels(now) {
	const labels = stage.querySelectorAll('.llm-label');
	if (!branchView3D) {
		for (const label of labels) label.classList.remove('llm-label--culled');
		return;
	}
	if (now - lastLabelCull < 100) return;
	lastLabelCull = now;
	const entries = [...labels]
		.filter((label) => label.offsetParent !== null)
		.map((label, index) => ({
			label,
			index,
			priority: label.classList.contains('llm-label--flow-active') ? 100 :
				(label.classList.contains('llm-label--section') ? 50 :
					(label.classList.contains('llm-label--weight') ? 20 : 30)),
		}))
		.sort((a, b) => (b.priority - a.priority) || (a.index - b.index));
	const occupied = [];
	for (const entry of entries) {
		const rect = entry.label.getBoundingClientRect();
		const overlaps = occupied.some((other) => !(
			rect.right < other.left - 2 || rect.left > other.right + 2 ||
			rect.bottom < other.top - 2 || rect.top > other.bottom + 2
		));
		entry.label.classList.toggle('llm-label--culled', overlaps);
		if (!overlaps) occupied.push(rect);
	}
}

function animate() {
	controls.update();
	updateFlowPulses(performance.now());
	const distance = camera.position.distanceTo(controls.target);
	const labelScale = THREE.MathUtils.clamp(initialDistance / distance, 0.35, 2.4);
	if (Math.abs(labelScale - currentLabelScale) > 0.01) {
		currentLabelScale = labelScale;
		stage.style.setProperty('--label-scale', labelScale.toFixed(3));
	}
	renderer.render(scene, camera);
	labelRenderer.render(scene, camera);
	cull3DLabels(performance.now());
}

let currentTheme = 'light';

function applyTheme(theme, rebuild = true) {
	currentTheme = theme === 'dark' ? 'dark' : 'light';
	const dark = currentTheme === 'dark';
	document.body.classList.toggle('llm-dark', dark);
	document.documentElement.style.colorScheme = dark ? 'dark' : 'light';
	Object.assign(COLORS, THEME_COLORS[currentTheme]);
	if (themeToggle) {
		const icon = themeToggle.querySelector('.llm-theme-toggle-icon');
		const label = themeToggle.querySelector('.llm-theme-toggle-label');
		if (icon) icon.textContent = dark ? '☀' : '☾';
		if (label) label.textContent = dark ? 'Light' : 'Dark';
		themeToggle.setAttribute('aria-pressed', String(dark));
		themeToggle.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
		themeToggle.setAttribute('title', dark ? 'Switch to light mode' : 'Switch to dark mode');
	}
	try {
		localStorage.setItem('llm-theme', currentTheme);
	} catch (error) {
		// Local storage may be unavailable; the theme still applies for this session.
	}
	if (rebuild && currentSkeleton) renderSkeleton(currentSkeleton);
}

if (themeToggle) {
	themeToggle.addEventListener('click', () => {
		applyTheme(currentTheme === 'dark' ? 'light' : 'dark');
	});
}

let savedTheme = 'dark';
try {
	const stored = localStorage.getItem('llm-theme');
	if (stored === 'light' || stored === 'dark') savedTheme = stored;
} catch (error) {
	// Ignore storage access failures.
}
applyTheme(savedTheme, false);

async function start() {
	window.addEventListener('resize', resize);
	if (typeof ResizeObserver !== 'undefined') {
		new ResizeObserver(resize).observe(stage);
	}
	resetButton.disabled = false;
	renderer.setAnimationLoop(animate);
	try {
		await loadSampleSkeleton(NANO_SKELETON_URL, 'nano-gpt');
		loading.classList.add('is-hidden');
	} catch (error) {
		console.error(error);
		setPanelStatus(error && error.message ? error.message : 'Could not load the sample skeleton.', true);
		loading.textContent = error && error.message ? `Could not load the sample skeleton: ${error.message}` : 'Could not load the sample skeleton.';
		loading.classList.add('is-error');
	}
}

start();
