import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const stage = document.getElementById('llm-viewport');
const loading = document.getElementById('llm-loading');
const tooltip = document.getElementById('llm-tooltip');
const resetButton = document.getElementById('llm-reset');
const modelCard = document.getElementById('llm-model-card');
const panel = document.getElementById('llm-panel');
const panelToggle = document.getElementById('llm-panel-toggle');
const panelToggleIcon = panelToggle ? panelToggle.querySelector('.llm-panel-toggle-icon') : null;
<<<<<<< Updated upstream:assets/llm/llm.js
const specInput = document.getElementById('llm-spec');
const visualizeButton = document.getElementById('llm-visualize');
const demoButton = document.getElementById('llm-demo');
=======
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
>>>>>>> Stashed changes:tools/llm/assets/llm.js
const panelStatus = document.getElementById('llm-panel-status');
const weightCompactButton = document.getElementById('llm-weights-compact');
const weightExpandedButton = document.getElementById('llm-weights-expanded');

const COLORS = {
	weight: 0x4b5fe0,
	processed: 0x4fba67,
	line: 0x9aa4b2,
	lineStrong: 0x7d889a,
<<<<<<< Updated upstream:assets/llm/llm.js
	flow: 0x2f8f4f,
};

const LAYER_TOP = 44;
const LAYER_GAP = 46;
const LAYER_BOTTOM_OFFSET = 42;
=======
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

>>>>>>> Stashed changes:tools/llm/assets/llm.js
const BLOCK_DEPTH = 1;
const MAX_EXPANDED_CELLS = 512;
const expandedCellGeometry = new THREE.BoxGeometry(1, 1, 1);
const gridTextureCache = new Map();
let weightRenderMode = 'compact';
let currentSpec = null;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(28, 1, 1, 2000);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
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
<<<<<<< Updated upstream:assets/llm/llm.js
=======
let currentSpec = null;
let currentView = 'skeleton';
let currentSkeleton = null;
let layerMode = 'collapsed';
>>>>>>> Stashed changes:tools/llm/assets/llm.js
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

<<<<<<< Updated upstream:assets/llm/llm.js
function getGridTexture(cols, rows) {
	const key = `${cols}x${rows}`;
	if (gridTextureCache.has(key)) return gridTextureCache.get(key);
	const size = 512;
	const canvas = document.createElement('canvas');
	canvas.width = size;
	canvas.height = size;
	const ctx = canvas.getContext('2d');
	const cellW = size / cols;
	const cellH = size / rows;
	for (let row = 0; row < rows; row++) {
		for (let col = 0; col < cols; col++) {
			const shade = 0.84 + ((col * 3 + row * 5) % 7) * 0.024;
			const v = Math.round(shade * 255);
			ctx.fillStyle = `rgb(${v}, ${v}, ${v})`;
			ctx.fillRect(col * cellW, row * cellH, cellW, cellH);
		}
=======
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
>>>>>>> Stashed changes:tools/llm/assets/llm.js
	}
	ctx.strokeStyle = 'rgba(255, 255, 255, 0.88)';
	ctx.lineWidth = 2;
	for (let col = 0; col <= cols; col++) {
		const x = Math.min(size - 1, col * cellW);
		ctx.beginPath();
		ctx.moveTo(x, 0);
		ctx.lineTo(x, size);
		ctx.stroke();
	}
	for (let row = 0; row <= rows; row++) {
		const y = Math.min(size - 1, row * cellH);
		ctx.beginPath();
		ctx.moveTo(0, y);
		ctx.lineTo(size, y);
		ctx.stroke();
	}
	const texture = new THREE.CanvasTexture(canvas);
	texture.colorSpace = THREE.SRGBColorSpace;
	texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
	gridTextureCache.set(key, texture);
	return texture;
}

function addExpandedBlock(name, kind, color, x, y, z, w, h, shape, options) {
	const dims = options.blockDims || options.weightDims;
	let rows = Math.max(1, Math.round(dims[0]));
	let cols = Math.max(1, Math.round(dims[1]));
	let displayRows = rows;
	let displayCols = cols;
	const exact = rows * cols <= MAX_EXPANDED_CELLS;
	if (!exact) {
		// Use a square mosaic for large tensors. Actual dimensions stay in the tooltip.
		const aspect = w / h;
		displayCols = Math.max(2, Math.round(Math.sqrt(MAX_EXPANDED_CELLS * aspect)));
		displayRows = Math.max(2, Math.round(MAX_EXPANDED_CELLS / displayCols));
		while (displayRows * displayCols > MAX_EXPANDED_CELLS) {
			if (displayRows >= displayCols) displayRows--;
			else displayCols--;
		}
		if (displayRows < 2) displayRows = 2;
		if (displayCols < 2) displayCols = 2;
	}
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
	const cellW = (w / displayCols) * 0.86;
	const cellH = (h / displayRows) * 0.86;
	let index = 0;
	for (let row = 0; row < displayRows; row++) {
		for (let col = 0; col < displayCols; col++) {
			dummy.position.set(
				-w / 2 + (col + 0.5) * (w / displayCols),
				-h / 2 + (row + 0.5) * (h / displayRows),
				0
			);
			dummy.scale.set(cellW, cellH, BLOCK_DEPTH);
			dummy.updateMatrix();
			cells.setMatrixAt(index++, dummy.matrix);
		}
	}
	cells.instanceMatrix.needsUpdate = true;
	cells.position.set(x, y, z);
	cells.frustumCulled = false;
	modelGroup.add(cells);

	const hitbox = new THREE.Mesh(
		new THREE.BoxGeometry(w, h, BLOCK_DEPTH),
		new THREE.MeshBasicMaterial({
			transparent: true,
			opacity: 0,
			depthWrite: false,
			colorWrite: false,
		})
	);
	hitbox.position.set(x, y, z);
	const gridNote = exact ? '' : ` · grid ${displayRows}×${displayCols}`;
	hitbox.userData = {
		name,
		kind,
		w,
		h,
		d: BLOCK_DEPTH,
		baseEmissive: 0.055,
		shape: `${shape}${gridNote}`,
		visualMaterial: material,
		visualMesh: cells,
	};
	modelGroup.add(hitbox);
	blockMeshes.push(hitbox);
	if (options.label !== false) {
		addLabel(options.labelText || name, x, y + h / 2 + 0.55, z + BLOCK_DEPTH / 2 + 0.04, {
			kind,
			major: options.major !== false,
			key: options.key,
		});
	}
	return hitbox;
}

function addBlock(name, kind, options) {
	const { x, y, z = 0, w = 4, h = 2.4, major = true, label = true, shape = '', labelText = '' } = options;
	const color = COLORS[kind];
	const expandedDims = options.blockDims || options.weightDims;
	if ((kind === 'weight' || kind === 'processed') && weightRenderMode === 'expanded' && Array.isArray(expandedDims)) {
		return addExpandedBlock(name, kind, color, x, y, z, w, h, shape, {
			...options,
			label,
			major,
			labelText,
		});
	}
	const cols = options.gridCols ?? THREE.MathUtils.clamp(Math.round(w / 0.7), 2, 10);
	const rows = options.gridRows ?? THREE.MathUtils.clamp(Math.round(h / 0.7), 2, 10);
	const material = new THREE.MeshStandardMaterial({
		color,
		map: getGridTexture(cols, rows),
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
		addLabel(labelText || name, x, y + h / 2 + 0.55, z + BLOCK_DEPTH / 2 + 0.04, {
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

<<<<<<< Updated upstream:assets/llm/llm.js
function addArrow(start, end, color = COLORS.line, opacity = 0.65) {
	const from = new THREE.Vector3(start[0], start[1], start[2] ?? 0);
	const to = new THREE.Vector3(end[0], end[1], end[2] ?? 0);
	const direction = to.clone().sub(from);
	const length = direction.length();
	if (length < 0.01) return;
	const arrow = new THREE.ArrowHelper(
		direction.normalize(),
		from,
		length,
		color,
		Math.min(1.55, Math.max(0.55, length * 0.45)),
		0.72
	);
	arrow.line.material.transparent = true;
	arrow.line.material.opacity = opacity;
	arrow.cone.material.transparent = true;
	arrow.cone.material.opacity = opacity;
	modelGroup.add(arrow);
=======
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

function addArrow(start, end, color = COLORS.line, opacity = 0.65, thickness = 0.1, headHeight = 0.5, headRadius = 0.18) {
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
	const tube = new THREE.Mesh(new THREE.TubeGeometry(path, 28, 0.1, 5, false), material);
	modelGroup.add(tube);
	const head = new THREE.Mesh(new THREE.ConeGeometry(headRadius, headHeight, 8), material);
	head.position.copy(to).addScaledVector(direction, -headHeight / 2);
	head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
	modelGroup.add(head);
>>>>>>> Stashed changes:tools/llm/assets/llm.js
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

function addTransformer(index) {
	const top = LAYER_TOP - index * LAYER_GAP;

	addBlock('Layer Norm', 'processed', { x: 0, y: top, w: 4, h: 2.2, d: 2.6 });
	const layerNorm1 = { x: 0, y: top, h: 2.2 };

	// Q / K / V weights and vectors: thin plates separated in z, like the reference.
	const qkvX = 17;
	const qkvZ = [6, 0, -6];
	const qkvNames = ['Q', 'K', 'V'];
	qkvNames.forEach((name, i) => {
		addBlock(`${name} Weights`, 'weight', {
			x: qkvX,
			y: top - 6,
			z: qkvZ[i],
			w: 4.2,
			h: 3.2,
			major: false,
		});
		addBlock(`${name} vectors`, 'processed', {
			x: qkvX,
			y: top - 10.5,
			z: qkvZ[i],
			w: 4.2,
			h: 3.2,
			major: false,
		});
	});

	// Attention matrices, one per head, also separated in z.
	const headZ = [3, -3];
	addBlock('Head 1', 'processed', {
		x: 17.3,
		y: top - 15,
		z: headZ[0],
		w: 5,
		h: 5,
		major: false,
	});
	addBlock('Head 2', 'processed', {
		x: 17.3,
		y: top - 15,
		z: headZ[1],
		w: 5,
		h: 5,
		major: false,
	});
	addLabel('Attention Matrix', 23, top - 15, 1.2, {
		kind: 'processed',
		major: true,
		key: true,
		centerX: 0,
		centerY: 0.5,
	});

	addBlock('Attn Matrix Softmax', 'processed', {
		x: 17.3,
		y: top - 19.2,
		w: 7.5,
		h: 2.2,
		d: 0.35,
		grid: true,
		major: false,
	});
	addBlock('V Output Combined', 'processed', {
		x: 17.3,
		y: top - 22.8,
		w: 4,
		h: 2.2,
		d: 1.4,
		major: false,
	});

	addBlock('Projection Weights', 'weight', {
		x: 42,
		y: top - 15,
		w: 4,
		h: 6.5,
		d: 1.6,
		major: true,
		key: true,
	});
	addBlock('Projection Bias', 'weight', {
		x: 42,
		y: top - 20,
		w: 2.6,
		h: 1.2,
		d: 1.6,
		major: false,
	});

	addBlock('Attention Output', 'processed', {
		x: 0,
		y: top - 15,
		w: 4,
		h: 2.2,
		d: 2.6,
		major: true,
	});
	addBlock('Attention Residual', 'processed', {
		x: 0,
		y: top - 19,
		w: 4,
		h: 2,
		d: 2.6,
		major: false,
	});

	addBlock('Layer Norm', 'processed', { x: 0, y: top - 24, w: 4, h: 2.2, d: 2.6 });

	// MLP branch.
	addBlock('MLP Weights', 'weight', {
		x: -20,
		y: top - 29,
		w: 5,
		h: 6.5,
		d: 1.6,
		major: true,
		key: true,
	});
	addBlock('MLP Bias', 'weight', {
		x: -20,
		y: top - 34,
		w: 3,
		h: 1.2,
		d: 1.6,
		major: false,
	});
	addBlock('MLP Activation', 'processed', {
		x: -7,
		y: top - 30,
		w: 5,
		h: 4.5,
		d: 1.4,
		major: true,
	});
	addBlock('MLP Projection Weights', 'weight', {
		x: -20,
		y: top - 39,
		w: 5,
		h: 4.5,
		d: 1.6,
		major: true,
	});
	addBlock('MLP Projection Bias', 'weight', {
		x: -24,
		y: top - 41,
		w: 2.5,
		h: 1,
		d: 1.5,
		major: false,
	});
	addBlock('MLP Result', 'processed', {
		x: 0,
		y: top - 36,
		w: 4,
		h: 2.2,
		d: 2.6,
		major: true,
	});
	addBlock('MLP Residual', 'processed', {
		x: 0,
		y: top - 40,
		w: 4,
		h: 2,
		d: 2.6,
		major: false,
	});

	// Section annotations.
	addSection(`Transformer ${index + 1}`, -46, top + 2.5, top - LAYER_BOTTOM_OFFSET, 'left');
	addSection('Self-attention', -31, top - 1, top - 24, 'left');
	addSection('MLP', -35, top - 26.5, top - 41.5, 'left');
	addSection('Projection', 49, top - 11.2, top - 20.8, 'right');

	// Flow arrows. Plates are all one unit thick, with the Q/K/V and head
	// plates separated along z; the arrow paths make that flow legible.
	const flowZ = 0.8;
	addArrow([0, top - 1.1, flowZ], [0, top - 13.9, flowZ], COLORS.processed, 0.85);
	addArrow([0, top - 16.1, flowZ], [0, top - 18, flowZ], COLORS.processed, 0.75);
	addArrow([0, top - 20, flowZ], [0, top - 22.9, flowZ], COLORS.processed, 0.75);
	addArrow([0, top - 25.1, flowZ], [0, top - 34.9, flowZ], COLORS.processed, 0.7);
	addArrow([0, top - 37.1, flowZ], [0, top - 39, flowZ], COLORS.processed, 0.7);

	qkvNames.forEach((_, i) => {
		const z = qkvZ[i] + 0.7;
		addArrow([2, top - 0.2, flowZ], [15.3, top - 4.4, z], COLORS.flow, 0.8);
		addArrow([qkvX, top - 7.6, z], [qkvX, top - 8.9, z], COLORS.flow, 0.82);
		const targetHead = i === 0 ? headZ[0] : i === 2 ? headZ[1] : 0;
		addArrow([qkvX, top - 12.1, z], [17.3, top - 12.5, targetHead + 0.7], COLORS.flow, 0.78);
	});
	headZ.forEach((z) => {
		addArrow([17.3, top - 17.5, z + 0.7], [17.3, top - 18.1, flowZ], COLORS.flow, 0.78);
	});
	addArrow([17.3, top - 20.3, flowZ], [17.3, top - 21.7, flowZ], COLORS.flow, 0.78);
	addArrow([17.3, top - 22.8, flowZ], [40, top - 19.1, flowZ], COLORS.flow, 0.72);
	addArrow([40, top - 19.1, flowZ], [2.2, top - 15, flowZ], COLORS.flow, 0.78);

	addArrow([-2, top - 24, flowZ], [-17.2, top - 27.5, flowZ], COLORS.flow, 0.78);
	addArrow([-2, top - 24, flowZ], [-4.5, top - 28, flowZ], COLORS.flow, 0.78);
	addArrow([-20, top - 32.3, flowZ], [-20, top - 36.6, flowZ], COLORS.flow, 0.78);
	addArrow([-7, top - 32.3, flowZ], [-17.2, top - 36.8, flowZ], COLORS.flow, 0.72);
	addArrow([-17.2, top - 39, flowZ], [0, top - 35.2, flowZ], COLORS.flow, 0.78);

}

function buildModel() {
	addTokenRow('CBABBC', 65, 'Tokens');

	addBlock('Token Embed', 'weight', { x: -9, y: 58, w: 7.5, h: 3, d: 3 });
	addBlock('Position Embed', 'weight', { x: 9, y: 58, w: 7.5, h: 3, d: 3 });
	addBlock('Input Embed', 'processed', { x: 0, y: 52.5, w: 7.5, h: 3, d: 3 });
	addSection('Embedding', -47, 60.5, 51.5, 'left');

	addArrow([0, 63.5, 0.8], [-9, 59.8, 0.8], COLORS.flow, 0.78);
	addArrow([0, 63.5, 0.8], [9, 59.8, 0.8], COLORS.flow, 0.78);
	addArrow([-9, 56.5, 0.8], [-1.5, 54.1, 0.8], COLORS.flow, 0.78);
	addArrow([9, 56.5, 0.8], [1.5, 54.1, 0.8], COLORS.flow, 0.78);
	addArrow([0, 51, 0.8], [0, 45.1, 0.8], COLORS.processed, 0.85);

	addTransformer(0);
	addArrow([0, LAYER_TOP - 41, 0.8], [0, LAYER_TOP - LAYER_GAP + 1.1, 0.8], COLORS.processed, 0.8);
	addTransformer(1);

	const secondTop = LAYER_TOP - LAYER_GAP;
	addArrow([0, secondTop - 41, 0.8], [0, -46.1, 0.8], COLORS.processed, 0.8);

	addBlock('Layer Norm', 'processed', { x: 0, y: -47, w: 4, h: 2.2, d: 2.6, major: true });
	addBlock('LM Head Weights', 'weight', { x: 0, y: -51.5, w: 10, h: 4, d: 3, key: true });
	addBlock('Logits', 'processed', { x: 0, y: -57.8, w: 9, h: 3, d: 3 });
	addBlock('Logits Softmax', 'processed', { x: 0, y: -62, w: 7.5, h: 2.2, d: 3 });

	addArrow([0, -48.1, 0.8], [0, -49.4, 0.8], COLORS.processed, 0.8);
	addArrow([0, -53.5, 0.8], [0, -54.9, 0.8], COLORS.processed, 0.8);
	addArrow([0, -59.3, 0.8], [0, -60.9, 0.8], COLORS.processed, 0.8);
	addArrow([0, -63.1, 0.8], [0, -65.5, 0.8], COLORS.processed, 0.8);

	addTokenRow('ABBBCC', -67, 'Output', false);
	addSection('Output', -47, -44, -70, 'left');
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

function renderNanoGpt() {
	currentSpec = null;
	clearScene();
	viewBounds = new THREE.Box3(new THREE.Vector3(-64, -72, -12), new THREE.Vector3(78, 82, 12));
	buildModel();
	updateModelCard('nano-gpt', ['n_params = 85,584', '2 layers · 2 heads · 16 channels']);
	finalizeBuild();
	setPanelStatus('nano-gpt demo loaded. Paste a config.json to replace it.');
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
	const stats = [
		`${spec.layers} layers · ${spec.heads} Q heads · ${spec.kvHeads} KV heads`,
		`${fmtNumber(spec.hidden)} hidden · ${fmtNumber(spec.vocab)} vocab`,
	];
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

function addBackdrop(x, y, z, w, h) {
	const geometry = new THREE.BoxGeometry(w, h, 0.3);
	const material = new THREE.MeshBasicMaterial({ color: 0xdce8ff, transparent: true, opacity: 0.3, depthWrite: false });
	const mesh = new THREE.Mesh(geometry, material);
	mesh.position.set(x, y, z);
	mesh.renderOrder = -1;
	modelGroup.add(mesh);
	const outlineGeometry = new THREE.EdgesGeometry(geometry);
	const outline = new THREE.LineSegments(
		outlineGeometry,
		new THREE.LineBasicMaterial({ color: 0x9bb6e5, transparent: true, opacity: 0.55 })
	);
	outline.position.copy(mesh.position);
	outline.renderOrder = -1;
	modelGroup.add(outline);
}

function addVectorRow(name, labelText, kind, x, y, z, count, shape, key = true, vectorDim = null) {
	if (weightRenderMode === 'expanded' && vectorDim) {
		addBlock(name, kind, {
			x,
			y,
			z,
			w: 8.5,
			h: 2.2,
			shape,
			blockDims: [count, vectorDim],
			labelText,
			major: true,
			key,
		});
		return;
	}
	const spacing = 1.45;
	const width = 1.2;
	const height = 2.2;
	const startX = x - ((count - 1) * spacing) / 2;
	for (let i = 0; i < count; i++) {
		addBlock(name, kind, {
			x: startX + i * spacing,
			y,
			z,
			w: width,
			h: height,
			label: false,
			shape,
		});
	}
	addLabel(labelText || name, x, y + height / 2 + 0.45, z + 0.6, {
		kind,
		major: true,
		key,
	});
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
	const flowZ = 0.8;
	const hidden = spec.hidden;
	const qDim = spec.qDim;
	const kvDim = spec.kvDim;
	const attentionShape = `${spec.heads} Q heads · ${spec.kvHeads} KV heads${spec.slidingWindow ? ` · window ${fmtNumber(spec.slidingWindow)}` : ''}`;
	const qWeightShape = `${fmtNumber(hidden)} × ${fmtNumber(qDim)}`;
	const kvWeightShape = `${fmtNumber(hidden)} × ${fmtNumber(kvDim)}`;
	const qVectorShape = `6 × ${fmtNumber(qDim)}`;
	const kvVectorShape = `6 × ${fmtNumber(kvDim)}`;
	const matrixShape = `6 × 6 · ${spec.heads} heads · QK-Norm · RoPE`;
	const projectionShape = `${fmtNumber(qDim)} × ${fmtNumber(hidden)}`;
	const mlpUpShape = `${fmtNumber(hidden)} × ${fmtNumber(spec.intermediate)}`;
	const mlpDownShape = `${fmtNumber(spec.intermediate)} × ${fmtNumber(hidden)}`;
	const outputShape = `${fmtNumber(hidden)} × ${fmtNumber(spec.vocab)}`;
	const ropeShape = spec.partialRope ? `partial ${Math.round(spec.partialRope * 100)}%` : 'rotary';

	// Input sequence and token lookup.
	addTokenRow('012345', 77, 'Input');
	addBlock('Token Embedding', 'weight', {
		x: 0,
		y: 70,
		w: 18,
		h: 4,
		shape: `${fmtNumber(spec.vocab)} × ${fmtNumber(hidden)}`,
		weightDims: [spec.vocab, hidden],
		key: true,
	});
	addVectorRow('Token Vectors', 'Token Vectors', 'processed', 0, 64, 0, 6, `6 × ${fmtNumber(hidden)}`, true, hidden);

	addSection('Embedding', -50, 70.5, 62, 'left');
	addSection(`Transformer ×${spec.layers}`, -50, 58, 0, 'left');
	addSection('MLP', -40, 32, 18, 'left');
	addSection('Output', -50, 0, -37, 'left');
	addLabel(spec.layerPattern, -50, 2.4, 0.5, {
		section: true,
		centerX: 1,
		centerY: 0.5,
	});

	// Pre-attention normalization.
	addBlock(`Pre-${spec.normName} 1`, 'processed', {
		x: 0,
		y: 58,
		w: 10,
		h: 2.6,
		shape: `${fmtNumber(hidden)}`,
		blockDims: [6, hidden],
		key: true,
	});

	// Q / K / V projections and per-token vectors.
	addBlock('Q Weights', 'weight', {
		x: 18,
		y: 52,
		w: 7,
		h: 6,
		shape: qWeightShape,
		weightDims: [hidden, qDim],
		labelText: 'W_Q',
		key: true,
	});
	addBlock('K Weights', 'weight', {
		x: 27,
		y: 52,
		w: 7,
		h: 6,
		shape: kvWeightShape,
		weightDims: [hidden, kvDim],
		labelText: 'W_K',
		key: true,
	});
	addBlock('V Weights', 'weight', {
		x: 36,
		y: 52,
		w: 7,
		h: 6,
		shape: kvWeightShape,
		weightDims: [hidden, kvDim],
		labelText: 'W_V',
		key: true,
	});
	addVectorRow('Q Vectors', 'Q', 'processed', 18, 45, 0, 6, qVectorShape, true, qDim);
	addVectorRow('K Vectors', 'K', 'processed', 27, 45, 0, 6, kvVectorShape, true, kvDim);
	addVectorRow('V Vectors', 'V', 'processed', 36, 45, 0, 6, kvVectorShape, true, kvDim);

	addOp('QK-Norm · RoPE', -40, 44, 0.8);

	// Attention scores and weighted values.
	addBlock('Attention Matrix', 'processed', {
		x: 27,
		y: 36,
		w: 10,
		h: 7,
		shape: matrixShape,
		labelText: 'QKᵀ/√d',
		blockDims: [6, 6],
		gridCols: 6,
		gridRows: 6,
		key: true,
	});
	addBlock('Attention Softmax', 'processed', {
		x: 27,
		y: 30,
		w: 8,
		h: 3,
		shape: matrixShape,
		labelText: 'softmax',
		blockDims: [6, 6],
		gridCols: 6,
		gridRows: 6,
		key: true,
	});
	addVectorRow('V Weighted', 'A · V', 'processed', 40, 30, 0, 6, qVectorShape, true, qDim);
	addBlock('Output Projection', 'weight', {
		x: 48,
		y: 38,
		w: 7,
		h: 7,
		shape: projectionShape,
		weightDims: [qDim, hidden],
		labelText: 'W_O',
		key: true,
	});

	// Residual and second normalization.
	addVectorRow('Attention Output', 'Attention Output', 'processed', 0, 51, 0, 6, `6 × ${fmtNumber(hidden)}`, true, hidden);
	addOp('+', 0, 48.1);
	addBlock(`Post-${spec.normName} 1`, 'processed', {
		x: 0,
		y: 39,
		w: 10,
		h: 2.6,
		shape: `${fmtNumber(hidden)}`,
		blockDims: [6, hidden],
		key: true,
	});
	addBlock(`Pre-${spec.normName} 2`, 'processed', {
		x: 0,
		y: 33,
		w: 10,
		h: 2.6,
		shape: `${fmtNumber(hidden)}`,
		blockDims: [6, hidden],
		key: true,
	});

	// MLP branch.
	addBlock('MLP Up', 'weight', {
		x: -28,
		y: 29,
		w: 9,
		h: 6,
		shape: mlpUpShape,
		weightDims: [hidden, spec.intermediate],
		labelText: 'W_up',
		key: true,
	});
	addVectorRow('MLP Activation', 'GELU', 'processed', -14, 29, 0, 6, `6 × ${fmtNumber(spec.intermediate)}`, true, spec.intermediate);
	addBlock('MLP Down', 'weight', {
		x: -28,
		y: 20,
		w: 9,
		h: 6,
		shape: mlpDownShape,
		weightDims: [spec.intermediate, hidden],
		labelText: 'W_down',
		key: true,
	});
	addVectorRow('MLP Result', 'MLP Result', 'processed', 0, 24, 0, 6, `6 × ${fmtNumber(hidden)}`, true, hidden);
	addOp('+', 0, 21.1);
	addBlock(`Post-${spec.normName} 2`, 'processed', {
		x: 0,
		y: 12,
		w: 10,
		h: 2.6,
		shape: `${fmtNumber(hidden)}`,
		blockDims: [6, hidden],
		key: true,
	});

	// Gemma-style per-layer input.
	addVectorRow('Per-Layer Add', 'Per-Layer Add', 'processed', 0, 6, 0, 6, `6 × ${fmtNumber(hidden)}`, true, hidden);
	if (spec.hasPerLayer) {
		addBlock('Per-Layer Embedding', 'weight', {
			x: 27,
			y: 8,
			w: 10,
			h: 4,
			shape: `${fmtNumber(spec.perLayerVocab)} × ${fmtNumber(spec.perLayerHidden)}`,
			weightDims: [spec.perLayerVocab, spec.perLayerHidden],
			key: true,
		});
		addOp('⊕ layer', 0, 9.1);
	}

	// Output path.
	addBlock(`Final ${spec.normName}`, 'processed', {
		x: 0,
		y: -4,
		w: 10,
		h: 2.6,
		shape: `${fmtNumber(hidden)}`,
		blockDims: [6, hidden],
		key: true,
	});
	addBlock(spec.tie ? 'Tied Output Head' : 'Output Head', 'weight', {
		x: 0,
		y: -12,
		w: 16,
		h: 5,
		shape: `${outputShape}${spec.tie ? ' · tied' : ''}`,
		weightDims: [hidden, spec.vocab],
		labelText: 'W_vocabᵀ',
		key: true,
	});
	addBlock('Logits', 'processed', {
		x: 0,
		y: -19,
		w: 12,
		h: 4,
		shape: `${fmtNumber(spec.vocab)}`,
		blockDims: [6, spec.vocab],
		key: true,
	});
	addBlock('Output Softmax', 'processed', {
		x: 0,
		y: -25,
		w: 10,
		h: 3,
		shape: 'vocab distribution',
		labelText: 'softmax',
		blockDims: [6, spec.vocab],
		key: true,
	});
	addTokenRow('......', -32, 'Output', false);

	// Data-flow arrows.
	addArrow([0, 75.8, flowZ], [0, 72.2, flowZ], COLORS.processed, 0.85);
	addArrow([0, 67.9, flowZ], [0, 65.2, flowZ], COLORS.processed, 0.85);
	addArrow([0, 62.9, flowZ], [0, 59.4, flowZ], COLORS.processed, 0.85);
	addArrow([5, 58, flowZ], [14.5, 53.2, flowZ], COLORS.flow, 0.8);
	addArrow([5, 58, flowZ], [23.5, 53.2, flowZ], COLORS.flow, 0.8);
	addArrow([5, 58, flowZ], [32.5, 53.2, flowZ], COLORS.flow, 0.8);
	addArrow([18, 49, flowZ], [18, 46.2, flowZ], COLORS.flow, 0.75);
	addArrow([27, 49, flowZ], [27, 46.2, flowZ], COLORS.flow, 0.75);
	addArrow([36, 49, flowZ], [36, 46.2, flowZ], COLORS.flow, 0.75);
	addArrow([18, 45, flowZ], [24, 39.6, flowZ], COLORS.flow, 0.7);
	addArrow([27, 45, flowZ], [27, 39.6, flowZ], COLORS.flow, 0.75);
	addArrow([36, 45, flowZ], [31, 39.6, flowZ], COLORS.flow, 0.7);
	addArrow([27, 32.5, flowZ], [27, 31.7, flowZ], COLORS.flow, 0.7);
	addArrow([31, 30, flowZ], [35.5, 30, flowZ], COLORS.flow, 0.7);
	addArrow([40, 30, flowZ], [44.5, 37.5, flowZ], COLORS.flow, 0.7);
	addArrow([48, 38, flowZ], [5, 51, flowZ], COLORS.flow, 0.7);
	addArrow([0, 51, flowZ], [0, 48.2, flowZ], COLORS.processed, 0.8);
	addArrow([0, 47.5, flowZ], [0, 40.3, flowZ], COLORS.processed, 0.8);
	addArrow([0, 37.7, flowZ], [0, 34.3, flowZ], COLORS.processed, 0.8);
	addArrow([-5, 33, flowZ], [-23.5, 31.5, flowZ], COLORS.flow, 0.75);
	addArrow([-23.5, 29, flowZ], [-17.5, 29, flowZ], COLORS.flow, 0.7);
	addArrow([-14, 29, flowZ], [-23.5, 24, flowZ], COLORS.flow, 0.7);
	addArrow([-23.5, 20, flowZ], [-5, 24, flowZ], COLORS.flow, 0.7);
	addArrow([0, 24, flowZ], [0, 21.2, flowZ], COLORS.processed, 0.8);
	addArrow([0, 20.7, flowZ], [0, 13.3, flowZ], COLORS.processed, 0.8);
	addArrow([0, 10.7, flowZ], [0, 7.2, flowZ], COLORS.processed, 0.8);
	if (spec.hasPerLayer) {
<<<<<<< Updated upstream:assets/llm/llm.js
		addArrow([22, 8, flowZ], [5, 6, flowZ], COLORS.flow, 0.7);
	}
	addArrow([0, 6, flowZ], [0, -2.7, flowZ], COLORS.processed, 0.8);
	addArrow([0, -5.3, flowZ], [0, -9.5, flowZ], COLORS.processed, 0.8);
	addArrow([0, -14.5, flowZ], [0, -17, flowZ], COLORS.processed, 0.8);
	addArrow([0, -21, flowZ], [0, -23.5, flowZ], COLORS.processed, 0.8);
	addArrow([0, -26.5, flowZ], [0, -30.5, flowZ], COLORS.processed, 0.8);
=======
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

function headStackZ(item, index) {
	if (!item || !item.headInfo) return 0.6;
	const step = HEAD_STACK_DEPTH / item.headInfo.heads;
	return -HEAD_STACK_DEPTH / 2 + (index + 0.5) * step;
}

function addSkeletonSkipArrow(source, target, sourceZ, targetZ, opacity, lane = 0) {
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
		color: COLORS.flow,
		transparent: true,
		opacity,
		depthWrite: false,
	});
	const tube = new THREE.Mesh(new THREE.TubeGeometry(tubeCurve, 28, 0.075, 4, false), material);
	modelGroup.add(tube);
	const head = new THREE.Mesh(new THREE.ConeGeometry(0.15, headHeight, 8), material);
	head.position.copy(tip).addScaledVector(direction, -headHeight / 2);
	head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
	modelGroup.add(head);
}

function addSkeletonEdge(source, target, isWeight = false) {
	if (!source || !target) return;
	if (isWeight) {
		const direction = target.x >= source.x ? 1 : -1;
		addArrow(
			[source.x + (source.w / 2) * direction, source.y, 0.6],
			[target.x - (target.w / 2) * direction, target.y, 0.6],
			COLORS.line,
			0.36
		);
		return;
	}
	const sourceHeads = source.headInfo ? source.headInfo.heads : 1;
	const targetHeads = target.headInfo ? target.headInfo.heads : 1;
	const count = Math.max(1, Math.min(sourceHeads, targetHeads));
	const skip = Math.abs((target.rank || 0) - (source.rank || 0)) > 3;
	for (let index = 0; index < count; index++) {
		const sourceIndex = source.headInfo
			? (count === 1 ? Math.floor(sourceHeads / 2) : Math.round((index / (count - 1)) * (sourceHeads - 1)))
			: 0;
		const targetIndex = target.headInfo
			? (count === 1 ? Math.floor(targetHeads / 2) : Math.round((index / (count - 1)) * (targetHeads - 1)))
			: 0;
		const sourceZ = source.headInfo ? headStackZ(source, sourceIndex) : 0.6;
		const targetZ = target.headInfo ? headStackZ(target, targetIndex) : 0.6;
		const opacity = count > 1 ? 0.36 : 0.5;
		if (skip) {
			const lane = ((source.rank || 0) * 3 + (target.rank || 0)) % 4;
			addSkeletonSkipArrow(source, target, sourceZ, targetZ, opacity, lane);
		} else {
			addArrow(
				[source.x, source.y - source.h / 2, sourceZ],
				[target.x, target.y + target.h / 2, targetZ],
				COLORS.flow,
				opacity
			);
		}
	}
}

function addResidualArrow(source, target, sourceColumn, targetColumn) {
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

function addSkeletonCrossArrow(source, target) {
	const z = 0.6;
	const from = new THREE.Vector3(source.x + source.w / 2, source.y, z);
	const to = new THREE.Vector3(target.x - target.w / 2, target.y, z);
	if (from.distanceToSquared(to) < 0.001) return;
	const midX = (from.x + to.x) / 2;
	const controlA = new THREE.Vector3(midX, from.y, z);
	const controlB = new THREE.Vector3(midX, to.y, z);
	const curve = new THREE.CubicBezierCurve3(from, controlA, controlB, to);
	const direction = curve.getTangentAt(1).normalize();
	const headHeight = 0.48;
	const tip = to.clone();
	const tubeEnd = tip.clone().addScaledVector(direction, -headHeight);
	const tubeCurve = new THREE.CubicBezierCurve3(from, controlA, controlB, tubeEnd);
	const material = new THREE.MeshBasicMaterial({
		color: COLORS.flow,
		transparent: true,
		opacity: 0.32,
		depthWrite: false,
	});
	const tube = new THREE.Mesh(new THREE.TubeGeometry(tubeCurve, 26, 0.08, 4, false), material);
	modelGroup.add(tube);
	const head = new THREE.Mesh(new THREE.ConeGeometry(0.16, headHeight, 8), material);
	head.position.copy(tip).addScaledVector(direction, -headHeight / 2);
	head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
	modelGroup.add(head);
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
	} else if (HEAD_OPS.has(node.op) && shape[0] >= 2 && shape[0] <= 16) {
		axis = 0;
		heads = shape[0];
	} else if (Number.isFinite(attrs.head_dim) && shape[0] >= 2 && shape[0] <= 16) {
		axis = 0;
		heads = shape[0];
	}
	if (axis < 0 || heads < 2 || heads > 16) return null;
	return {
		axis,
		heads,
		faceShape: shape.filter((_, index) => index !== axis),
	};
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
	const columnGap = 12;
	const rankGap = 4.5;
	const labelSpace = 2.2;
	const itemGap = 3.2;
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
		for (const rank of rankNumbers) {
			const groupNodes = localGroups.get(rank);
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
				itemX += slotW + itemGap;
			}
			column.items.push(...groupItems);
			column.width = Math.max(column.width || 0, groupWidth);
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
			const step = HEAD_STACK_DEPTH / item.headInfo.heads;
			const slabDepth = Math.max(0.07, step * 0.28);
			const geometry = new THREE.BoxGeometry(item.w, item.h, slabDepth);
			mesh = new THREE.InstancedMesh(geometry, material, item.headInfo.heads);
			const dummy = new THREE.Object3D();
			for (let index = 0; index < item.headInfo.heads; index++) {
				dummy.position.set(0, 0, -HEAD_STACK_DEPTH / 2 + (index + 0.5) * step);
				dummy.updateMatrix();
				mesh.setMatrixAt(index, dummy.matrix);
			}
			mesh.instanceMatrix.needsUpdate = true;
			const shade = new THREE.Color();
			for (let index = 0; index < item.headInfo.heads; index++) {
				const amount = item.headInfo.heads === 1 ? 1 : index / (item.headInfo.heads - 1);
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
			const wire = new THREE.InstancedMesh(wireGeometry, wireMaterial, item.headInfo.heads);
			for (let index = 0; index < item.headInfo.heads; index++) {
				dummy.position.set(0, 0, -HEAD_STACK_DEPTH / 2 + (index + 0.5) * step);
				dummy.updateMatrix();
				wire.setMatrixAt(index, dummy.matrix);
			}
			wire.instanceMatrix.needsUpdate = true;
			mesh.add(wire);
			mesh.computeBoundingSphere();
		} else {
			mesh = new THREE.Mesh(new THREE.BoxGeometry(item.w, item.h, 0.8), material);
		}
		mesh.position.set(item.x, item.y, 0);
		mesh.frustumCulled = false;
		const outlineDepth = item.headInfo ? HEAD_STACK_DEPTH + 0.04 : 0.84;
		const outline = new THREE.LineSegments(
			new THREE.EdgesGeometry(new THREE.BoxGeometry(item.w + 0.035, item.h + 0.035, outlineDepth)),
			new THREE.LineBasicMaterial({
				color: outlineColor,
				transparent: true,
				opacity: item.kind === 'weight' ? 0.95 : 0.5,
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
		item.labelObject = addLabel(item.label, item.x, item.y + item.h / 2 + 0.55, 0.95, {
			kind: item.kindClass,
			major: item.kind === 'node' || item.kind === 'weight',
		});
	}

	for (const node of nodes) {
		const target = nodeItems.get(node.id);
		if (!target) continue;
		for (const input of node.inputs) {
			const producer = producerByTensor.get(input);
			if (!producer) continue;
			const source = nodeItems.get(producer);
			if (!source) continue;
			if (source.columnKey === target.columnKey) addSkeletonEdge(source, target);
			else addSkeletonCrossArrow(source, target);
		}
		const weight = weightItems.get(node.id);
		if (weight) addSkeletonEdge(weight, target, true);
	}

	let previousResidual = null;
	let previousColumn = null;
	for (const meta of columnOrder) {
		const column = columns.get(meta.key);
		if (!column) continue;
		const inputNode = column.nodes.find((node) => node.op === 'input');
		if (previousResidual && previousColumn && inputNode) {
			addResidualArrow(previousResidual, nodeItems.get(inputNode.id), previousColumn, column);
		}
		const residualNode = [...column.nodes].reverse().find((node) => node.section === 'mlp' && (node.op === 'residual_add' || node.op === 'hc_post'));
		if (residualNode) {
			previousResidual = nodeItems.get(residualNode.id);
			previousColumn = column;
		}
	}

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
	finalizeBuild();
	setPanelStatus(`Rendered data-flow skeleton · ${totalLayers} layers · ${nodes.length} ops · ${skeleton.graph.edges.length} edges · shape-only weights + activations.`);
>>>>>>> Stashed changes:tools/llm/assets/llm.js
}

function renderArchitecture(spec) {
	currentSpec = spec;
<<<<<<< Updated upstream:assets/llm/llm.js
=======
	currentView = 'architecture';
	document.body.classList.remove('llm-skeleton-active');
>>>>>>> Stashed changes:tools/llm/assets/llm.js
	clearScene();
	viewBounds = new THREE.Box3(new THREE.Vector3(-72, -45, -16), new THREE.Vector3(64, 100, 16));
	buildArchitectureScene(spec);
	updateModelCard(spec.title, architectureStats(spec));
	finalizeBuild();
	setPanelStatus(
		`Rendered ${spec.title} · ${spec.layers} layers · ${fmtNumber(spec.hidden)} hidden${spec.multimodal ? ' · text backbone' : ''}.`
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
	const direction = new THREE.Vector3(1.1, 0.35, 0.9).normalize();
	camera.position.copy(center).add(direction.multiplyScalar(distance));
	controls.target.copy(center);
	controls.minDistance = distance * 0.08;
	controls.maxDistance = distance * 2.8;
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
		material.emissiveIntensity = hovered.userData.baseEmissive;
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
<<<<<<< Updated upstream:assets/llm/llm.js
=======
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
>>>>>>> Stashed changes:tools/llm/assets/llm.js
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

<<<<<<< Updated upstream:assets/llm/llm.js
if (visualizeButton) {
	visualizeButton.addEventListener('click', () => {
		try {
			const spec = parseConfigText(specInput ? specInput.value : '');
			renderArchitecture(spec);
		} catch (error) {
			console.error(error);
			setPanelStatus(error && error.message ? error.message : 'Could not read this config.', true);
		}
	});
}

if (demoButton) {
	demoButton.addEventListener('click', () => {
		renderNanoGpt();
	});
}

function setWeightMode(mode) {
	weightRenderMode = mode;
	const compact = mode === 'compact';
	if (weightCompactButton) {
		weightCompactButton.classList.toggle('is-active', compact);
		weightCompactButton.setAttribute('aria-pressed', String(compact));
	}
	if (weightExpandedButton) {
		weightExpandedButton.classList.toggle('is-active', !compact);
		weightExpandedButton.setAttribute('aria-pressed', String(!compact));
	}
	if (currentSpec) {
		renderArchitecture(currentSpec);
	} else {
		setPanelStatus(`Weight detail set to ${compact ? 'compact' : 'expanded'}. It will apply to the next parsed architecture.`);
=======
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
>>>>>>> Stashed changes:tools/llm/assets/llm.js
	}
	previewSkeletonText(raw);
	renderSkeleton(skeleton);
	return skeleton;
}

<<<<<<< Updated upstream:assets/llm/llm.js
if (weightCompactButton) {
	weightCompactButton.addEventListener('click', () => setWeightMode('compact'));
}
if (weightExpandedButton) {
	weightExpandedButton.addEventListener('click', () => setWeightMode('expanded'));
}

if (specInput) {
	specInput.addEventListener('keydown', (event) => {
		if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
			event.preventDefault();
			if (visualizeButton) visualizeButton.click();
=======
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
>>>>>>> Stashed changes:tools/llm/assets/llm.js
		}
	});
}

<<<<<<< Updated upstream:assets/llm/llm.js
=======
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

>>>>>>> Stashed changes:tools/llm/assets/llm.js
function animate() {
	controls.update();
	const distance = camera.position.distanceTo(controls.target);
	const labelScale = THREE.MathUtils.clamp(initialDistance / distance, 0.35, 2.4);
	if (Math.abs(labelScale - currentLabelScale) > 0.01) {
		currentLabelScale = labelScale;
		stage.style.setProperty('--label-scale', labelScale.toFixed(3));
	}
	renderer.render(scene, camera);
	labelRenderer.render(scene, camera);
}

<<<<<<< Updated upstream:assets/llm/llm.js
=======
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
>>>>>>> Stashed changes:tools/llm/assets/llm.js
try {
	renderNanoGpt();
	window.addEventListener('resize', resize);
	if (typeof ResizeObserver !== 'undefined') {
		new ResizeObserver(resize).observe(stage);
	}
	resetButton.disabled = false;
	renderer.setAnimationLoop(animate);
<<<<<<< Updated upstream:assets/llm/llm.js
	requestAnimationFrame(() => loading.classList.add('is-hidden'));
} catch (error) {
	console.error(error);
	loading.textContent = 'Could not start the visualization.';
	loading.classList.add('is-error');
=======
	try {
		await loadSampleSkeleton(NANO_SKELETON_URL, 'nano-gpt');
		loading.classList.add('is-hidden');
	} catch (error) {
		console.error(error);
		setPanelStatus(error && error.message ? error.message : 'Could not load the sample skeleton.', true);
		loading.textContent = error && error.message ? `Could not load the sample skeleton: ${error.message}` : 'Could not load the sample skeleton.';
		loading.classList.add('is-error');
	}
>>>>>>> Stashed changes:tools/llm/assets/llm.js
}
