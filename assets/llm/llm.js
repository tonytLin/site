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
const specInput = document.getElementById('llm-spec');
const visualizeButton = document.getElementById('llm-visualize');
const demoButton = document.getElementById('llm-demo');
const panelStatus = document.getElementById('llm-panel-status');
const weightCompactButton = document.getElementById('llm-weights-compact');
const weightExpandedButton = document.getElementById('llm-weights-expanded');

const COLORS = {
	weight: 0x4b5fe0,
	processed: 0x4fba67,
	line: 0x9aa4b2,
	lineStrong: 0x7d889a,
	flow: 0x2f8f4f,
};

const LAYER_TOP = 44;
const LAYER_GAP = 46;
const LAYER_BOTTOM_OFFSET = 42;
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

	const label = new CSS2DObject(element);
	label.position.set(x, y, z);
	label.center.set(options.centerX ?? 0.5, options.centerY ?? 1);
	modelGroup.add(label);
	return label;
}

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
		addArrow([22, 8, flowZ], [5, 6, flowZ], COLORS.flow, 0.7);
	}
	addArrow([0, 6, flowZ], [0, -2.7, flowZ], COLORS.processed, 0.8);
	addArrow([0, -5.3, flowZ], [0, -9.5, flowZ], COLORS.processed, 0.8);
	addArrow([0, -14.5, flowZ], [0, -17, flowZ], COLORS.processed, 0.8);
	addArrow([0, -21, flowZ], [0, -23.5, flowZ], COLORS.processed, 0.8);
	addArrow([0, -26.5, flowZ], [0, -30.5, flowZ], COLORS.processed, 0.8);
}

function renderArchitecture(spec) {
	currentSpec = spec;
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
	const direction = new THREE.Vector3(0.65, 0.18, 1).normalize();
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
	const x = Math.min(event.clientX - rect.left + 12, rect.width - 235);
	const y = Math.min(event.clientY - rect.top + 12, rect.height - 70);
	tooltip.replaceChildren();
	const name = document.createElement('strong');
	name.textContent = mesh.userData.name;
	const kind = document.createElement('span');
	kind.textContent = mesh.userData.kind === 'weight' ? 'Weight' : 'Processed';
	tooltip.append(name, kind);
	if (mesh.userData.shape) {
		const shape = document.createElement('span');
		shape.className = 'llm-tooltip-shape';
		shape.textContent = mesh.userData.shape;
		tooltip.append(shape);
	}
	tooltip.style.left = `${Math.max(8, x)}px`;
	tooltip.style.top = `${Math.max(8, y)}px`;
	tooltip.classList.add('is-visible');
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
	}
}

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
		}
	});
}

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

try {
	renderNanoGpt();
	window.addEventListener('resize', resize);
	if (typeof ResizeObserver !== 'undefined') {
		new ResizeObserver(resize).observe(stage);
	}
	resetButton.disabled = false;
	renderer.setAnimationLoop(animate);
	requestAnimationFrame(() => loading.classList.add('is-hidden'));
} catch (error) {
	console.error(error);
	loading.textContent = 'Could not start the visualization.';
	loading.classList.add('is-error');
}
