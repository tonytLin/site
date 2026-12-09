import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { loadTrace } from './trace-utils.js';

const stage = document.getElementById('llm-viewport');
const loading = document.getElementById('llm-loading');
const tooltip = document.getElementById('llm-tooltip');
const resetButton = document.getElementById('llm-reset');
const modelCard = document.getElementById('llm-model-card');
const panel = document.getElementById('llm-panel');
const panelToggle = document.getElementById('llm-panel-toggle');
const panelToggleIcon = panelToggle ? panelToggle.querySelector('.llm-panel-toggle-icon') : null;
const themeToggle = document.getElementById('llm-theme-toggle');
const traceButton = document.getElementById('llm-load-trace');
const traceInput = document.getElementById('llm-trace-input');
const renderTraceButton = document.getElementById('llm-render-trace');
const openTraceButton = document.getElementById('llm-open-trace');
const traceFileInput = document.getElementById('llm-trace-file');
const modeTraceButton = document.getElementById('llm-mode-trace');
const modeSkeletonButton = document.getElementById('llm-mode-skeleton');
const traceLabel = document.getElementById('llm-trace-label');
const NANO_TRACE_URL = '/assets/llm/traces/nano-gpt-cbabbc.json';
const NANO_SKELETON_URL = '/assets/llm/skeletons/nano-gpt.json';
let sourceMode = 'trace';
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

const TRACE_ACCENTS = {
	light: { weight: 0xb45309, processed: 0x0369a1 },
	dark: { weight: 0xfbbf24, processed: 0x38bdf8 },
};

const SKELETON_COLORS = {
	light: { embedding: 0x9aa8ba, attention: 0x8496ad, mlp: 0x8b9d8f, output: 0xa69780 },
	dark: { embedding: 0x46566b, attention: 0x52647b, mlp: 0x4c5f52, output: 0x6a5b49 },
};

const SKELETON_WEIGHT_COLORS = {
	light: 0xd7b98c,
	dark: 0x6f5a3b,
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
let currentTrace = null;
let currentView = 'architecture';
let currentSkeleton = false;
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

	const label = new CSS2DObject(element);
	label.position.set(x, y, z);
	label.center.set(options.centerX ?? 0.5, options.centerY ?? 1);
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

function addArrow(start, end, color = COLORS.line, opacity = 0.65) {
	const from = new THREE.Vector3(start[0], start[1], start[2] ?? 0);
	const to = new THREE.Vector3(end[0], end[1], end[2] ?? 0);
	const dx = to.x - from.x;
	const dy = to.y - from.y;
	if (Math.abs(dx) + Math.abs(dy) < 0.01) return;

	const horizontal = Math.abs(dy) < 0.55 && Math.abs(dx) > 0.05;

	const headHeight = 0.5;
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
		const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 24, 0.1, 5, false), material);
		modelGroup.add(tube);
		const head = new THREE.Mesh(new THREE.ConeGeometry(0.18, headHeight, 8), material);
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
	const head = new THREE.Mesh(new THREE.ConeGeometry(0.18, headHeight, 8), material);
	head.position.copy(to).addScaledVector(direction, -headHeight / 2);
	head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
	modelGroup.add(head);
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


function traceBlockSize(shape) {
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

function traceTensorGrid(shape) {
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
	return { rows: Math.max(1, rows), cols: Math.max(1, cols) };
}

function traceHeatmapTexture(tensorInfo, values) {
	const { rows: origRows, cols: origCols } = traceTensorGrid(tensorInfo.shape);
	const displayRows = Math.min(origRows, 64);
	const displayCols = Math.min(origCols, 64);
	const size = 128;
	const canvas = document.createElement('canvas');
	canvas.width = size;
	canvas.height = size;
	const ctx = canvas.getContext('2d');
	const dark = currentTheme === 'dark';
	const background = dark ? '#1b2330' : '#eef1f6';
	const zero = dark ? '#465366' : '#cbd5e1';
	const positive = dark ? '#f0a45c' : '#d97706';
	const negative = dark ? '#5b8def' : '#4f63d8';
	ctx.fillStyle = background;
	ctx.fillRect(0, 0, size, size);
	let maxAbs = 0;
	for (let i = 0; i < values.length; i++) {
		const value = Number(values[i]);
		if (Number.isFinite(value)) maxAbs = Math.max(maxAbs, Math.abs(value));
	}
	if (!maxAbs) maxAbs = 1;
	const cellW = size / displayCols;
	const cellH = size / displayRows;
	for (let row = 0; row < displayRows; row++) {
		const sourceRow = Math.min(origRows - 1, Math.floor((row * origRows) / displayRows));
		for (let col = 0; col < displayCols; col++) {
			const sourceCol = Math.min(origCols - 1, Math.floor((col * origCols) / displayCols));
			const value = Number(values[sourceRow * origCols + sourceCol]);
			let color = zero;
			if (Number.isFinite(value)) {
				const amount = Math.min(1, Math.abs(value) / maxAbs);
				const strength = 0.2 + amount * 0.8;
				if (amount > 0.015) {
					const source = value < 0 ? [91, 141, 239] : [240, 164, 92];
					const target = dark ? [27, 35, 48] : [238, 241, 246];
					const rgb = source.map((channel, index) => Math.round(target[index] + (channel - target[index]) * strength));
					color = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
				}
			}
			ctx.fillStyle = color;
			ctx.fillRect(col * cellW + 0.35, row * cellH + 0.35, Math.max(0.5, cellW - 0.7), Math.max(0.5, cellH - 0.7));
		}
	}
	ctx.strokeStyle = dark ? 'rgba(148, 163, 184, 0.42)' : 'rgba(100, 116, 139, 0.35)';
	ctx.lineWidth = 2;
	ctx.strokeRect(1, 1, size - 2, size - 2);
	const texture = new THREE.CanvasTexture(canvas);
	texture.colorSpace = THREE.SRGBColorSpace;
	texture.minFilter = THREE.LinearFilter;
	texture.magFilter = THREE.LinearFilter;
	return texture;
}

function traceValueSample(values) {
	const sample = [];
	for (let i = 0; i < Math.min(values.length, 8); i++) {
		const value = Number(values[i]);
		sample.push(Number.isInteger(value) ? String(value) : value.toFixed(3));
	}
	return sample.join(', ');
}

function addTraceEdge(source, target, isWeight = false) {
	if (!source || !target) return;
	const z = 0.45;
	if (isWeight) {
		const direction = target.x >= source.x ? 1 : -1;
		addArrow(
			[source.x + (source.w / 2) * direction, source.y, z],
			[target.x - (target.w / 2) * direction, target.y, z],
			COLORS.line,
			0.42
		);
		return;
	}
	addArrow(
		[source.x, source.y - source.h / 2, z],
		[target.x, target.y + target.h / 2, z],
		COLORS.flow,
		0.55
	);
}

function traceShortLabel(node) {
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
	};
	return labels[label] || label;
}

function addTraceCrossArrow(source, target) {
	const z = 0.45;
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

function renderTrace(trace, options = {}) {
	const skeleton = Boolean(options.skeleton);
	currentTrace = trace;
	currentSkeleton = skeleton;
	currentView = 'trace';
	clearScene();
	stage.classList.add('llm-trace-mode');
	document.body.classList.toggle('llm-trace-active', !skeleton);
	document.body.classList.toggle('llm-skeleton-active', skeleton);
	const traceAccents = TRACE_ACCENTS[currentTheme] || TRACE_ACCENTS.dark;
	const nodes = trace.graph.nodes;
	const nodeById = new Map(nodes.map((node) => [node.id, node]));
	const producerByTensor = new Map();
	for (const node of nodes) producerByTensor.set(node.output, node.id);
	const layerCount = Number(trace.model && trace.model.config && trace.model.config.n_layer) || 3;
	const columnKeyFor = (node) => {
		if (node.section === 'embedding') return 'embedding';
		if (node.section === 'output') return 'output';
		return `layer:${node.layer}`;
	};
	const columnOrder = [
		{ key: 'embedding', label: 'Embedding' },
		...Array.from({ length: layerCount }, (_, index) => ({ key: `layer:${index}`, label: `Layer ${index + 1}` })),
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
				const outputInfo = trace.tensors[node.output];
				if (!outputInfo) continue;
				const size = traceBlockSize(outputInfo.shape);
				const main = {
					kind: 'node',
					node,
					tensorId: node.output,
					tensorInfo: outputInfo,
					label: traceShortLabel(node),
					name: node.label,
					w: size.w,
					h: size.h,
					kindClass: 'processed',
					columnKey: meta.key,
					rank,
				};
				const weightId = node.attrs && node.attrs.weight;
				if (weightId && trace.tensors[weightId]) {
					const weightInfo = trace.tensors[weightId];
					const weightSize = traceBlockSize(weightInfo.shape);
					const weight = {
						kind: 'weight',
						node,
						tensorId: weightId,
						tensorInfo: weightInfo,
						label: 'W',
						name: `${node.label} weight`,
						w: Math.max(3.5, weightSize.w * 0.82),
						h: Math.max(2.1, weightSize.h * 0.82),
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
			const groupWidth = groupItems.reduce((sum, item) => sum + item.w, 0) + itemGap * (groupItems.length - 1);
			let itemX = -groupWidth / 2;
			for (const item of groupItems) {
				item.relX = itemX + item.w / 2;
				item.y = centerY;
				itemX += item.w + itemGap;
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
		let values = null;
		let material;
		if (skeleton) {
			const sectionColor = item.kind === 'weight'
				? (SKELETON_WEIGHT_COLORS[currentTheme] || SKELETON_WEIGHT_COLORS.dark)
				: ((SKELETON_COLORS[currentTheme] || SKELETON_COLORS.dark)[item.node.section] || COLORS.processed);
			material = new THREE.MeshStandardMaterial({
				color: sectionColor,
				roughness: 0.68,
				metalness: 0.03,
				emissive: new THREE.Color(0x9aa9c0),
				emissiveIntensity: 0,
			});
		} else {
			try {
				values = trace.tensor(item.tensorId);
			} catch (error) {
				values = new Float32Array([0]);
			}
			const texture = traceHeatmapTexture(item.tensorInfo, values);
			material = new THREE.MeshStandardMaterial({
				map: texture,
				roughness: 0.62,
				metalness: 0.04,
				emissive: new THREE.Color(0x9aa9c0),
				emissiveIntensity: 0,
			});
		}
		const mesh = new THREE.Mesh(new THREE.BoxGeometry(item.w, item.h, 0.8), material);
		mesh.position.set(item.x, item.y, 0);
		mesh.frustumCulled = false;
		const outlineColor = item.kind === 'weight' ? traceAccents.weight : (skeleton ? COLORS.line : traceAccents.processed);
		const outline = new THREE.LineSegments(
			new THREE.EdgesGeometry(new THREE.BoxGeometry(item.w + 0.035, item.h + 0.035, 0.84)),
			new THREE.LineBasicMaterial({
				color: outlineColor,
				transparent: true,
				opacity: skeleton ? 0.5 : (item.kind === 'weight' ? 0.95 : 0.42),
				depthWrite: false,
			})
		);
		outline.renderOrder = 2;
		mesh.add(outline);
		mesh.userData = {
			name: item.name || item.label,
			kind: item.kindClass,
			w: item.w,
			h: item.h,
			d: 0.8,
			shape: `[${item.tensorInfo.shape.join(', ')}]`,
			traceOp: item.node && item.node.op ? `${item.node.op}${item.node.attrs && item.node.attrs.operation ? ` · ${item.node.attrs.operation}` : ''}` : 'parameter',
			traceSample: skeleton ? '' : traceValueSample(values),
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
			if (source.columnKey === target.columnKey) addTraceEdge(source, target);
			else addTraceCrossArrow(source, target);
		}
		const weight = weightItems.get(node.id);
		if (weight) addTraceEdge(weight, target, true);
	}

	for (const meta of columnOrder) {
		const column = columns.get(meta.key);
		if (!column) continue;
		addLabel(meta.label, column.centerX, 1.4, 1.2, {
			section: true,
			centerX: 0.5,
			centerY: 0.5,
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

	const contentBounds = new THREE.Box3().setFromObject(modelGroup);
	if (!contentBounds.isEmpty()) {
		viewBounds.copy(contentBounds).expandByScalar(5);
		viewBounds.max.y += 24;
	}
	const tensorCount = Object.keys(trace.tensors).length;
	if (skeleton) {
		const modelName = (trace.model && (trace.model.name || trace.model.id)) || 'model';
		const sequenceLength = trace.input && Number.isFinite(trace.input.sequence_length) ? trace.input.sequence_length : '—';
		updateModelCard(`${modelName} · data-flow skeleton`, [
			`${layerCount} layers · ${nodes.length} ops`,
			`${tensorCount} tensor shapes · weights + activations · no values`,
			`sequence ${sequenceLength} · static structure only`,
		]);
		finalizeBuild();
		setPanelStatus(`Rendered data-flow skeleton · ${nodes.length} ops · ${trace.graph.edges.length} edges · weight + activation shapes only, no values.`);
	} else {
		updateModelCard('nano-gpt · inference trace', [
			'3 layers · 3 heads · 48 channels',
			`${nodes.length} ops · ${tensorCount} tensors · float32`,
			`${trace.input.prompt} → ${trace.output.next_token} (${(trace.output.last_token_probability * 100).toFixed(2)}%)`,
		]);
		finalizeBuild();
		setPanelStatus(`Rendered nano-gpt inference trace · ${nodes.length} ops · ${trace.graph.edges.length} edges · fixed weights use amber outlines and W labels; activations use cyan outlines.`);
	}
}

function renderArchitecture(spec) {
	currentSpec = spec;
	currentView = 'architecture';
	currentTrace = null;
	stage.classList.remove('llm-trace-mode');
	document.body.classList.remove('llm-trace-active');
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
	const direction = new THREE.Vector3(0.65, 0.18, 1).normalize();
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
	if (mesh.userData.traceOp) {
		const op = document.createElement('span');
		op.className = 'llm-tooltip-op';
		op.textContent = mesh.userData.traceOp;
		tooltip.append(op);
	}
	if (mesh.userData.traceSample) {
		const sample = document.createElement('span');
		sample.className = 'llm-tooltip-sample';
		sample.textContent = mesh.userData.traceSample;
		tooltip.append(sample);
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

function validateTrace(trace) {
	if (!trace || typeof trace !== 'object') throw new Error('Trace must be a JSON object.');
	if (!trace.graph || !Array.isArray(trace.graph.nodes)) throw new Error('Trace is missing graph.nodes.');
	if (!trace.tensors || typeof trace.tensors !== 'object') throw new Error('Trace is missing tensors.');
	if (!trace.input || !Array.isArray(trace.input.tokens)) throw new Error('Trace is missing input.tokens.');
	return trace;
}

function validateSkeleton(skeleton) {
	if (!skeleton || typeof skeleton !== 'object') throw new Error('Skeleton must be a JSON object.');
	if (!skeleton.graph || !Array.isArray(skeleton.graph.nodes)) throw new Error('Skeleton is missing graph.nodes.');
	if (!skeleton.tensors || typeof skeleton.tensors !== 'object') throw new Error('Skeleton is missing tensors.');
	return skeleton;
}

const SOURCE_MODE_COPY = {
	trace: {
		label: 'Trace JSON or URL',
		placeholder: 'Paste a trace JSON object or a URL to a .json trace…',
		render: 'Render trace',
		sample: 'Load nano-gpt sample',
		note: 'Traces are recorded inference runs: operations, tensor shapes, and values. A config.json alone is not enough; generate traces offline from the model implementation, weights, and tokenizer.',
		status: 'Trace mode: paste a trace JSON/URL or open a trace file.',
	},
	skeleton: {
		label: 'Static skeleton JSON or URL',
		placeholder: 'Paste a static data-flow skeleton or a URL to a .json skeleton…',
		render: 'Render skeleton',
		sample: 'Load nano-gpt skeleton',
		note: 'Skeletons contain operations, tensor shapes, and edges only. Fixed-weight and activation blocks may appear as shape-only blocks; there are no tensor values, tokenizer, heatmaps, or final inference result.',
		status: 'Skeleton mode: paste a static data-flow skeleton or open a skeleton file.',
	},
};

function setSourceMode(mode) {
	sourceMode = mode === 'skeleton' ? 'skeleton' : 'trace';
	const copy = SOURCE_MODE_COPY[sourceMode];
	if (modeTraceButton) {
		modeTraceButton.classList.toggle('is-active', sourceMode === 'trace');
		modeTraceButton.setAttribute('aria-pressed', String(sourceMode === 'trace'));
	}
	if (modeSkeletonButton) {
		modeSkeletonButton.classList.toggle('is-active', sourceMode === 'skeleton');
		modeSkeletonButton.setAttribute('aria-pressed', String(sourceMode === 'skeleton'));
	}
	if (traceLabel) traceLabel.textContent = copy.label;
	if (traceInput) {
		traceInput.placeholder = copy.placeholder;
		traceInput.setAttribute('aria-label', copy.label);
	}
	if (renderTraceButton) renderTraceButton.textContent = copy.render;
	if (traceButton) traceButton.textContent = copy.sample;
	const note = document.getElementById('llm-panel-note');
	if (note) note.textContent = copy.note;
	setPanelStatus(copy.status);
}

async function loadSource(source, label) {
	const text = String(source || '').trim();
	if (!text) throw new Error(sourceMode === 'skeleton' ? 'Paste a skeleton JSON object or URL first.' : 'Paste a trace JSON object or URL first.');
	setPanelStatus(`Loading ${label}…`);
	let data;
	if (text.startsWith('{')) data = JSON.parse(text);
	else data = await loadTrace(text);
	if (sourceMode === 'skeleton') {
		data = validateSkeleton(data);
		renderTrace(data, { skeleton: true });
	} else {
		data = validateTrace(data);
		renderTrace(data, { skeleton: false });
	}
	return data;
}

async function fetchSourceData(url) {
	const response = await fetch(url, { cache: 'no-store' });
	if (!response.ok) throw new Error(`Could not load ${url} (${response.status}).`);
	const text = await response.text();
	return { text, data: JSON.parse(text) };
}

async function loadSampleSource() {
	if (sourceMode === 'skeleton') {
		setPanelStatus('Loading nano-gpt data-flow skeleton…');
		const { text, data } = await fetchSourceData(NANO_SKELETON_URL);
		const skeleton = validateSkeleton(data);
		if (traceInput) {
			traceInput.value = text;
			traceInput.scrollTop = 0;
			traceInput.scrollLeft = 0;
		}
		renderTrace(skeleton, { skeleton: true });
	} else {
		setPanelStatus('Loading nano-gpt inference trace…');
		const { text, data } = await fetchSourceData(NANO_TRACE_URL);
		const trace = validateTrace(data);
		if (traceInput) {
			traceInput.value = text;
			traceInput.scrollTop = 0;
			traceInput.scrollLeft = 0;
		}
		renderTrace(trace, { skeleton: false });
	}
}

if (modeTraceButton) modeTraceButton.addEventListener('click', () => setSourceMode('trace'));
if (modeSkeletonButton) modeSkeletonButton.addEventListener('click', () => setSourceMode('skeleton'));

if (traceButton) {
	traceButton.addEventListener('click', async () => {
		traceButton.disabled = true;
		try {
			await loadSampleSource();
		} catch (error) {
			console.error(error);
			setPanelStatus(error && error.message ? error.message : 'Could not load the sample.', true);
		} finally {
			traceButton.disabled = false;
		}
	});
}

if (renderTraceButton) {
	renderTraceButton.addEventListener('click', async () => {
		renderTraceButton.disabled = true;
		try {
			await loadSource(traceInput ? traceInput.value : '', sourceMode);
		} catch (error) {
			console.error(error);
			setPanelStatus(error && error.message ? error.message : `Could not load this ${sourceMode}.`, true);
		} finally {
			renderTraceButton.disabled = false;
		}
	});
}

if (openTraceButton && traceFileInput) {
	openTraceButton.addEventListener('click', () => traceFileInput.click());
	traceFileInput.addEventListener('change', async () => {
		const file = traceFileInput.files && traceFileInput.files[0];
		if (!file) return;
		openTraceButton.disabled = true;
		try {
			const text = await file.text();
			setPanelStatus(`Loading ${file.name}…`);
			let data = JSON.parse(text);
			if (sourceMode === 'skeleton') {
				data = validateSkeleton(data);
				renderTrace(data, { skeleton: true });
			} else {
				data = validateTrace(data);
				renderTrace(data, { skeleton: false });
			}
			if (traceInput) {
				traceInput.value = text.length <= 2000000 ? text : '';
				traceInput.scrollTop = 0;
				traceInput.scrollLeft = 0;
			}
		} catch (error) {
			console.error(error);
			setPanelStatus(error && error.message ? error.message : 'Could not read this file.', true);
		} finally {
			openTraceButton.disabled = false;
			traceFileInput.value = '';
		}
	});
}

setSourceMode('trace');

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
	if (rebuild && currentTrace) renderTrace(currentTrace, { skeleton: currentSkeleton });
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
		await loadSampleSource();
		loading.classList.add('is-hidden');
	} catch (error) {
		console.error(error);
		setPanelStatus(error && error.message ? error.message : 'Could not load the sample trace.', true);
		loading.textContent = error && error.message ? `Could not load the sample trace: ${error.message}` : 'Could not load the sample trace.';
		loading.classList.add('is-error');
	}
}

start();
