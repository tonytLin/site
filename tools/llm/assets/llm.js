import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { verifySkeleton } from './verify.js';
import { buildBlockExplanation, renderLatex } from './explanations.js';
import {
	renderLayerMap,
	highlightLayerMapTile,
	clearLayerMapHighlight,
	setLayerMapModalities,
	setLayerMapPinnedState,
} from './layer_map.js';
import {
	generateFromHuggingFace,
	listCachedSkeletons,
	saveCachedSkeleton,
	getCachedSkeleton,
	deleteCachedSkeleton,
	clearCachedSkeletons,
} from './hf_pyodide.js';
import {
	renderTokenJourney,
	highlightJourneyNode,
	clearJourneyHighlight,
	updateJourneyLiveData,
} from './token_journey.js';
import {
	normalizeBridgeUrl,
	checkBridgeHealth,
	detectModelHintFromServer,
	fetchBridgeGraph,
	streamBridgeInference,
	fetchBridgeTensor,
} from './llama_client.js';

/* --- DOM references ---------------------------------------------- */

const stage = document.getElementById('llm-viewport');
const loading = document.getElementById('llm-loading');
const tooltip = document.getElementById('llm-tooltip');
const resetButton = document.getElementById('llm-reset');
const headToggleButton = document.getElementById('llm-head-toggle');
const scaleToggleButton = document.getElementById('llm-scale-toggle');
const branch3DButton = document.getElementById('llm-3d-toggle');
const layerMapToggleButton = document.getElementById('llm-layermap-toggle');
const modelCardToggleButton = document.getElementById('llm-modelcard-toggle');
const flowToggleButton = document.getElementById('llm-flow-toggle');
const flowResetButton = document.getElementById('llm-flow-reset');
const flowSpeedInput = document.getElementById('llm-flow-speed');
const flowSpeedVal = document.getElementById('llm-flow-speed-val');
const flowStatus = document.getElementById('llm-flow-status');
const modalitySection = document.getElementById('llm-modality-section');
const modVisionBtn = document.getElementById('llm-mod-vision');
const modAudioBtn = document.getElementById('llm-mod-audio');
const modalityNote = document.getElementById('llm-modality-note');
const openMmGuideBtn = document.getElementById('llm-open-mm-guide');
const mmGuideModal = document.getElementById('llm-mm-guide-modal');
const mmGuideClose = document.getElementById('llm-mm-guide-close');
const modelCard = document.getElementById('llm-model-card');
const modelCardPinBtn = document.getElementById('llm-model-card-pin');
const modelCardHideBtn = document.getElementById('llm-model-card-hide');
const modelCtxWrap = document.getElementById('llm-model-context');
const modelCtxSummary = document.getElementById('llm-model-ctx-summary');
const layerMapContainer = document.getElementById('llm-layer-map');
const headStack = stage ? stage.querySelector('.llm-head-stack') : null;
const panel = document.getElementById('llm-panel');
const panelToggle = document.getElementById('llm-panel-toggle');
const panelToggleIcon = panelToggle ? panelToggle.querySelector('.llm-panel-toggle-icon') : null;
const themeToggle = document.getElementById('llm-theme-toggle');
const panelStatus = document.getElementById('llm-panel-status');

// Left-panel tabs & Token Journey
const tabControlsBtn = document.getElementById('llm-tab-controls');
const tabJourneyBtn = document.getElementById('llm-tab-journey');
const tabPanelControls = document.getElementById('llm-tab-panel-controls');
const tabPanelJourney = document.getElementById('llm-tab-panel-journey');
const journeyCountEl = document.getElementById('llm-journey-count');
const tokenJourneyEl = document.getElementById('llm-token-journey');

// Live llama.cpp
const llamaUrlInput = document.getElementById('llm-llama-url');
const llamaConnectBtn = document.getElementById('llm-llama-connect');
const llamaStatusEl = document.getElementById('llm-llama-status');
const llamaStatusTextEl = document.getElementById('llm-llama-status-text');
const llamaInferBox = document.getElementById('llm-llama-infer-box');
const llamaPromptInput = document.getElementById('llm-llama-prompt');
const llamaRunBtn = document.getElementById('llm-llama-run');
const llamaOutputEl = document.getElementById('llm-llama-output');
const llamaOpenJourneyBtn = document.getElementById('llm-llama-open-journey');
const openLlamaGuideBtn = document.getElementById('llm-open-llama-guide');
const llamaGuideModal = document.getElementById('llm-llama-modal');
const llamaGuideClose = document.getElementById('llm-llama-modal-close');

// Presets
const presetButtons = [...document.querySelectorAll('.llm-sample-actions [data-preset-url]')];
const nanoSampleButton = document.getElementById('llm-load-nano');

// HF URL + live trace + cache
const hfUrlInput = document.getElementById('llm-hf-url');
const hfGenerateButton = document.getElementById('llm-hf-generate');
const traceList = document.getElementById('llm-trace-list');
const openTraceModalBtn = document.getElementById('llm-open-trace-modal');
const cacheSection = document.getElementById('llm-cache-section');
const cacheList = document.getElementById('llm-cache-list');
const cacheClearBtn = document.getElementById('llm-cache-clear');

// JSON & File controls + Modal
const viewJsonBtn = document.getElementById('llm-view-json');
const downloadJsonBtn = document.getElementById('llm-download-json');
const openSkeletonButton = document.getElementById('llm-open-skeleton');
const skeletonFileInput = document.getElementById('llm-skeleton-file');
const jsonModal = document.getElementById('llm-json-modal');
const jsonModalClose = document.getElementById('llm-json-modal-close');
const tabJsonBtn = document.getElementById('llm-tab-json');
const tabTraceBtn = document.getElementById('llm-tab-trace');
const paneJson = document.getElementById('llm-pane-json');
const paneTrace = document.getElementById('llm-pane-trace');
const skeletonInput = document.getElementById('llm-skeleton-input');
const copyJsonBtn = document.getElementById('llm-copy-json');
const modalDownloadBtn = document.getElementById('llm-modal-download-json');
const modalOpenFileBtn = document.getElementById('llm-modal-open-file');
const renderSkeletonButton = document.getElementById('llm-render-skeleton');
const traceDetailList = document.getElementById('llm-trace-detail-list');

// Verification badge & Modal
const verifyBadge = document.getElementById('llm-verify-badge');
const verifyText = document.getElementById('llm-verify-text');
const verifyModal = document.getElementById('llm-verify-modal');
const verifyModalClose = document.getElementById('llm-verify-modal-close');
const verifySummary = document.getElementById('llm-verify-summary');
const verifyChecksEl = document.getElementById('llm-verify-checks');

// Click-to-pin Inspector card
const inspector = document.getElementById('llm-inspector');
const inspectorClose = document.getElementById('llm-inspector-close');
const inspectorTitle = document.getElementById('llm-inspector-title');
const inspectorSubtitle = document.getElementById('llm-inspector-subtitle');
const inspectorFormula = document.getElementById('llm-inspector-formula');
const inspectorSymbols = document.getElementById('llm-inspector-symbols');
const inspectorIntuition = document.getElementById('llm-inspector-intuition');
const inspectorLiveWrap = document.getElementById('llm-inspector-live-wrap');
const inspectorLiveMeta = document.getElementById('llm-inspector-live-meta');
const inspectorLiveContent = document.getElementById('llm-inspector-live-content');
const inspectorShapesWrap = document.getElementById('llm-inspector-shapes-wrap');
const inspectorShapes = document.getElementById('llm-inspector-shapes');
const inspectorLinksWrap = document.getElementById('llm-inspector-links-wrap');
const inspectorLinks = document.getElementById('llm-inspector-links');

const NANO_SKELETON_URL = '/tools/llm/assets/skeletons/nano-gpt.json';

/* --- Cohesive Light & Dark Palettes ------------------------------ */

const THEME_PALETTE = {
	light: {
		section: {
			vision: 0xbba6f2,
			audio: 0xf2b591,
			embedding: 0x9db8eb,
			attention: 0x8acbec,
			ssm: 0x76d6cf,
			encoder: 0xa5b4fc,
			mlp: 0x8cd6b9,
			output: 0xd6a9cb,
		},
		outline: {
			vision: 0x6d28d9,
			audio: 0xc2410c,
			embedding: 0x4f6fb8,
			attention: 0x1d70a2,
			ssm: 0x0f766e,
			encoder: 0x4338ca,
			mlp: 0x1f7a58,
			output: 0x8f4a7e,
		},
		weight: 0xe8be6c,
		weightOutline: 0xb4690e,
		edge: {
			data: 0x47668a,
			residual: 0xe11d48,
			shared_kv: 0x7c3aed,
			weight: 0xb45309,
		},
		line: 0x64748b,
		scheduleCard: 0xe2e8f0,
		schedule: {
			sliding: { producer: 0x60a5fa, shared: 0x1d4ed8 },
			full: { producer: 0xfb923c, shared: 0xc2410c },
			compressed: { producer: 0x2dd4bf, shared: 0x0f766e },
			ssm: { producer: 0x14b8a6, shared: 0x0f766e },
			engram: 0xdb2777,
		},
		flow: {
			node: 0x10b981,
			nodeEmissive: 0x059669,
			edge: 0x059669,
			pulse: 0x059669,
			tile: 0x0f172a,
		},
		inspect: {
			edge: 0x2563eb,
			emissive: 0x2563eb,
		},
	},
	dark: {
		section: {
			vision: 0x624ea6,
			audio: 0x9c553b,
			embedding: 0x4a6cb0,
			attention: 0x33779b,
			ssm: 0x247d7a,
			encoder: 0x4b5c99,
			mlp: 0x357c63,
			output: 0x89597c,
		},
		outline: {
			vision: 0xc4b5fd,
			audio: 0xfdba74,
			embedding: 0x8cb3f5,
			attention: 0x73c9f0,
			ssm: 0x5eead4,
			encoder: 0xa5b4fc,
			mlp: 0x74ddb7,
			output: 0xdda2ce,
		},
		weight: 0x946b2c,
		weightOutline: 0xf5b841,
		edge: {
			data: 0x8bb4e3,
			residual: 0xfb7185,
			shared_kv: 0xc084fc,
			weight: 0xe8b65a,
		},
		line: 0x64748b,
		scheduleCard: 0x1c2738,
		schedule: {
			sliding: { producer: 0x60a5fa, shared: 0x2563eb },
			full: { producer: 0xfb923c, shared: 0xc2410c },
			compressed: { producer: 0x2dd4bf, shared: 0x0f766e },
			ssm: { producer: 0x2dd4bf, shared: 0x0f766e },
			engram: 0xf472b6,
		},
		flow: {
			node: 0x4ade80,
			nodeEmissive: 0x22c55e,
			edge: 0x86efac,
			pulse: 0x86efac,
			tile: 0xffffff,
		},
		inspect: {
			edge: 0xfbbf24,
			emissive: 0x60a5fa,
		},
	},
};

function palette() {
	return THEME_PALETTE[currentTheme] || THEME_PALETTE.dark;
}

/* --- Runtime state ----------------------------------------------- */

let currentTheme = 'dark';
let currentSkeleton = null;
let currentSkeletonText = '';
let currentVerification = null;
let currentAutoMapWarning = null;
let currentTrace = [];
let activeSidebarTab = 'controls';
let cameraFocusAnim = null;
let liveTensorRequestSeq = 0;
let inspectorTopKLimit = 10;
const liveBridge = {
	connected: false,
	url: '',
	health: null,
	modeTag: '',
	supportsGraph: false,
	supportsTensor: false,
	tokens: null,
	selectedTokenPos: null,
	liveNodeStats: new Map(),
	logitLensByLayer: new Map(),
	finalTopProbs: [],
	abortController: null,
	running: false,
	lastGenerated: null,
};
let expandAllHeads = true;
let branchView3D = false;
let blockScaleMode = 'relative';
let lastLayoutIsMobile = false;
let modelCardHidden = false;
let modelCardPinned = false;
let layerMapHidden = false;
let layerMapPinned = false;
let hasLayerSchedule = false;
let layerMapWorldObj = null;
let worldHeaderInner = null;
const layerMapAnchorPos = new THREE.Vector3(0, 11.5, 1.2);
let currentLayerMapScale = 1;
let activeModalities = { vision: true, audio: true };
let modelModalities = { vision: false, audio: false };

let flowTimer = null;
let flowRunning = false;
let flowPaused = false;
let flowStep = 0;
let flowSteps = [];
let flowActiveItems = [];
let flowWaitingItems = [];
let flowDelay = 340;
let flowHighlightedLayer = null;
let flowLayerCount = 0;
let flowNodeItems = new Map();
let flowIncoming = new Map();
let flowEdgeVisuals = new Map();
let flowPulses = [];
let edgeVisualsByNode = new Map();
let sectionVisuals = { vision: [], audio: [] };
let sectionColumnLabels = { vision: null, audio: null };
let inspectedMesh = null;
let activeColumnsMap = new Map();

/* --- Three.js Scene & Lighting ----------------------------------- */

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(28, 1, 1, 3000);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.04;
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

const hemiLight = new THREE.HemisphereLight(0xffffff, 0xcbd5e1, 1.05);
scene.add(hemiLight);
const keyLight = new THREE.DirectionalLight(0xffffff, 1.55);
keyLight.position.set(80, 120, 140);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.65);
fillLight.position.set(-120, 40, -70);
scene.add(fillLight);
const rimLight = new THREE.DirectionalLight(0xffffff, 0.45);
rimLight.position.set(0, -100, 40);
scene.add(rimLight);

function syncLightingForTheme() {
	if (currentTheme === 'light') {
		hemiLight.intensity = 1.25;
		keyLight.intensity = 1.15;
		fillLight.intensity = 0.55;
		renderer.toneMappingExposure = 1.0;
	} else {
		hemiLight.intensity = 0.95;
		keyLight.intensity = 1.65;
		fillLight.intensity = 0.65;
		renderer.toneMappingExposure = 1.06;
	}
}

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

/* --- 3D Label & Line Helpers ------------------------------------- */

function addLabel(text, x, y, z, options = {}) {
	const element = document.createElement('div');
	element.className = 'llm-label';
	if (options.section) element.classList.add('llm-label--section');
	else element.classList.add(options.kind === 'weight' ? 'llm-label--weight' : 'llm-label--processed');
	if (options.key) element.classList.add('llm-label--key');
	if (!options.major && !options.section) element.classList.add('llm-label--minor');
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
	if (options.tileLetterLight) element.classList.add('llm-label--tile-letter-light');
	if (options.weightBadge) element.classList.add('llm-label--weight-badge');
	if (options.textColor) element.style.color = options.textColor;

	const length = String(text).length;
	if (options.section) {
		if (length > 14) element.classList.add('llm-label--long');
	} else if (!options.weightBadge) {
		if (length > 18) {
			element.classList.add('llm-label--very-long');
		} else if (length > 11) {
			element.classList.add('llm-label--long');
		}
	}

	const label = new CSS2DObject(element);
	label.position.set(x, y, z);
	label.center.set(options.centerX ?? 0.5, options.centerY ?? 1);
	modelGroup.add(label);
	return label;
}

function addLine(points, color, opacity = 0.4, z = 0) {
	const geometry = new THREE.BufferGeometry().setFromPoints(
		points.map(([x, y]) => new THREE.Vector3(x, y, z))
	);
	const material = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
	const line = new THREE.Line(geometry, material);
	modelGroup.add(line);
	return line;
}

/* --- Clean Rounded-Orthogonal 3D Arrow System -------------------- */

function simplifyCollinear(vectors) {
	const out = [];
	for (const v of vectors) {
		if (out.length && out[out.length - 1].distanceToSquared(v) < 0.0004) continue;
		out.push(v.clone());
	}
	if (out.length <= 2) return out;
	const cleaned = [out[0]];
	for (let i = 1; i < out.length - 1; i++) {
		const a = cleaned[cleaned.length - 1];
		const b = out[i];
		const c = out[i + 1];
		const ab = b.clone().sub(a).normalize();
		const bc = c.clone().sub(b).normalize();
		if (ab.dot(bc) > 0.999) continue;
		cleaned.push(b);
	}
	cleaned.push(out[out.length - 1]);
	return cleaned;
}

function buildRoundedCurvePath(vectors, filletRadius = 1.25) {
	const pts = simplifyCollinear(vectors);
	const path = new THREE.CurvePath();
	if (pts.length < 2) return null;
	if (pts.length === 2) {
		path.add(new THREE.LineCurve3(pts[0], pts[1]));
		return path;
	}
	let cursor = pts[0];
	for (let i = 1; i < pts.length - 1; i++) {
		const prev = pts[i - 1];
		const corner = pts[i];
		const next = pts[i + 1];
		const lenIn = prev.distanceTo(corner);
		const lenOut = corner.distanceTo(next);
		const r = Math.min(filletRadius, lenIn * 0.42, lenOut * 0.42);
		if (r < 0.05) {
			path.add(new THREE.LineCurve3(cursor, corner));
			cursor = corner;
			continue;
		}
		const dirIn = corner.clone().sub(prev).normalize();
		const dirOut = next.clone().sub(corner).normalize();
		const start = corner.clone().addScaledVector(dirIn, -r);
		const end = corner.clone().addScaledVector(dirOut, r);
		if (cursor.distanceToSquared(start) > 0.0004) {
			path.add(new THREE.LineCurve3(cursor, start));
		}
		path.add(new THREE.QuadraticBezierCurve3(start, corner, end));
		cursor = end;
	}
	if (cursor.distanceToSquared(pts[pts.length - 1]) > 0.0004) {
		path.add(new THREE.LineCurve3(cursor, pts[pts.length - 1]));
	}
	return path.curves.length ? path : null;
}

function registerNodeEdge(nodeId, visual) {
	if (!nodeId) return;
	if (!edgeVisualsByNode.has(nodeId)) edgeVisualsByNode.set(nodeId, []);
	edgeVisualsByNode.get(nodeId).push(visual);
}

function registerFlowEdge(flowKey, material, curve, fromId = null, toId = null) {
	const visual = {
		material,
		curve,
		baseColor: material.color.getHex(),
		baseOpacity: material.opacity,
	};
	if (flowKey) {
		if (!flowEdgeVisuals.has(flowKey)) flowEdgeVisuals.set(flowKey, []);
		flowEdgeVisuals.get(flowKey).push(visual);
	}
	registerNodeEdge(fromId, visual);
	registerNodeEdge(toId, visual);
	return visual;
}

function addCleanArrow(points, opts = {}) {
	if (!points || points.length < 2) return null;
	const {
		color = palette().edge.data,
		opacity = currentTheme === 'light' ? 0.8 : 0.72,
		thickness = 0.09,
		headHeight = 0.54,
		headRadius = 0.21,
		fillet = 1.25,
		flowKey = null,
		fromId = null,
		toId = null,
		bezier = false,
	} = opts;

	const vectors = simplifyCollinear(points.map((p) => new THREE.Vector3(p[0], p[1], p[2] ?? 0)));
	if (vectors.length < 2) return null;

	const tip = vectors[vectors.length - 1].clone();
	const prev = vectors[vectors.length - 2];
	const totalLen = tip.distanceTo(prev);
	if (totalLen < 0.05) return null;

	const effectiveHead = Math.min(headHeight, totalLen * 0.65);
	const effectiveRadius = headRadius * (effectiveHead / headHeight);
	const direction = tip.clone().sub(prev).normalize();
	const tubeEnd = tip.clone().addScaledVector(direction, -effectiveHead * 0.92);

	let curve;
	if (bezier && vectors.length === 2) {
		const a = vectors[0];
		const b = tubeEnd;
		const midY = (a.y + b.y) / 2;
		curve = new THREE.CubicBezierCurve3(
			a,
			new THREE.Vector3(a.x, midY, a.z),
			new THREE.Vector3(b.x, midY, b.z),
			b
		);
	} else {
		const shaftPts = vectors.slice(0, -1);
		shaftPts.push(tubeEnd);
		curve = buildRoundedCurvePath(shaftPts, fillet);
	}
	if (!curve) return null;

	const material = new THREE.MeshBasicMaterial({
		color,
		transparent: true,
		opacity,
		depthWrite: false,
	});
	const segs = (!bezier && vectors.length === 2)
		? 2
		: Math.min(96, Math.max(18, vectors.length * 14));
	const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, segs, thickness, 8, false), material);
	tube.frustumCulled = false;
	modelGroup.add(tube);

	const head = new THREE.Mesh(new THREE.ConeGeometry(effectiveRadius, effectiveHead, 12), material);
	head.position.copy(tip).addScaledVector(direction, -effectiveHead / 2);
	head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction);
	modelGroup.add(head);

	registerFlowEdge(flowKey, material, curve, fromId, toId);
	return { curve, material, mesh: tube, head };
}

function addWeightArrow(weight, target) {
	if (!weight || !target) return;
	const pal = palette();
	const dir = target.x >= weight.x ? 1 : -1;
	const z = ((weight.z || 0) + (target.z || 0)) / 2 + 0.35;
	addCleanArrow(
		[
			[weight.x + (weight.w / 2 + 0.08) * dir, weight.y, z],
			[target.x - (target.w / 2 + 0.1) * dir, target.y, z],
		],
		{
			color: pal.edge.weight,
			opacity: currentTheme === 'light' ? 0.68 : 0.56,
			thickness: 0.06,
			headHeight: 0.34,
			headRadius: 0.14,
			fillet: 0.4,
			toId: target.node?.id || null,
		}
	);
}

/* --- Flow Playback Engine ---------------------------------------- */

function clearFlowPulses() {
	for (const pulse of flowPulses) {
		modelGroup.remove(pulse.mesh);
		pulse.mesh.geometry.dispose();
		pulse.mesh.material.dispose();
	}
	flowPulses.length = 0;
}

function restoreFlowLayerTile() {
	clearLayerMapHighlight();
	flowHighlightedLayer = null;
}

function highlightFlowLayer(layer) {
	if (layer === flowHighlightedLayer) return;
	if (!Number.isFinite(layer)) {
		restoreFlowLayerTile();
		return;
	}
	highlightLayerMapTile(layer);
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
	if (item.labelObject) {
		item.labelObject.element.classList.remove('llm-label--flow-active', 'llm-label--flow-waiting');
	}
}

function resetFlowVisuals() {
	stopFlowTimer();
	clearFlowPulses();
	for (const item of flowNodeItems.values()) deactivateFlowItem(item);
	resetFlowEdges();
	restoreFlowLayerTile();
	flowActiveItems = [];
	flowWaitingItems = [];
	flowStep = 0;
	flowRunning = false;
	flowPaused = false;
	if (flowToggleButton) flowToggleButton.textContent = '▶ Play flow';
	setFlowStatus('');
	if (tokenJourneyEl) clearJourneyHighlight(tokenJourneyEl);
	if (inspectedMesh) {
		highlightInspectedConnections(inspectedMesh);
		if (tokenJourneyEl && inspectedMesh.userData.nodeId) {
			highlightJourneyNode(tokenJourneyEl, inspectedMesh.userData.nodeId);
		}
	}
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

	const signature = (entry) => `${entry.attention || ''}|${entry.kv || 'none'}|${Boolean(entry.engram)}|${Boolean(entry.loop)}|${Boolean(entry.dense)}`;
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

	const mergeNode = nodes.find((n) => n.op === 'modality_merge');
	if (mergeNode) {
		const isPreMergeEmbed = (n) => {
			if (n.section !== 'embedding' || n.layer >= 0 || n.id === mergeNode.id) return false;
			// Any embedding node before modality_merge (e.g. token/pos lookup, embed.add)
			return n.op !== 'expand_copies' && n.id !== 'embed.hc_expand';
		};
		const preEmbedIds = nodes.filter(isPreMergeEmbed).map((n) => n.id);
		const postEmbedIds = nodes
			.filter((n) => n.section === 'embedding' && n.layer < 0 && n.id !== mergeNode.id && !isPreMergeEmbed(n))
			.map((n) => n.id);

		const branches = [];
		const textLevels = topoLevels(skeleton, preEmbedIds);
		if (textLevels.length) {
			const lastLevel = textLevels[textLevels.length - 1];
			branches.push({ name: 'Text', levels: textLevels, barrierId: lastLevel[lastLevel.length - 1] });
		}
		if (activeModalities.vision) {
			const visIds = nodes.filter((n) => n.section === 'vision' && n.layer < 0).map((n) => n.id);
			const visLevels = topoLevels(skeleton, visIds);
			if (visLevels.length) {
				const lastLevel = visLevels[visLevels.length - 1];
				branches.push({ name: 'Vision', levels: visLevels, barrierId: lastLevel[lastLevel.length - 1] });
			}
		}
		if (activeModalities.audio) {
			const audIds = nodes.filter((n) => n.section === 'audio' && n.layer < 0).map((n) => n.id);
			const audLevels = topoLevels(skeleton, audIds);
			if (audLevels.length) {
				const lastLevel = audLevels[audLevels.length - 1];
				branches.push({ name: 'Audio', levels: audLevels, barrierId: lastLevel[lastLevel.length - 1] });
			}
		}

		const maxLen = Math.max(0, ...branches.map((b) => b.levels.length));
		for (let i = 0; i < maxLen; i++) {
			const stepNodes = [];
			const runningNames = [];
			const waitingNodeIds = [];
			const waitingNames = [];
			for (const b of branches) {
				if (i < b.levels.length) {
					stepNodes.push(...b.levels[i]);
					runningNames.push(b.name);
				} else {
					waitingNodeIds.push(b.barrierId);
					waitingNames.push(b.name);
				}
			}
			if (stepNodes.length) {
				steps.push({
					nodeIds: stepNodes,
					waitingNodeIds,
					runningNames,
					waitingNames,
					phase: 'multimodal_parallel',
				});
			}
		}

		steps.push({
			nodeIds: [mergeNode.id],
			activeBranches: branches.map((b) => b.name),
			skipIncomingFilter: [
				...(!activeModalities.vision ? nodes.filter((n) => n.section === 'vision').map((n) => n.id) : []),
				...(!activeModalities.audio ? nodes.filter((n) => n.section === 'audio').map((n) => n.id) : []),
			],
			phase: 'modality_merge',
		});

		for (const level of topoLevels(skeleton, postEmbedIds)) {
			steps.push({ nodeIds: level, phase: 'embedding' });
		}
	} else {
		const visionNodes = activeModalities.vision
			? nodes.filter((node) => node.section === 'vision' && node.layer < 0).map((node) => node.id)
			: [];
		for (const level of topoLevels(skeleton, visionNodes)) steps.push({ nodeIds: level, phase: 'vision' });

		const audioNodes = activeModalities.audio
			? nodes.filter((node) => node.section === 'audio' && node.layer < 0).map((node) => node.id)
			: [];
		for (const level of topoLevels(skeleton, audioNodes)) steps.push({ nodeIds: level, phase: 'audio' });

		const embeddingNodes = nodes
			.filter((node) => node.section === 'embedding' && node.layer < 0)
			.map((node) => node.id);
		for (const level of topoLevels(skeleton, embeddingNodes)) steps.push({ nodeIds: level, phase: 'embedding' });
	}

	const encoderNodes = nodes
		.filter((node) => node.section === 'encoder')
		.map((node) => node.id);
	for (const level of topoLevels(skeleton, encoderNodes)) steps.push({ nodeIds: level, phase: 'encoder' });

	for (const entry of schedule) {
		const template = findTemplate(entry);
		const layerNodes = nodes
			.filter((node) => node.layer === template && (
				node.section === 'attention' ||
				node.section === 'mlp' ||
				node.section === 'ssm' ||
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
	const material = new THREE.MeshBasicMaterial({
		color: palette().flow.pulse,
		transparent: true,
		opacity: 0.96,
	});
	const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.42, 12, 12), material);
	mesh.frustumCulled = false;
	modelGroup.add(mesh);
	flowPulses.push({ curve, mesh, start: performance.now(), duration: Math.min(500, flowDelay * 1.15) });
}

function activateFlowNode(nodeId, skippedSources = null) {
	const item = flowNodeItems.get(nodeId);
	if (!item) return;
	const fl = palette().flow;
	if (item.visualMaterial) {
		if (item.flowBaseColor === undefined) item.flowBaseColor = item.visualMaterial.color.getHex();
		item.visualMaterial.color.setHex(fl.node);
		item.visualMaterial.emissive.setHex(fl.nodeEmissive);
		item.visualMaterial.emissiveIntensity = currentTheme === 'light' ? 0.35 : 0.85;
	}
	if (item.visualMesh) item.visualMesh.scale.setScalar(1.07);
	if (item.labelObject) {
		item.labelObject.element.classList.remove('llm-label--flow-waiting');
		item.labelObject.element.classList.add('llm-label--flow-active');
	}
	for (const key of flowIncoming.get(nodeId) || []) {
		if (skippedSources && skippedSources.size) {
			const srcId = key.split('->')[0];
			if (skippedSources.has(srcId)) continue;
		}
		const visuals = flowEdgeVisuals.get(key);
		if (!visuals) continue;
		for (const visual of visuals) {
			visual.material.color.setHex(fl.edge);
			visual.material.opacity = 0.95;
		}
		const curve = visuals.find((v) => v.curve)?.curve;
		if (curve) spawnFlowPulse(curve);
	}
}

function activateWaitingFlowNode(nodeId) {
	const item = flowNodeItems.get(nodeId);
	if (!item) return;
	if (item.visualMaterial) {
		if (item.flowBaseColor === undefined) item.flowBaseColor = item.visualMaterial.color.getHex();
		item.visualMaterial.color.setHex(0xf59e0b);
		item.visualMaterial.emissive.setHex(0xd97706);
		item.visualMaterial.emissiveIntensity = currentTheme === 'light' ? 0.3 : 0.72;
	}
	if (item.labelObject) item.labelObject.element.classList.add('llm-label--flow-waiting');
}

function flowStepForward() {
	if (flowStep >= flowSteps.length) {
		stopFlowTimer();
		flowRunning = false;
		flowPaused = false;
		if (flowToggleButton) flowToggleButton.textContent = '↻ Replay flow';
		setFlowStatus('Forward pass complete');
		return;
	}
	for (const item of flowActiveItems) deactivateFlowItem(item);
	for (const item of flowWaitingItems) deactivateFlowItem(item);
	flowActiveItems = [];
	flowWaitingItems = [];
	resetFlowEdges();
	clearFlowPulses();
	const step = flowSteps[flowStep];
	const skippedSet = step.skipIncomingFilter ? new Set(step.skipIncomingFilter) : null;
	const labels = [];
	for (const nodeId of step.nodeIds) {
		activateFlowNode(nodeId, skippedSet);
		const item = flowNodeItems.get(nodeId);
		if (item) flowActiveItems.push(item);
		if (item && item.node) labels.push(item.node.label);
	}
	for (const wId of step.waitingNodeIds || []) {
		activateWaitingFlowNode(wId);
		const wItem = flowNodeItems.get(wId);
		if (wItem) flowWaitingItems.push(wItem);
	}
	if (Number.isFinite(step.actualLayer)) highlightFlowLayer(step.actualLayer);
	if (tokenJourneyEl && ((step.nodeIds && step.nodeIds.length) || (step.waitingNodeIds && step.waitingNodeIds.length))) {
		highlightJourneyNode(tokenJourneyEl, step.nodeIds || [], step.waitingNodeIds || []);
	}
	const visibleLabels = labels.slice(0, 3).join(' · ') + (labels.length > 3 ? ` +${labels.length - 3}` : '');
	if (Number.isFinite(step.actualLayer)) {
		setFlowStatus(`Layer ${step.actualLayer + 1}/${flowLayerCount} · ${step.attention} · ${visibleLabels}`);
	} else if (step.phase === 'multimodal_parallel') {
		const runStr = (step.runningNames || []).join(' + ');
		const waitStr = (step.waitingNames && step.waitingNames.length)
			? ` (${step.waitingNames.join(' + ')} waiting at Merge)`
			: '';
		setFlowStatus(`Parallel prefill · ${runStr}${waitStr}`);
	} else if (step.phase === 'modality_merge') {
		const br = (step.activeBranches || ['Text']).join(' + ');
		setFlowStatus(`Sync barrier · Merge combines ${br} → unified stream`);
	} else if (step.phase === 'vision') {
		setFlowStatus(`Vision encoder · ${visibleLabels}`);
	} else if (step.phase === 'audio') {
		setFlowStatus(`Audio encoder · ${visibleLabels}`);
	} else if (step.phase === 'encoder') {
		setFlowStatus(`Encoder · ${visibleLabels}`);
	} else if (step.phase === 'embedding') {
		setFlowStatus(`Embedding · ${visibleLabels}`);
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
	if (flowToggleButton) flowToggleButton.textContent = '⏸ Pause flow';
	stopFlowTimer();
	flowStepForward();
	flowTimer = setInterval(flowStepForward, flowDelay);
}

function pauseFlow() {
	stopFlowTimer();
	flowRunning = false;
	flowPaused = true;
	if (flowToggleButton) flowToggleButton.textContent = '▶ Resume flow';
	setFlowStatus('Flow paused');
}

const FLOW_SPEED_STEPS = [
	{ mult: 0.2, label: '0.2×' },
	{ mult: 0.3, label: '0.3×' },
	{ mult: 0.5, label: '0.5×' },
	{ mult: 0.65, label: '0.65×' },
	{ mult: 0.8, label: '0.8×' },
	{ mult: 1, label: '1×' },
	{ mult: 1.5, label: '1.5×' },
	{ mult: 2, label: '2×' },
	{ mult: 3, label: '3×' },
	{ mult: 4, label: '4×' },
	{ mult: 6, label: '6×' },
];

function updateFlowSpeed() {
	const raw = flowSpeedInput ? Number(flowSpeedInput.value) : 6;
	const idx = THREE.MathUtils.clamp(Math.round(raw) - 1, 0, FLOW_SPEED_STEPS.length - 1);
	const speedStep = FLOW_SPEED_STEPS[idx];
	if (flowSpeedVal) flowSpeedVal.textContent = speedStep.label;
	flowDelay = Math.round(348 / speedStep.mult);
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
	if (flowToggleButton) flowToggleButton.textContent = '▶ Play flow';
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

/* --- Skeleton Geometry & Layout Helpers -------------------------- */

const HEAD_STACK_DEPTH = 4.4;
const HEAD_OPS = new Set([
	'reshape_heads', 'repeat_kv', 'qk_dot', 'scale', 'causal_mask',
	'softmax', 'weighted_values', 'sparse_attention',
]);

function computeSizeScaleStats(skeleton) {
	const cfg = (skeleton && skeleton.model && skeleton.model.config) || {};
	let refDim = Number(cfg.hidden_size || cfg.n_embd || cfg.d_model) || 0;
	if (!refDim) {
		const dims = [];
		const tensors = (skeleton && skeleton.tensors) || {};
		for (const node of (skeleton && skeleton.graph && skeleton.graph.nodes) || []) {
			const outInfo = tensors[node.output];
			if (outInfo && Array.isArray(outInfo.shape) && outInfo.shape.length) {
				dims.push(outInfo.shape[outInfo.shape.length - 1]);
			}
			const wId = node.attrs && node.attrs.weight;
			const wInfo = wId ? tensors[wId] : null;
			if (wInfo && Array.isArray(wInfo.shape) && wInfo.shape.length) {
				dims.push(wInfo.shape[wInfo.shape.length - 1]);
			}
		}
		dims.sort((a, b) => a - b);
		refDim = dims.length ? Math.max(16, dims[Math.floor(dims.length / 2)]) : 512;
	}
	const p = THREE.MathUtils.clamp(Math.log(12) / Math.log(Math.max(16, refDim)), 0.34, 0.68);
	return { refDim, p };
}

function skeletonBlockSize(shape, sizeStats = null) {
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
	if (blockScaleMode === 'relative' && sizeStats) {
		const dimToWorld = (d) => THREE.MathUtils.clamp(
			7.0 * Math.pow(Math.max(1, d) / Math.max(1, sizeStats.refDim), sizeStats.p),
			0.95,
			22.0
		);
		return {
			w: dimToWorld(cols),
			h: dimToWorld(rows),
		};
	}
	return {
		w: THREE.MathUtils.clamp(3.4 + Math.log2(cols + 1) * 1.0, 4.2, 9.2),
		h: THREE.MathUtils.clamp(2.0 + Math.log2(rows + 1) * 0.95, 2.3, 6.2),
	};
}

function headStackDepth(item) {
	if (!item || !item.headInfo) return HEAD_STACK_DEPTH;
	const slabs = item.headInfo.slabs;
	const pitch = slabs > 32 ? Math.max(0.22, 16.0 / slabs) : 0.45;
	return Math.max(HEAD_STACK_DEPTH, slabs * pitch);
}

function headStackZ(item, index) {
	if (!item || !item.headInfo) return 0.45;
	const depth = headStackDepth(item);
	const step = depth / item.headInfo.slabs;
	return -depth / 2 + (index + 0.5) * step;
}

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
		headToggleButton.setAttribute('aria-pressed', String(expandAllHeads));
	}
}

function skeletonShortLabel(node) {
	const label = String(node.label || node.id).replace(/^Layer \d+ · /, '');
	const labels = {
		'Token embedding lookup': 'Token Embed',
		'Token embedding': 'Token Embed',
		'Position embedding lookup': 'Pos Embed',
		'Embedding add': 'Add Pos',
		'LayerNorm 1': 'LayerNorm',
		'LayerNorm 2': 'LayerNorm',
		'Pre-attn LayerNorm': 'LayerNorm',
		'Pre-FFN LayerNorm': 'LayerNorm',
		'QKV projection': 'QKV Proj',
		'Q slice': 'Q',
		'K slice': 'K',
		'V slice': 'V',
		'Q heads': 'Q Heads',
		'K heads': 'K Heads',
		'V heads': 'V Heads',
		'QKᵀ dot products': 'QKᵀ',
		'QKᵀ': 'QKᵀ',
		'Scale 1/√d': 'Scale',
		'Causal mask': 'Causal Mask',
		'Attention softmax': 'Softmax',
		'A · V': 'A · V',
		'Concat heads': 'Concat',
		'Attention output projection': 'Out Proj',
		'Attention residual': 'Residual +',
		'Attn residual': 'Residual +',
		'MLP up': 'MLP Up',
		'GELU': 'GELU',
		'SiLU': 'SiLU',
		'MLP down': 'MLP Down',
		'MLP residual': 'Residual +',
		'FFN residual': 'Residual +',
		'Final LayerNorm': 'Final LayerNorm',
		'LM head': 'LM Head',
		'Output softmax': 'Softmax',
		'Argmax': 'Argmax',
		'Pre-attn RMSNorm': 'RMSNorm',
		'Post-attn RMSNorm': 'RMSNorm',
		'Pre-FFN RMSNorm': 'RMSNorm',
		'Post-FFN RMSNorm': 'RMSNorm',
		'Q projection': 'Q Proj',
		'K projection': 'K Proj',
		'V projection': 'V Proj',
		'Q RMSNorm': 'Q Norm',
		'K RMSNorm': 'K Norm',
		'V RMSNorm': 'V Norm',
		'Q RoPE': 'Q RoPE',
		'K RoPE': 'K RoPE',
		'Repeat K heads': 'Repeat K',
		'Repeat V heads': 'Repeat V',
		'Attn output': 'Out Proj',
		'Gate projection': 'Gate',
		'Up projection': 'Up',
		'Down projection': 'Down',
		'Final RMSNorm': 'Final RMSNorm',
		'Logit softcap': 'Softcap',
		'PLE inject': 'PLE',
		'Shared K': 'K Cache',
		'Shared V': 'V Cache',
		'Q down-projection': 'Q Down',
		'Q up-projection': 'Q Up',
		'KV latent projection': 'KV Latent',
		'KV RMSNorm': 'KV Norm',
		'Attention RMSNorm': 'RMSNorm',
		'Output up-projection': 'Out Up',
		'Grouped output A': 'Out Grp A',
		'Group into 8': 'Group ×8',
		'Flatten groups': 'Flatten',
		'Shared expert gate': 'Shared Gate',
		'Shared expert up': 'Shared Up',
		'Shared expert down': 'Shared Down',
		'MoE router': 'Router',
		'sqrtsoftplus + top-6': 'Top-6',
		'Routed + shared': 'MoE Sum',
		'Routed + shared expert': 'MoE Sum',
		'FFN RMSNorm': 'RMSNorm',
		'Window + compressed KV': 'Win+Comp KV',
		'Compressed K RoPE': 'Comp RoPE',
		'Compressed RMSNorm': 'RMSNorm',
		'Compressor value': 'Comp V',
		'Compressor gate': 'Comp Gate',
		'Softmax pool': 'Pool',
		'Shared compressed KV': 'Shared KV',
		'Shared index top-k': 'Shared Top-k',
		'Index Q heads': 'Idx Q',
		'Index K RMSNorm': 'Idx K Norm',
		'Index QKᵀ': 'Idx QKᵀ',
		'Index top-k': 'Idx Top-k',
		'Sparse attention QKᵀ': 'Sparse QKᵀ',
		'Output RoPE inverse': 'RoPE⁻¹',
		'Window K RoPE': 'Win RoPE',
		'Q RoPE (64 dims)': 'Q RoPE',
		'Engram n-gram lookup': 'Engram',
		'Engram gate + add': 'Engram +',
		'SiLU(gate) × up': 'SwiGLU',
		'Patch embed': 'Patch Embed',
		'Patch embedding': 'Patch Embed',
		'Vision patch embedding': 'Patch Embed',
		'2D spatial pool': '2D Pool',
		'2D spatial pooling': '2D Pool',
		'Vision RMSNorm': 'RMSNorm',
		'Vision projector': 'Vision Proj',
		'Vision multimodal projector': 'Vision Proj',
		'ViT pre-attn norm': 'RMSNorm',
		'ViT Q projection': 'Q Proj',
		'ViT K projection': 'K Proj',
		'ViT V projection': 'V Proj',
		'ViT Q heads': 'Q Heads',
		'ViT K heads': 'K Heads',
		'ViT V heads': 'V Heads',
		'ViT QKᵀ': 'QKᵀ',
		'ViT softmax': 'Softmax',
		'ViT A · V': 'A · V',
		'ViT attn output': 'Out Proj',
		'ViT attn residual': 'Residual +',
		'ViT pre-MLP norm': 'RMSNorm',
		'ViT MLP up': 'MLP Up',
		'ViT MLP down': 'MLP Down',
		'ViT MLP residual': 'Residual +',
		'Conv2D subsample 1': 'Conv2D 1',
		'Conv2D subsample 2': 'Conv2D 2',
		'Flatten freq×ch': 'Flatten',
		'Audio input proj': 'Audio In',
		'Conformer attn norm': 'RMSNorm',
		'Audio Q proj': 'Q Proj',
		'Audio K proj': 'K Proj',
		'Audio V proj': 'V Proj',
		'Audio Q heads': 'Q Heads',
		'Audio K heads': 'K Heads',
		'Audio V heads': 'V Heads',
		'Audio QKᵀ': 'QKᵀ',
		'Audio softmax': 'Softmax',
		'Audio A · V': 'A · V',
		'Audio attn output': 'Out Proj',
		'Audio attn residual': 'Residual +',
		'Conformer conv norm': 'RMSNorm',
		'Depthwise Conv1D': 'Depthwise Conv',
		'Pointwise Conv1D': 'Pointwise Conv',
		'Conv residual': 'Residual +',
		'Conformer FFN norm': 'RMSNorm',
		'Conformer FFN up': 'MLP Up',
		'Conformer FFN down': 'MLP Down',
		'Conformer FFN residual': 'Residual +',
		'Audio projector': 'Audio Proj',
		'Audio multimodal projector': 'Audio Proj',
		'Modality merge': 'Merge',
		'Multimodal merge': 'Merge',
		'Pre-SSM RMSNorm': 'RMSNorm',
		'SSM in projection': 'In Proj',
		'Z gate slice': 'Z',
		'X/B/C slice': 'XBC',
		'Δt slice': 'Δt',
		'Causal Conv1D': 'Conv1D',
		'X slice': 'X',
		'B slice': 'B',
		'C slice': 'C',
		'SSD selective scan': 'SSD Scan',
		'Selective SSM scan': 'SSM Scan',
		'Gate SiLU': 'Z SiLU',
		'Gated Y × Z': 'Y × Z',
		'Gated RMSNorm': 'Gate Norm',
		'SSM out projection': 'Out Proj',
		'SSM residual': 'Residual +',
		'Input projection': 'In Proj',
		'Output projection': 'Out Proj',
		'Cross-attention': 'Cross-Attn',
		'Gated Delta scan': 'Delta Scan',
		'KDA Delta scan': 'KDA Scan',
		'Loop message blend': 'Loop Blend',
		'Gated residual': 'Gated +',
		'ReLU²': 'ReLU²',
		'SiTU-GLU': 'SiTU-GLU',
		'Latent MoE down': 'Latent Down',
		'Latent MoE up': 'Latent Up',
		'Lookahead Index top-k': 'Lookahead Idx',
		'Repeat MQA KV': 'Repeat KV',
		'Decay α gate': 'Decay α',
		'Write β gate': 'Beta β',
	};
	if (labels[label]) return labels[label];
	if (/^Sliding mask/i.test(label)) return 'Slide Mask';
	if (/^\d+\s+.*experts/i.test(label)) return 'MoE Experts';
	if (/residual in$/i.test(label)) return 'Layer In';
	if (node.op === 'rmsnorm' && /(pre-|post-|attn|ffn|norm)/i.test(label) && !/final|q |k |v |kv|gate|idx|index/i.test(label)) return 'RMSNorm';
	if (node.op === 'layernorm' && /(pre-|post-|attn|ffn|norm)/i.test(label) && !/final/i.test(label)) return 'LayerNorm';
	return label;
}

function semanticBranchLane(node) {
	const id = String(node.id || '').toLowerCase();
	const section = String(node.section || '').toLowerCase();

	// Deep front auxiliary branches (Indexer, Engram lookup, PLE, Position embed, Loop blend)
	if (/(^|[._])(index|idx)_|index_wq|index_wk|index_score|index_topk|lookahead|engram_lookup|(^|[._])ple_|position_lookup|loop_blend/.test(id)) {
		return -2;
	}
	// Outer back branches: Shared expert, Compressor, V path, SSM Δt / C / KDA β
	if (/shared_gate|shared_up|shared_act|shared_down|wkv_c|wgate_c|compress_pool|compress_norm|compressed_rope|compressed_read/.test(id)) {
		return 2;
	}
	if (/(^|[._])(v_(proj|slice|reshape|norm|repeat)|shared_v|\bwv\b|dt_slice|dt_proj|c_slice|c_proj|beta_proj|decay_proj)/.test(id)) {
		return 2;
	}
	// Inner front branches: Q path, MLP gate, MoE router/experts, SSM Z-gate
	if (/(^|[._])(q_proj|q_slice|q_reshape|q_norm|q_rope|wq_a|wq_b|\bwq\b)/.test(id)) {
		return -1;
	}
	if (/(^|[._])(gate_proj|moe_gate|route|experts|z_gate|z_proj|z_slice|z_silu|gate_silu)/.test(id) || (section === 'mlp' && /(^|[._])gate/.test(id))) {
		return -1;
	}
	// Inner back branches: K / KV latent path, MLP up, SSM B
	if (/(^|[._])(k_proj|k_slice|k_reshape|k_norm|k_rope|k_repeat|wkv|kv_norm|window_rope|shared_k|kv_concat|\bwk\b)/.test(id)) {
		return 1;
	}
	if (/(^|[._])(up_proj|b_proj|bc_proj|b_slice)/.test(id) || (section === 'mlp' && /(^|[._])up/.test(id))) {
		return 1;
	}
	// Central architectural spine
	return 0;
}

/* --- Main Skeleton 3D Scene Builder ------------------------------ */

function resolveTemplateLayerForEntry(skeleton, entry) {
	if (!skeleton || !entry) return 0;
	const details = (skeleton.model && skeleton.model.layer_details) || {};
	const entries = Object.entries(details);
	if (!entries.length) return Number.isFinite(entry.layer) ? entry.layer : 0;
	const sig = (e) => `${e.attention || ''}|${e.kv || 'none'}|${Boolean(e.engram)}|${Boolean(e.loop)}|${Boolean(e.dense)}`;
	const targetSig = sig(entry);
	for (const [l, d] of entries) {
		if (sig(d) === targetSig) return Number(l);
	}
	const byAttn = entries.find(([, d]) => d.attention === entry.attention);
	return byAttn ? Number(byAttn[0]) : Number(entries[0][0]);
}

function focusColumnForLayerEntry(entry) {
	if (!entry || !currentSkeleton) return;
	highlightFlowLayer(entry.layer);
	const tplLayer = resolveTemplateLayerForEntry(currentSkeleton, entry);
	const col = activeColumnsMap.get(`layer:${tplLayer}`) || activeColumnsMap.get(`layer:${entry.layer}`);
	if (col && Number.isFinite(col.centerX)) {
		const dx = col.centerX - controls.target.x;
		controls.target.x = col.centerX;
		camera.position.x += dx;
		controls.update();
	}
	const attnLabel = entry.attention || 'layer';
	const kvTag = entry.kv && entry.kv !== 'none' ? ` · ${entry.kv === 'shared' ? 'shared KV' : 'KV source'}` : '';
	const colLabel = col ? col.label.replace(/\n/g, ' ') : `Layer ${tplLayer + 1}`;
	setFlowStatus(`Layer ${entry.layer + 1} · ${attnLabel}${kvTag} → ${colLabel}`);
}

function clearScene() {
	cameraFocusAnim = null;
	hideTooltip();
	closeInspector();
	stopFlowTimer();
	clearFlowPulses();
	clearLayerMapHighlight();
	if (tokenJourneyEl) clearJourneyHighlight(tokenJourneyEl);
	// Rescue #llm-model-card & #llm-layer-map before labelRenderer.domElement.replaceChildren() clears world labels
	if (modelCard && headStack && modelCard.parentElement !== headStack) {
		headStack.appendChild(modelCard);
	}
	if (modelCard) {
		modelCard.classList.remove('is-world-anchored');
	}
	if (layerMapContainer && headStack && layerMapContainer.parentElement !== headStack) {
		headStack.appendChild(layerMapContainer);
	}
	if (layerMapContainer) {
		layerMapContainer.classList.remove('is-world-anchored');
	}
	if (headStack && modelCard && layerMapContainer && modelCard.parentElement === headStack && layerMapContainer.parentElement === headStack) {
		headStack.insertBefore(modelCard, layerMapContainer);
	}
	layerMapWorldObj = null;
	worldHeaderInner = null;
	currentLayerMapScale = 1;
	flowEdgeVisuals.clear();
	edgeVisualsByNode.clear();
	sectionVisuals = { vision: [], audio: [] };
	sectionColumnLabels = { vision: null, audio: null };
	flowHighlightedLayer = null;
	flowNodeItems = new Map();
	flowSteps = [];
	flowIncoming = new Map();
	flowLayerCount = 0;
	flowActiveItems = [];
	flowWaitingItems = [];
	scene.remove(modelGroup);
	modelGroup = new THREE.Group();
	scene.add(modelGroup);
	blockMeshes.length = 0;
	sectionLines.length = 0;
	activeColumnsMap = new Map();
	labelRenderer.domElement.replaceChildren();
	hovered = null;
	inspectedMesh = null;
	isDragging = false;
}

function finalizeBuild() {
	hasInteracted = false;
	isDragging = false;
	currentLabelScale = 1;
	stage.style.setProperty('--label-scale', '1');
	if (!modelCardHidden) showModelCard();
	resize();
}

function isResidualSkipTarget(node) {
	if (!node) return false;
	return node.op === 'residual_add' || node.op === 'gated_residual' || node.op === 'hc_post' || node.op === 'engram_add';
}

function renderSkeleton(skeleton) {
	currentSkeleton = skeleton;
	clearScene();
	syncLightingForTheme();
	stage.classList.add('llm-skeleton-mode');
	stage.classList.toggle('llm-3d-mode', branchView3D);
	document.body.classList.add('llm-skeleton-active');

	const pal = palette();
	const nodes = skeleton.graph.nodes;
	const edges = skeleton.graph.edges;
	const nodeById = new Map(nodes.map((n) => [n.id, n]));
	const producerByTensor = new Map();
	for (const node of nodes) producerByTensor.set(node.output, node.id);

	const config = (skeleton.model && skeleton.model.config) || {};
	const totalLayers = Number(config.num_hidden_layers || config.n_layer) || 1;
	const layerLabels = (skeleton.model && skeleton.model.layer_labels) || {};

	// Update optional legend items to match sections actually present in this skeleton
	const presentSections = new Set(nodes.map((n) => n.section));
	document.querySelectorAll('.llm-legend [data-legend-section]').forEach((el) => {
		const sec = el.getAttribute('data-legend-section');
		el.hidden = !presentSections.has(sec);
	});

	const presentDecoderLayers = [...new Set(
		nodes
			.filter((n) => n.layer >= 0 && (n.section === 'attention' || n.section === 'mlp' || n.section === 'ssm'))
			.map((n) => n.layer)
	)].sort((a, b) => a - b);

	const presentEncoderLayers = [...new Set(
		nodes
			.filter((n) => n.layer >= 0 && n.section === 'encoder')
			.map((n) => n.layer)
	)].sort((a, b) => a - b);

	const presentVisionLayers = !presentDecoderLayers.length
		? [...new Set(nodes.filter((n) => n.layer >= 0 && n.section === 'vision').map((n) => n.layer))].sort((a, b) => a - b)
		: [];
	const presentAudioLayers = !presentDecoderLayers.length
		? [...new Set(nodes.filter((n) => n.layer >= 0 && n.section === 'audio').map((n) => n.layer))].sort((a, b) => a - b)
		: [];

	const presentLayers = presentDecoderLayers.length
		? presentDecoderLayers
		: (presentEncoderLayers.length
			? presentEncoderLayers
			: (presentVisionLayers.length ? presentVisionLayers : presentAudioLayers));

	const columnKeyFor = (node) => {
		if (node.section === 'vision') {
			if (!presentDecoderLayers.length && node.layer >= 0) return `layer:${node.layer}`;
			return 'vision';
		}
		if (node.section === 'audio') {
			if (!presentDecoderLayers.length && node.layer >= 0) return `layer:${node.layer}`;
			return 'audio';
		}
		if (node.section === 'embedding' && node.layer < 0) return 'embedding';
		if (node.section === 'output') return 'output';
		if (node.section === 'encoder' && node.layer >= 0) {
			return presentDecoderLayers.length ? `encoder:${node.layer}` : `layer:${node.layer}`;
		}
		if (node.section === 'encoder') return 'encoder';
		if (node.layer >= 0) return `layer:${node.layer}`;
		return 'embedding';
	};

	const candidateOrder = [];
	if (nodes.some((n) => columnKeyFor(n) === 'vision')) {
		candidateOrder.push({ key: 'vision', label: 'Vision\nEncoder' });
	}
	if (nodes.some((n) => columnKeyFor(n) === 'audio')) {
		candidateOrder.push({ key: 'audio', label: 'Audio\nEncoder' });
	}
	if (nodes.some((n) => columnKeyFor(n) === 'embedding')) {
		candidateOrder.push({ key: 'embedding', label: 'Embedding' });
	}
	if (nodes.some((n) => columnKeyFor(n) === 'encoder')) {
		candidateOrder.push({ key: 'encoder', label: 'Encoder' });
	}
	if (presentDecoderLayers.length && presentEncoderLayers.length) {
		for (const index of presentEncoderLayers) {
			candidateOrder.push({
				key: `encoder:${index}`,
				label: layerLabels[`encoder:${index}`] || `Encoder ${index + 1}`,
			});
		}
	}
	for (const index of presentLayers) {
		candidateOrder.push({
			key: `layer:${index}`,
			label: layerLabels[String(index)] || layerLabels[`layer:${index}`] || `Layer ${index + 1}`,
		});
	}
	if (nodes.some((n) => columnKeyFor(n) === 'output')) {
		candidateOrder.push({ key: 'output', label: 'Output' });
	}

	const columns = new Map();
	for (const meta of candidateOrder) columns.set(meta.key, { ...meta, nodes: [], items: [] });
	for (const node of nodes) {
		const key = columnKeyFor(node);
		if (!columns.has(key)) {
			candidateOrder.push({ key, label: key });
			columns.set(key, { key, label: key, nodes: [], items: [] });
		}
		columns.get(key).nodes.push(node);
	}
	const columnOrder = candidateOrder.filter((meta) => (columns.get(meta.key)?.nodes.length || 0) > 0);
	const columnIndexMap = new Map(columnOrder.map((meta, idx) => [meta.key, idx]));

	const nodeItems = new Map();
	const weightItems = new Map();
	const sizeStats = computeSizeScaleStats(skeleton);
	const isMobileLayout = stage.clientWidth <= 800;
	lastLayoutIsMobile = isMobileLayout;
	const mobileBoost = isMobileLayout ? 1.28 : 1.0;
	const scaleRelBoost = blockScaleMode === 'relative' ? 1.18 : 1.0;
	const columnGap = Math.round((branchView3D ? 62 : 34 * scaleRelBoost) * mobileBoost);
	const rankGap = Number(((branchView3D ? 15.2 : 11.6 * scaleRelBoost) * mobileBoost).toFixed(2));
	const labelSpace = Number(((branchView3D ? 5.2 : 4.4) * (isMobileLayout ? 1.2 : 1.0)).toFixed(2));
	const itemGap = Number(((branchView3D ? 5.6 : 9.4 * scaleRelBoost) * mobileBoost).toFixed(2));
	const headerHeight = isMobileLayout ? 6.8 : 6.0;

	// Layout each column via Sugiyama rank + barycenter crossing minimization
	let totalWidth = 0;
	for (const meta of columnOrder) {
		const column = columns.get(meta.key);
		if (!column) continue;
		const nodeSet = new Set(column.nodes.map((n) => n.id));
		const localRank = new Map();
		// Multi-pass longest-path ranking (handles any node order cleanly)
		for (const node of column.nodes) localRank.set(node.id, 0);
		for (let pass = 0; pass < column.nodes.length; pass++) {
			let changed = false;
			for (const node of column.nodes) {
				let r = localRank.get(node.id);
				for (const inp of node.inputs || []) {
					const prod = producerByTensor.get(inp);
					if (prod && nodeSet.has(prod)) {
						const cand = localRank.get(prod) + 1;
						if (cand > r) {
							r = cand;
							changed = true;
						}
					}
				}
				localRank.set(node.id, r);
			}
			if (!changed) break;
		}

		const localGroups = new Map();
		for (const node of column.nodes) {
			const r = localRank.get(node.id) || 0;
			if (!localGroups.has(r)) localGroups.set(r, []);
			localGroups.get(r).push(node);
		}
		const rankNumbers = [...localGroups.keys()].sort((a, b) => a - b);

		// Sugiyama ordering with dummy nodes for long intra-column edges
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
		for (const edge of edges) {
			if (!nodeSet.has(edge.from) || !nodeSet.has(edge.to)) continue;
			const sr = localRank.get(edge.from);
			const tr = localRank.get(edge.to);
			if (sr === undefined || tr === undefined || tr <= sr) continue;
			if (tr - sr === 1) {
				if (!preds.has(edge.to)) preds.set(edge.to, []);
				if (!succs.has(edge.from)) succs.set(edge.from, []);
				preds.get(edge.to).push(edge.from);
				succs.get(edge.from).push(edge.to);
				continue;
			}
			let prev = edge.from;
			for (let r = sr + 1; r < tr; r++) {
				const dummy = `__d__${edge.from}__${edge.to}__${r}`;
				addOrderItem(r, dummy);
				if (!preds.has(dummy)) preds.set(dummy, []);
				if (!succs.has(dummy)) succs.set(dummy, []);
				preds.get(dummy).push(prev);
				if (!succs.has(prev)) succs.set(prev, []);
				succs.get(prev).push(dummy);
				prev = dummy;
			}
			if (!preds.has(edge.to)) preds.set(edge.to, []);
			if (!succs.has(prev)) succs.set(prev, []);
			preds.get(edge.to).push(prev);
			succs.get(prev).push(edge.to);
		}
		const posOf = (rank, id) => {
			const idx = (orderByRank.get(rank) || []).indexOf(id);
			return idx < 0 ? null : idx;
		};
		for (let sweep = 0; sweep < 6; sweep++) {
			const down = sweep % 2 === 0;
			const rList = down ? [...rankNumbers].slice(1) : [...rankNumbers].reverse().slice(0, -1);
			for (const rank of rList) {
				const prevRank = down ? rank - 1 : rank + 1;
				const nb = down ? preds : succs;
				const order = orderByRank.get(rank) || [];
				order.sort((a, b) => {
					const bary = (id) => {
						const vals = (nb.get(id) || []).map((n) => posOf(prevRank, n)).filter((v) => v !== null);
						return vals.length ? vals.reduce((s, v) => s + v, 0) / vals.length : null;
					};
					const av = bary(a);
					const bv = bary(b);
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

		let cursor = headerHeight;
		for (const rank of rankNumbers) {
			const groupNodes = localGroups.get(rank);
			groupNodes.sort((a, b) => (orderIndex.get(a.id)?.index ?? 0) - (orderIndex.get(b.id)?.index ?? 0));
			const groupItems = [];
			for (const node of groupNodes) {
				const outputInfo = skeleton.tensors[node.output];
				if (!outputInfo) continue;
				const headInfo = skeletonHeadInfo(node, outputInfo.shape);
				const size = skeletonBlockSize(headInfo ? headInfo.faceShape : outputInfo.shape, sizeStats);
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
					slotW: Math.max(
						size.w + (isMobileLayout ? 2.4 : 1.4),
						Math.min(42, shortLabel.length * (isMobileLayout ? 2.25 : 2.05) + 4.0)
					),
					kindClass: 'processed',
					columnKey: meta.key,
					rank,
				};
				const weightId = node.attrs && node.attrs.weight;
				if (weightId && skeleton.tensors[weightId]) {
					const weightInfo = skeleton.tensors[weightId];
					const weightSize = skeletonBlockSize(weightInfo.shape, sizeStats);
					const weightW = blockScaleMode === 'relative'
						? weightSize.w
						: Math.max(3.2, weightSize.w * 0.78);
					const weightH = blockScaleMode === 'relative'
						? weightSize.h
						: Math.max(2.0, weightSize.h * 0.78);
					const weight = {
						kind: 'weight',
						node,
						tensorId: weightId,
						tensorInfo: weightInfo,
						label: 'W',
						name: `${node.label} weight`,
						w: weightW,
						h: weightH,
						slotW: Math.max(blockScaleMode === 'relative' ? 3.2 : 5.2, weightW + (isMobileLayout ? 2.4 : 1.8)),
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
				const LANE_Z_STEP = isMobileLayout ? 17.5 : 15.6;
				const LANE_X_STEP = isMobileLayout ? 2.8 : 2.4;
				const MIN_Z_SEP = isMobileLayout ? 14.0 : 12.6;
				const mainNodes = groupItems.filter((item) => item.kind === 'node');

				// Assign semantic Z-lanes so parallel streams form clean, persistent 3D planes
				const byLane = new Map();
				for (const item of mainNodes) {
					const lane = semanticBranchLane(item.node);
					item.branchLane = lane;
					if (!byLane.has(lane)) byLane.set(lane, []);
					byLane.get(lane).push(item);
				}
				for (const [baseLane, bucket] of byLane.entries()) {
					const count = bucket.length;
					bucket.forEach((item, idx) => {
						const spread = count > 1 ? (idx - (count - 1) / 2) * 0.82 : 0;
						item._lanePos = baseLane + spread;
					});
				}
				// Guarantee non-overlapping Z separation within the rank
				mainNodes.sort((a, b) => (a._lanePos - b._lanePos) || ((orderIndex.get(a.node.id)?.index ?? 0) - (orderIndex.get(b.node.id)?.index ?? 0)));
				for (const item of mainNodes) {
					item.z = item._lanePos * LANE_Z_STEP;
				}
				for (let i = 1; i < mainNodes.length; i++) {
					const minZ = mainNodes[i - 1].z + MIN_Z_SEP;
					if (mainNodes[i].z < minZ) mainNodes[i].z = minZ;
				}
				// Re-center only if pushed asymmetrically while preserving lane 0 anchor when single-node rank
				if (mainNodes.length > 1) {
					const avgRaw = mainNodes.reduce((s, it) => s + it._lanePos * LANE_Z_STEP, 0) / mainNodes.length;
					const avgNow = mainNodes.reduce((s, it) => s + it.z, 0) / mainNodes.length;
					const shiftZ = avgNow - avgRaw;
					if (Math.abs(shiftZ) > 0.01) {
						for (const item of mainNodes) item.z -= shiftZ;
					}
				}
				// Apply gentle X stagger reinforcing camera projection (from +X,+Z, -Z shifts right and +Z shifts left)
				for (const item of mainNodes) {
					item.relX = -(item.z / LANE_Z_STEP) * LANE_X_STEP;
				}
				// Place each weight cleanly beside its target op in the exact same depth plane
				for (const item of groupItems) {
					if (item.kind !== 'weight') continue;
					const main = mainNodes.find((n) => n.node.id === item.node.id);
					if (main) {
						item.z = main.z;
						item.relX = main.relX - (main.w / 2 + item.w / 2 + (isMobileLayout ? 3.6 : 3.0));
					}
				}
			}
			column.items.push(...groupItems);
			if (!column.rankBounds) column.rankBounds = new Map();
			const rankTopY = Math.max(...groupItems.map((it) => it.y + it.h / 2));
			const rankBottomY = Math.min(...groupItems.map((it) => it.y - it.h / 2));
			column.rankBounds.set(rank, { topY: rankTopY, bottomY: rankBottomY, items: groupItems });
			column.width = Math.max(column.width || 0, groupWidth);
			cursor += labelSpace + maxH + rankGap;
		}
		if (branchView3D && column.items.length) {
			let minRelX = Infinity;
			let maxRelX = -Infinity;
			for (const item of column.items) {
				minRelX = Math.min(minRelX, item.relX - item.w / 2);
				maxRelX = Math.max(maxRelX, item.relX + item.w / 2);
			}
			const midRelX = (minRelX + maxRelX) / 2;
			for (const item of column.items) item.relX -= midRelX;
			column.width = Math.max(22, (maxRelX - minRelX) + 5.0);

			// Compute exact projected screen-X footprint for the 3D camera yaw (0.70, 0.30, 1.56) -> cos=0.912, sin=0.410
			let minProjX = Infinity;
			let maxProjX = -Infinity;
			for (const item of column.items) {
				const halfD = item.headInfo ? headStackDepth(item) / 2 : 0.6;
				const z = item.z || 0;
				const pLeft = (item.relX - item.w / 2) * 0.912 - (z + halfD) * 0.410;
				const pRight = (item.relX + item.w / 2) * 0.912 - (z - halfD) * 0.410;
				minProjX = Math.min(minProjX, pLeft);
				maxProjX = Math.max(maxProjX, pRight);
			}
			column.minProjX = minProjX;
			column.maxProjX = maxProjX;
		}
		column.height = cursor;
		totalWidth += column.width || 0;
	}

	// Compute per-gap spacing (in 3D branches mode, guarantee clear horizontal separation between projected Z-stacks)
	const gapAfter = [];
	let totalGaps = 0;
	for (let i = 0; i < columnOrder.length - 1; i++) {
		let gap = columnGap;
		if (branchView3D) {
			const cA = columns.get(columnOrder[i].key);
			const cB = columns.get(columnOrder[i + 1].key);
			if (cA && cB && Number.isFinite(cA.maxProjX) && Number.isFinite(cB.minProjX)) {
				const neededCenterDelta = (cA.maxProjX - cB.minProjX + 26.0) / 0.912;
				const neededGap = neededCenterDelta - ((cA.width || 0) + (cB.width || 0)) / 2;
				gap = Math.max(columnGap, neededGap);
			}
		}
		gapAfter.push(gap);
		totalGaps += gap;
	}

	totalWidth += totalGaps;
	let columnX = -totalWidth / 2;
	for (let i = 0; i < columnOrder.length; i++) {
		const meta = columnOrder[i];
		const column = columns.get(meta.key);
		if (!column) continue;
		column.centerX = columnX + (column.width || 0) / 2;
		column.left = columnX;
		column.right = columnX + (column.width || 0);
		for (const item of column.items) item.x = column.centerX + item.relX;
		columnX += (column.width || 0) + (gapAfter[i] || 0);
	}

	// Build 3D meshes for all nodes & weight blocks
	for (const item of [...nodeItems.values(), ...weightItems.values()]) {
		const isWeight = item.kind === 'weight';
		const section = item.node.section;
		const fillHex = isWeight ? pal.weight : (pal.section[section] || pal.section.attention);
		const outlineHex = isWeight ? pal.weightOutline : (pal.outline[section] || pal.line);

		const material = new THREE.MeshStandardMaterial({
			color: fillHex,
			roughness: currentTheme === 'light' ? 0.56 : 0.62,
			metalness: 0.04,
			emissive: new THREE.Color(outlineHex),
			emissiveIntensity: 0,
			transparent: section === 'vision' || section === 'audio',
			opacity: 1,
		});

		let mesh;
		if (item.headInfo) {
			const stackDepth = headStackDepth(item);
			const step = stackDepth / item.headInfo.slabs;
			const slabDepth = Math.max(0.06, step * 0.28);
			const geometry = new THREE.BoxGeometry(item.w, item.h, slabDepth);
			mesh = new THREE.InstancedMesh(geometry, material, item.headInfo.slabs);
			const dummy = new THREE.Object3D();
			for (let idx = 0; idx < item.headInfo.slabs; idx++) {
				dummy.position.set(0, 0, -stackDepth / 2 + (idx + 0.5) * step);
				dummy.updateMatrix();
				mesh.setMatrixAt(idx, dummy.matrix);
			}
			mesh.instanceMatrix.needsUpdate = true;
			const shade = new THREE.Color();
			for (let idx = 0; idx < item.headInfo.slabs; idx++) {
				const amt = item.headInfo.slabs === 1 ? 1 : idx / (item.headInfo.slabs - 1);
				shade.setScalar(currentTheme === 'light' ? (0.86 + amt * 0.14) : (0.76 + amt * 0.24));
				mesh.setColorAt(idx, shade);
			}
			if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
			const wireGeo = new THREE.BoxGeometry(item.w + 0.02, item.h + 0.02, slabDepth + 0.02);
			const wireMat = new THREE.MeshBasicMaterial({
				color: outlineHex,
				wireframe: true,
				transparent: true,
				opacity: currentTheme === 'light' ? 0.24 : 0.18,
				depthWrite: false,
			});
			const wire = new THREE.InstancedMesh(wireGeo, wireMat, item.headInfo.slabs);
			for (let idx = 0; idx < item.headInfo.slabs; idx++) {
				dummy.position.set(0, 0, -stackDepth / 2 + (idx + 0.5) * step);
				dummy.updateMatrix();
				wire.setMatrixAt(idx, dummy.matrix);
			}
			wire.instanceMatrix.needsUpdate = true;
			mesh.add(wire);
			mesh.computeBoundingSphere();
		} else {
			mesh = new THREE.Mesh(new THREE.BoxGeometry(item.w, item.h, 0.85), material);
		}
		mesh.position.set(item.x, item.y, item.z || 0);
		mesh.frustumCulled = false;

		const outlineDepth = item.headInfo ? headStackDepth(item) + 0.05 : 0.89;
		const outline = new THREE.LineSegments(
			new THREE.EdgesGeometry(new THREE.BoxGeometry(item.w + 0.04, item.h + 0.04, outlineDepth)),
			new THREE.LineBasicMaterial({
				color: outlineHex,
				transparent: true,
				opacity: isWeight ? 0.92 : (currentTheme === 'light' ? 0.78 : 0.62),
				depthWrite: false,
			})
		);
		outline.renderOrder = 2;
		mesh.add(outline);

		const explanation = buildBlockExplanation({
			node: item.node,
			isWeight,
			tensorInfo: item.tensorInfo,
			skeleton,
		});

		mesh.userData = {
			nodeId: item.node.id,
			isWeight,
			name: item.name || item.label,
			kind: item.kindClass,
			shape: `[${item.tensorInfo.shape.join(', ')}]`,
			nodeOp: item.node.op || 'parameter',
			explanation,
			baseEmissive: 0,
			visualMaterial: material,
			visualMesh: mesh,
		};

		modelGroup.add(mesh);
		blockMeshes.push(mesh);
		item.mesh = mesh;
		item.visualMaterial = material;
		item.visualMesh = mesh;
		if (isWeight) {
			// Place crisp centered 'W' emblem right on the front face of the weight block (never collides with op labels!)
			item.labelObject = addLabel(item.label, item.x, item.y, (item.z || 0) + 0.56, {
				kind: item.kindClass,
				major: true,
				weightBadge: true,
				centerX: 0.5,
				centerY: 0.5,
			});
		} else {
			const labelZ = (item.z || 0) + (item.headInfo ? headStackDepth(item) / 2 + 0.45 : 0.72);
			item.labelObject = addLabel(item.label, item.x, item.y + item.h / 2 + 0.75, labelZ, {
				kind: item.kindClass,
				major: true,
			});
		}
		if (section === 'vision' || section === 'audio') {
			sectionVisuals[section].push({
				material,
				outlineMat: outline.material,
				labelEl: item.labelObject.element,
			});
		}
	}

	// Precompute scene depth extent for back-routed shared KV arcs
	let minSceneZ = 0;
	for (const item of [...nodeItems.values(), ...weightItems.values()]) {
		const halfD = item.headInfo ? headStackDepth(item) / 2 : 0.6;
		minSceneZ = Math.min(minSceneZ, (item.z || 0) - halfD);
	}
	activeColumnsMap = columns;

	// Precompute incoming/outgoing port offsets so multi-input nodes (QKᵀ, A·V, Add) never overlap arrows
	const incomingByTarget = new Map();
	const outgoingBySource = new Map();
	for (const edge of edges) {
		const src = nodeItems.get(edge.from);
		const dst = nodeItems.get(edge.to);
		if (!src || !dst) continue;
		const sameCol = src.columnKey === dst.columnKey;
		const kind = edge.kind || 'data';
		const rankDiff = dst.rank - src.rank;
		// Distribute top/bottom ports for sequential or convergent intra-column edges (excluding residual skips into Add)
		if (sameCol && kind !== 'residual' && (rankDiff === 1 || !isResidualSkipTarget(dst.node)) && rankDiff > 0) {
			if (!incomingByTarget.has(edge.to)) incomingByTarget.set(edge.to, []);
			incomingByTarget.get(edge.to).push(edge);
			if (!outgoingBySource.has(edge.from)) outgoingBySource.set(edge.from, []);
			outgoingBySource.get(edge.from).push(edge);
		}
	}
	for (const list of incomingByTarget.values()) {
		list.sort((a, b) => {
			const ia = nodeItems.get(a.from);
			const ib = nodeItems.get(b.from);
			return ((ia?.x || 0) - (ib?.x || 0)) || ((ia?.z || 0) - (ib?.z || 0));
		});
	}
	for (const list of outgoingBySource.values()) {
		list.sort((a, b) => {
			const ia = nodeItems.get(a.to);
			const ib = nodeItems.get(b.to);
			return ((ia?.x || 0) - (ib?.x || 0)) || ((ia?.z || 0) - (ib?.z || 0));
		});
	}

	function portOffsetX(item, list, edge) {
		if (!list || list.length <= 1) return 0;
		const idx = list.indexOf(edge);
		if (idx < 0) return 0;
		const span = Math.min(item.w * 0.58, (list.length - 1) * 1.45);
		return -span / 2 + (idx / (list.length - 1)) * span;
	}

	// Gutter & bus lane trackers
	const leftGutterLane = new Map();
	const rightGutterLane = new Map();
	const rankElbowLane = new Map();
	const gapBridgeLane = new Map();
	let sharedKvLane = 0;
	let underBusLane = 0;

	const nextLane = (map, key) => {
		const val = map.get(key) || 0;
		map.set(key, val + 1);
		return val;
	};

	const isHorizBlocked = (col, rank, x1, x2, excludeSet, zFilter = null) => {
		const info = col && col.rankBounds ? col.rankBounds.get(rank) : null;
		if (!info) return false;
		const minX = Math.min(x1, x2);
		const maxX = Math.max(x1, x2);
		for (const other of info.items) {
			if (excludeSet && excludeSet.has(other)) continue;
			const oLeft = other.x - other.w / 2 - 0.75;
			const oRight = other.x + other.w / 2 + 0.75;
			if (oRight < minX || oLeft > maxX) continue;
			if (zFilter !== null) {
				const zHalf = (other.headInfo ? headStackDepth(other) / 2 : 0.65) + 1.5;
				if (Math.abs((other.z || 0) - zFilter) >= zHalf) continue;
			}
			return true;
		}
		return false;
	};

	const findClearVerticalX = (col, rStart, rEnd, preferredX, zFilter = null) => {
		if (!col || !col.items) return preferredX;
		const candidates = [
			preferredX,
			preferredX - 2.4,
			preferredX + 2.4,
			preferredX - 4.8,
			preferredX + 4.8,
		];
		for (const rawX of candidates) {
			const cx = THREE.MathUtils.clamp(rawX, col.left - 1.2, col.right + 1.2);
			let blocked = false;
			for (const other of col.items) {
				if (other.rank <= rStart || other.rank >= rEnd) continue;
				const xHalf = other.w / 2 + 0.9;
				if (Math.abs(other.x - cx) >= xHalf) continue;
				if (zFilter !== null) {
					const zHalf = (other.headInfo ? headStackDepth(other) / 2 : 0.65) + 1.8;
					if (Math.abs((other.z || 0) - zFilter) >= zHalf) continue;
				}
				blocked = true;
				break;
			}
			if (!blocked) return cx;
		}
		return null;
	};

	const routeWithGutter = (srcCol, dstCol, source, target, sx, tx, railX, sZ, tZ, common, is3D) => {
		const zFlat = Math.max(sZ, tZ) + 0.18;
		const exitBlocked = isHorizBlocked(srcCol, source.rank, source.x, railX, new Set([source]), is3D ? sZ : null);
		const entryBlocked = isHorizBlocked(dstCol, target.rank, railX, target.x, new Set([target]), is3D ? tZ : null);
		const pts = [];

		let departY = source.y;
		if (exitBlocked) {
			const srcRankBox = srcCol?.rankBounds?.get(source.rank);
			const sy = source.y - source.h / 2 - 0.08;
			const exitIdx = nextLane(rankElbowLane, `${source.columnKey}:out:${source.rank}`);
			departY = (srcRankBox ? srcRankBox.bottomY : (source.y - source.h / 2)) - 1.5 - (exitIdx % 4) * 0.72;
			pts.push([sx, sy, is3D ? sZ : zFlat]);
			pts.push([sx, departY, is3D ? sZ : zFlat]);
			pts.push([railX, departY, is3D ? sZ : zFlat]);
		} else {
			const movingLeft = railX < source.x;
			const sideX = source.x + (movingLeft ? -(source.w / 2 + 0.08) : (source.w / 2 + 0.08));
			pts.push([sideX, source.y, is3D ? sZ : zFlat]);
			pts.push([railX, source.y, is3D ? sZ : zFlat]);
		}

		if (is3D && Math.abs(sZ - tZ) > 0.25) {
			pts.push([railX, departY, tZ]);
		}

		if (entryBlocked) {
			const dstRankBox = dstCol?.rankBounds?.get(target.rank);
			const ty = target.y + target.h / 2 + 0.1;
			const entryIdx = nextLane(rankElbowLane, `${target.columnKey}:in:${target.rank}`);
			const entryY = (dstRankBox ? dstRankBox.topY : (target.y + target.h / 2)) + 1.8 + (entryIdx % 4) * 0.72;
			pts.push([railX, entryY, is3D ? tZ : zFlat]);
			pts.push([tx, entryY, is3D ? tZ : zFlat]);
			pts.push([tx, ty, is3D ? tZ : zFlat]);
		} else {
			const fromLeft = railX < target.x;
			const sideX = target.x + (fromLeft ? -(target.w / 2 + 0.12) : (target.w / 2 + 0.12));
			pts.push([railX, target.y, is3D ? tZ : zFlat]);
			pts.push([sideX, target.y, is3D ? tZ : zFlat]);
		}

		addCleanArrow(pts, { ...common, fillet: 1.5 });
	};

	// Route EVERY edge cleanly based on topology and semantic kind
	for (const edge of edges) {
		const source = nodeItems.get(edge.from);
		const target = nodeItems.get(edge.to);
		if (!source || !target) continue;

		const kind = edge.kind || 'data';
		const flowKey = `${edge.from}->${edge.to}:${edge.tensor}`;
		const srcCol = columns.get(source.columnKey);
		const dstCol = columns.get(target.columnKey);
		const sameCol = source.columnKey === target.columnKey;
		const rankDiff = target.rank - source.rank;

		const isResidual = kind === 'residual' || (sameCol && rankDiff > 1 && isResidualSkipTarget(target.node));
		const isSharedKv = kind === 'shared_kv';
		const edgeColor = isSharedKv
			? pal.edge.shared_kv
			: isResidual
				? pal.edge.residual
				: pal.edge.data;
		const baseOpacity = isSharedKv
			? (currentTheme === 'light' ? 0.78 : 0.72)
			: isResidual
				? (currentTheme === 'light' ? 0.90 : 0.86)
				: (currentTheme === 'light' ? 0.78 : 0.68);

		const sourceHeads = source.headInfo ? source.headInfo.slabs : 1;
		const targetHeads = target.headInfo ? target.headInfo.slabs : 1;
		const bothHeads = Boolean(source.headInfo && target.headInfo);
		const headCount = (expandAllHeads && bothHeads && sameCol && rankDiff === 1)
			? Math.max(1, Math.min(sourceHeads, targetHeads, 16))
			: 1;

		// Precompute shared port X & single elbow lane per edge so multi-head slices never zigzag
		const outList = outgoingBySource.get(edge.from);
		const inList = incomingByTarget.get(edge.to);
		const sxBase = source.x + portOffsetX(source, outList, edge);
		const txBase = target.x + portOffsetX(target, inList, edge);
		let alignedMultiHeadX = null;
		if (headCount > 1 && sameCol && rankDiff === 1 && Math.abs(source.x - target.x) < 1.5) {
			const overlapMin = Math.max(source.x - source.w * 0.42, target.x - target.w * 0.42);
			const overlapMax = Math.min(source.x + source.w * 0.42, target.x + target.w * 0.42);
			if (overlapMin <= overlapMax) {
				const preferX = (inList && inList.length > 1)
					? txBase
					: ((outList && outList.length > 1) ? sxBase : (sxBase + txBase) / 2);
				alignedMultiHeadX = THREE.MathUtils.clamp(preferX, overlapMin, overlapMax);
			}
		}
		let sharedAdjacentElbowIdx = null;

		for (let hIdx = 0; hIdx < headCount; hIdx++) {
			const sHeadIdx = source.headInfo
				? (headCount === 1 ? Math.floor(sourceHeads / 2) : Math.round((hIdx / (headCount - 1)) * (sourceHeads - 1)))
				: 0;
			const tHeadIdx = target.headInfo
				? (headCount === 1 ? Math.floor(targetHeads / 2) : Math.round((hIdx / (headCount - 1)) * (targetHeads - 1)))
				: 0;
			const sZ = (source.z || 0) + (source.headInfo ? headStackZ(source, sHeadIdx) : 0.45);
			const tZ = (target.z || 0) + (target.headInfo ? headStackZ(target, tHeadIdx) : 0.45);
			const thickness = headCount > 1 ? 0.055 : (isResidual ? 0.11 : 0.09);
			const opacity = headCount > 1 ? baseOpacity * 0.68 : baseOpacity;

			const common = {
				color: edgeColor,
				opacity,
				thickness,
				headHeight: headCount > 1 ? 0.38 : 0.52,
				headRadius: headCount > 1 ? 0.14 : 0.2,
				flowKey,
				fromId: edge.from,
				toId: edge.to,
			};

			// Case 1: Cross-column shared_kv -> clean violet arc behind all columns & 3D planes
			if (!sameCol && isSharedKv) {
				const lane = sharedKvLane++;
				const backZ = (branchView3D ? minSceneZ - 4.8 : -3.4) - lane * 1.15;
				const sx = source.x;
				const sy = source.y;
				const tx = target.x;
				const ty = target.y;
				addCleanArrow(
					[
						[sx, sy, sZ],
						[sx, sy, backZ],
						[tx, sy, backZ],
						[tx, ty, backZ],
						[tx, ty, tZ],
					],
					{ ...common, fillet: 2.0 }
				);
				continue;
			}

			// Case 2: Cross-column edge (Vision/Audio -> Embed, Embed -> Layer 0, Layer k -> k+1, Layer -> Output)
			if (!sameCol && srcCol && dstCol) {
				const srcIdx = columnIndexMap.get(srcCol.key) ?? 0;
				const dstIdx = columnIndexMap.get(dstCol.key) ?? 0;
				const colSpan = Math.abs(dstIdx - srcIdx);
				const movingRight = dstCol.centerX >= srcCol.centerX;

				// Non-adjacent cross-column edge -> route cleanly underneath intervening columns
				if (colSpan > 1) {
					const lane = underBusLane++;
					let lowestY = Math.min(source.y - source.h / 2, target.y - target.h / 2);
					const lo = Math.min(srcIdx, dstIdx);
					const hi = Math.max(srcIdx, dstIdx);
					for (let ci = lo + 1; ci < hi; ci++) {
						const midCol = columns.get(columnOrder[ci].key);
						if (midCol && midCol.height) lowestY = Math.min(lowestY, -midCol.height);
					}
					const busY = lowestY - 4.2 - lane * 2.1;
					const tx = target.x + (movingRight ? -(target.w / 2 + 0.12) : target.w / 2 + 0.12);
					const entryX = movingRight
						? dstCol.left - 3.2 - lane * 1.4
						: dstCol.right + 3.2 + lane * 1.4;
					addCleanArrow(
						[
							[source.x, source.y - source.h / 2 - 0.08, sZ],
							[source.x, busY, sZ],
							[entryX, busY, tZ],
							[entryX, target.y, tZ],
							[tx, target.y, tZ],
						],
						{ ...common, fillet: 2.0 }
					);
					continue;
				}

				// Adjacent cross-column edge -> crisp bridge inside the open inter-column gap (avoiding sibling blocks/weights)
				const gapKey = `${srcCol.key}->${dstCol.key}`;
				const lane = nextLane(gapBridgeLane, gapKey);
				const gapCenter = movingRight
					? (srcCol.right + dstCol.left) / 2
					: (dstCol.right + srcCol.left) / 2;
				const laneX = gapCenter + (lane % 2 === 0 ? 1 : -1) * Math.ceil(lane / 2) * 1.45;
				routeWithGutter(srcCol, dstCol, source, target, source.x, target.x, laneX, sZ, tZ, { ...common, fillet: 1.8 }, branchView3D);
				continue;
			}

			// Case 3: Same-column skip edge (rankDiff > 1, both Flat & 3D) -> clear vertical corridor or obstacle-free gutter
			if (sameCol && rankDiff > 1 && srcCol) {
				const sx = source.x + portOffsetX(source, outgoingBySource.get(edge.from), edge);
				const tx = target.x + portOffsetX(target, incomingByTarget.get(edge.to), edge);
				if (isResidual) {
					const lane = nextLane(leftGutterLane, srcCol.key);
					const railX = srcCol.left - (branchView3D ? 2.8 : 2.6) - lane * 1.5;
					routeWithGutter(srcCol, dstCol, source, target, sx, tx, railX, sZ, tZ, common, branchView3D);
				} else {
					const clearX = findClearVerticalX(srcCol, source.rank, target.rank, sx, branchView3D ? sZ : null);
					if (clearX !== null) {
						const sy = source.y - source.h / 2 - 0.08;
						const ty = target.y + target.h / 2 + 0.1;
						const dstRankBox = srcCol.rankBounds?.get(target.rank);
						const entryGapKey = `${target.columnKey}:in:${target.rank}`;
						const elbowIdx = nextLane(rankElbowLane, entryGapKey);
						const topCeiling = (dstRankBox ? dstRankBox.topY : (target.y + target.h / 2));
						const busY = topCeiling + 1.8 + (elbowIdx % 4) * 0.72;
						const midZ = branchView3D ? tZ : Math.max(sZ, tZ) + 0.14;
						const pts = [[sx, sy, sZ]];
						if (Math.abs(clearX - sx) > 0.25) {
							const srcRankBox = srcCol.rankBounds?.get(source.rank);
							const exitGapKey = `${source.columnKey}:out:${source.rank}`;
							const exitIdx = nextLane(rankElbowLane, exitGapKey);
							const departY = (srcRankBox ? srcRankBox.bottomY : (source.y - source.h / 2)) - 1.5 - (exitIdx % 4) * 0.72;
							pts.push([sx, departY, sZ]);
							pts.push([clearX, departY, midZ]);
						}
						pts.push([clearX, busY, midZ]);
						pts.push([tx, busY, tZ]);
						pts.push([tx, ty, tZ]);
						addCleanArrow(pts, { ...common, fillet: 1.45 });
					} else {
						const goLeft = source.x < srcCol.centerX && target.x <= srcCol.centerX;
						const lane = nextLane(goLeft ? leftGutterLane : rightGutterLane, srcCol.key);
						const offset = (branchView3D ? 2.8 : 2.6) + lane * 1.5;
						const railX = goLeft ? (srcCol.left - offset) : (srcCol.right + offset);
						routeWithGutter(srcCol, dstCol, source, target, sx, tx, railX, sZ, tZ, common, branchView3D);
					}
				}
				continue;
			}

			// Case 4: Adjacent rank (rankDiff === 1) -> crisp vertical or rounded elbow strictly inside open inter-rank air gap
			const sx = alignedMultiHeadX !== null ? alignedMultiHeadX : sxBase;
			const tx = alignedMultiHeadX !== null ? alignedMultiHeadX : txBase;
			const sy = source.y - source.h / 2 - 0.08;
			const ty = target.y + target.h / 2 + 0.1;

			if (
				alignedMultiHeadX !== null
				|| (Math.abs(tx - sx) < 0.3 && (!branchView3D || Math.abs(tZ - sZ) < 0.35))
			) {
				addCleanArrow([[sx, sy, sZ], [tx, ty, tZ]], { ...common, fillet: 0 });
			} else {
				const gapKey = `${source.columnKey}:${source.rank}`;
				if (sharedAdjacentElbowIdx === null) {
					sharedAdjacentElbowIdx = nextLane(rankElbowLane, gapKey);
				}
				const elbowIdx = sharedAdjacentElbowIdx;
				const spanY = sy - ty;
				const frac = THREE.MathUtils.clamp(0.46 + ((elbowIdx % 5) - 2) * 0.095, 0.24, 0.74);
				const busY = sy - spanY * frac;
				if (branchView3D) {
					addCleanArrow(
						[
							[sx, sy, sZ],
							[sx, busY, sZ],
							[tx, busY, tZ],
							[tx, ty, tZ],
						],
						{ ...common, fillet: Math.min(1.4, spanY * 0.3) }
					);
				} else {
					const midZ = headCount > 1
						? (sZ + tZ) / 2
						: (sZ + tZ) / 2 + ((elbowIdx % 5) - 2) * 0.22;
					addCleanArrow(
						[
							[sx, sy, sZ],
							[sx, busY, midZ],
							[tx, busY, midZ],
							[tx, ty, tZ],
						],
						{ ...common, fillet: Math.min(1.15, spanY * 0.28) }
					);
				}
			}
		}
	}

	// Weight arrows (W -> op)
	for (const node of nodes) {
		const target = nodeItems.get(node.id);
		const weight = weightItems.get(node.id);
		if (weight && target) addWeightArrow(weight, target);
	}

	setupFlow(skeleton, nodeItems);

	// Column headers & divider bars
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
		const headerLabel = addLabel(meta.label, column.centerX, 3.8, 1.2, {
			section: true,
			centerX: 0.5,
			centerY: 0.5,
			tone: identity ? identity.attention : undefined,
			shared: Boolean(identity && identity.kv === 'shared'),
			producer: Boolean(identity && identity.kv === 'producer'),
			engram: Boolean(identity && identity.engram),
		});
		if (meta.key === 'vision' || meta.key === 'audio') {
			sectionColumnLabels[meta.key] = { obj: headerLabel, baseLabel: meta.label };
		}
		addLine(
			[[column.left, 2.4], [column.right, 2.4]],
			pal.line,
			currentTheme === 'light' ? 0.35 : 0.32
		);
	}

	// Render crisp HTML/CSS Layer Forward-Order Strip (world-anchored above columns by default, or pinned to HUD)
	hasLayerSchedule = Boolean(skeleton.model && Array.isArray(skeleton.model.layer_schedule) && skeleton.model.layer_schedule.length);
	if (layerMapContainer) {
		renderLayerMap(layerMapContainer, skeleton, {
			pinned: layerMapPinned,
			onSelectLayer: focusColumnForLayerEntry,
			onTogglePin: () => {
				layerMapPinned = !layerMapPinned;
				mountHeaderOverlays();
				if (!hasInteracted) configureCamera();
			},
			onHide: () => {
				layerMapHidden = true;
				syncLayerMapVisibility();
			},
		});
	}

	// Sync multimodal input toggles & visual dimmed state
	modelModalities = {
		vision: presentSections.has('vision'),
		audio: presentSections.has('audio'),
	};
	syncModalityControls();

	// Clean content bounds & world-anchor midpoint (configureCamera accounts dynamically for HUD height!)
	const contentBounds = new THREE.Box3().setFromObject(modelGroup);
	if (!contentBounds.isEmpty()) {
		const contentSizeY = contentBounds.max.y - contentBounds.min.y;
		const anchorY = Math.max(14, contentBounds.max.y + Math.max(10, contentSizeY * 0.11));
		layerMapAnchorPos.set((contentBounds.min.x + contentBounds.max.x) / 2, anchorY, 1.2);
		viewBounds.copy(contentBounds).expandByScalar(5.5);
		viewBounds.max.y += 6;
		viewBounds.min.y -= 6;
	} else {
		layerMapAnchorPos.set(0, 14, 1.2);
	}
	syncLayerMapVisibility(false);

	const tensorCount = Object.keys(skeleton.tensors).length;
	const modelName = (skeleton.model && (skeleton.model.name || skeleton.model.id)) || 'model';
	const sequenceLength = skeleton.input && Number.isFinite(skeleton.input.sequence_length) ? skeleton.input.sequence_length : '—';
	const representative = skeleton.model && skeleton.model.layer_mode === 'representative';
	const cardLines = skeleton.model && Array.isArray(skeleton.model.card_lines)
		? skeleton.model.card_lines
		: [
			`${totalLayers} layers · ${nodes.length} ops · ${edges.length} edges`,
			`${tensorCount} tensor shapes · ${representative ? `${presentLayers.length} variants + ${totalLayers}-layer map` : `${presentLayers.length} layers`} · seq ${sequenceLength}`,
		];
	updateModelCard(modelName, cardLines, buildContextInfo(skeleton));
	updateHeadToggle(skeleton);
	finalizeBuild();
	renderCurrentTokenJourney(skeleton);

	// Run real-time verification (preserving any extra HF checkpoint checks)
	const extraChecks = currentVerification && Array.isArray(currentVerification.checks)
		? currentVerification.checks.filter((c) => c.id === 'checkpoint_keys' || c.id === 'checkpoint_shapes')
		: [];
	currentVerification = verifySkeleton(skeleton, extraChecks);
	updateVerificationBadge(currentVerification);
	setPanelStatus(`Rendered ${modelName} · ${totalLayers} layers · ${nodes.length} ops · ${edges.length} edges.`);
}

/* --- Camera & Viewport Sizing ------------------------------------ */

function formatCompactContext(n) {
	if (!Number.isFinite(n) || n <= 0) return '—';
	if (n >= 1000000) {
		const mBin = n / 1048576;
		if (Math.abs(mBin - Math.round(mBin)) < 0.01) return `${Math.round(mBin)}M`;
		const mDec = n / 1e6;
		return mDec >= 10 ? `${Math.round(mDec)}M` : `${Number(mDec.toFixed(1))}M`;
	}
	if (n >= 1024) {
		const kBin = n / 1024;
		if (Math.abs(kBin - Math.round(kBin)) < 0.01) return `${Math.round(kBin)}K`;
		const kDec = n / 1000;
		return kDec >= 10 ? `${Math.round(kDec)}K` : `${Number(kDec.toFixed(1))}K`;
	}
	return Math.round(n).toLocaleString();
}

function buildContextInfo(skeleton) {
	if (!skeleton || !skeleton.model) return null;
	const cfg = skeleton.model.config || {};
	const nodes = (skeleton.graph && Array.isArray(skeleton.graph.nodes)) ? skeleton.graph.nodes : [];

	const ropeNodes = nodes.filter((n) => n && n.op === 'rope' && !(n.attrs && n.attrs.inverse));
	const posNode = nodes.find((n) => n && (n.id === 'embed.position_lookup' || n.id === 'embed.pos_lookup' || n.op === 'positional_embedding'));
	const hasSsm = nodes.some((n) => n && (n.op === 'ssm_scan' || n.op === 'mamba_scan'));
	const hasAttn = nodes.some((n) => n && (n.op === 'qk_dot' || n.op === 'sparse_attention' || n.op === 'flash_attn'));

	const encPos = Number(cfg.max_source_positions);
	const decPos = Number(cfg.max_target_positions);
	if (Number.isFinite(encPos) && encPos > 0 && Number.isFinite(decPos) && decPos > 0) {
		return `Max context: ${encPos.toLocaleString()} enc / ${decPos.toLocaleString()} dec positions`;
	}

	const rawMaxCtx = cfg.max_position_embeddings
		?? cfg.n_positions
		?? cfg.max_sequence_length
		?? cfg.max_seq_len
		?? cfg.seq_length
		?? cfg.block_size
		?? cfg.n_ctx
		?? skeleton.model.n_ctx
		?? posNode?.attrs?.block_size
		?? null;
	const maxCtx = Number.isFinite(Number(rawMaxCtx)) && Number(rawMaxCtx) > 0 ? Number(rawMaxCtx) : null;

	if (!maxCtx) {
		if (hasSsm && !hasAttn && ropeNodes.length === 0) {
			return 'Max context: Unbounded (O(T) recurrent SSM state)';
		}
		return null;
	}

	const parts = [
		maxCtx >= 1024
			? `Max context: ${formatCompactContext(maxCtx)} (${maxCtx.toLocaleString()} tokens)`
			: `Max context: ${maxCtx.toLocaleString()} tokens`,
	];

	const slidingWin = Number(cfg.sliding_window ?? cfg.local_attention_window);
	if (Number.isFinite(slidingWin) && slidingWin > 0) {
		parts.push(`SWA-${slidingWin}`);
	}

	const ropeTheta = Number(cfg.rope_theta);
	if (Number.isFinite(ropeTheta) && ropeTheta > 0) {
		parts.push(`rope_theta ${formatCompactContext(ropeTheta)}`);
	}

	const ropeScaling = (cfg.rope_scaling && typeof cfg.rope_scaling === 'object') ? cfg.rope_scaling : null;
	if (ropeScaling && (ropeScaling.type || ropeScaling.rope_type || ropeScaling.factor)) {
		const rType = ropeScaling.type || ropeScaling.rope_type || 'rope_scaling';
		const rFactor = Number(ropeScaling.factor);
		parts.push(Number.isFinite(rFactor) && rFactor > 0 ? `${rType} ×${rFactor}` : `${rType}`);
	}

	return parts.join(' · ');
}

function mountHeaderOverlays() {
	if (layerMapWorldObj) {
		if (modelCard && headStack && modelCard.parentElement !== headStack) {
			headStack.appendChild(modelCard);
		}
		if (layerMapContainer && headStack && layerMapContainer.parentElement !== headStack) {
			headStack.appendChild(layerMapContainer);
		}
		if (layerMapWorldObj.element && layerMapWorldObj.element.parentNode) {
			layerMapWorldObj.element.parentNode.removeChild(layerMapWorldObj.element);
		}
		modelGroup.remove(layerMapWorldObj);
		layerMapWorldObj = null;
	}
	worldHeaderInner = null;

	const showCard = Boolean(modelCard && !modelCardHidden);
	const showMap = Boolean(layerMapContainer && hasLayerSchedule && !layerMapHidden);

	if (modelCard) {
		modelCard.hidden = !showCard;
		modelCard.classList.toggle('is-hidden', !showCard);
	}
	if (modelCardToggleButton) {
		modelCardToggleButton.hidden = !modelCardHidden;
	}
	if (modelCardPinBtn) {
		modelCardPinBtn.classList.toggle('is-pinned', modelCardPinned);
		modelCardPinBtn.setAttribute('aria-pressed', String(modelCardPinned));
		modelCardPinBtn.textContent = modelCardPinned ? 'Pinned' : 'Pin';
		modelCardPinBtn.title = modelCardPinned ? 'Unpin model card back into the 3D scene' : 'Pin model card to top HUD';
	}
	if (layerMapContainer) {
		layerMapContainer.hidden = !showMap;
		setLayerMapPinnedState(layerMapContainer, layerMapPinned);
	}

	// Keep pinned or hidden elements parked inside .llm-head-stack
	if (headStack) {
		if (modelCard && (modelCardPinned || !showCard)) {
			modelCard.classList.remove('is-world-anchored');
			headStack.appendChild(modelCard);
		}
		if (layerMapContainer && (layerMapPinned || !showMap)) {
			layerMapContainer.classList.remove('is-world-anchored');
			headStack.appendChild(layerMapContainer);
		}
		if (modelCard && layerMapContainer && modelCard.parentElement === headStack && layerMapContainer.parentElement === headStack) {
			headStack.insertBefore(modelCard, layerMapContainer);
		}
	}

	const worldCard = showCard && !modelCardPinned;
	const worldMap = showMap && !layerMapPinned;
	if (!worldCard && !worldMap) {
		currentLayerMapScale = 1;
		return;
	}

	const worldWrap = document.createElement('div');
	worldWrap.className = 'llm-layer-map-world';
	const inner = document.createElement('div');
	inner.className = 'llm-world-header-inner';
	if (worldCard && modelCard) {
		modelCard.classList.add('is-world-anchored');
		inner.appendChild(modelCard);
	}
	if (worldMap && layerMapContainer) {
		layerMapContainer.classList.add('is-world-anchored');
		inner.appendChild(layerMapContainer);
	}
	worldWrap.appendChild(inner);
	worldHeaderInner = inner;
	// Attach into labelRenderer now so offsetHeight measures accurately before first frame
	labelRenderer.domElement.appendChild(worldWrap);

	layerMapWorldObj = new CSS2DObject(worldWrap);
	layerMapWorldObj.position.copy(layerMapAnchorPos);
	layerMapWorldObj.center.set(0.5, 1);
	modelGroup.add(layerMapWorldObj);

	const distance = camera.position.distanceTo(controls.target);
	const scale = initialDistance > 0 && distance > 0
		? THREE.MathUtils.clamp(initialDistance / distance, 0.25, 2.4)
		: 1;
	currentLayerMapScale = scale;
	inner.style.setProperty('--layer-map-scale', scale.toFixed(3));
}

function syncLayerMapVisibility(refit = true) {
	mountHeaderOverlays();
	if (layerMapToggleButton) {
		layerMapToggleButton.hidden = !hasLayerSchedule;
		layerMapToggleButton.textContent = layerMapHidden ? 'Show layer map' : 'Hide layer map';
	}
	if (refit && !hasInteracted) configureCamera();
}

function syncModalityControls() {
	const hasAny = modelModalities.vision || modelModalities.audio;
	if (modalitySection) modalitySection.hidden = !hasAny;
	if (modVisionBtn) {
		modVisionBtn.hidden = !modelModalities.vision;
		modVisionBtn.classList.toggle('is-active', activeModalities.vision);
		modVisionBtn.setAttribute('aria-pressed', String(activeModalities.vision));
		modVisionBtn.textContent = `${activeModalities.vision ? '✓' : '✕'} Image / Video`;
	}
	if (modAudioBtn) {
		modAudioBtn.hidden = !modelModalities.audio;
		modAudioBtn.classList.toggle('is-active', activeModalities.audio);
		modAudioBtn.setAttribute('aria-pressed', String(activeModalities.audio));
		modAudioBtn.textContent = `${activeModalities.audio ? '✓' : '✕'} Audio`;
	}

	// Dim/restore 3D encoder columns & HUD badges
	for (const mod of ['vision', 'audio']) {
		const enabled = !modelModalities[mod] || activeModalities[mod];
		for (const v of sectionVisuals[mod] || []) {
			v.material.opacity = enabled ? 1.0 : 0.22;
			v.outlineMat.opacity = enabled ? (currentTheme === 'light' ? 0.78 : 0.62) : 0.2;
			if (v.labelEl) v.labelEl.classList.toggle('llm-label--skipped', !enabled);
		}
		const colHdr = sectionColumnLabels[mod];
		if (colHdr && colHdr.obj && colHdr.obj.element) {
			colHdr.obj.element.textContent = enabled ? colHdr.baseLabel : `${colHdr.baseLabel}\n(skipped)`;
			colHdr.obj.element.classList.toggle('llm-label--skipped', !enabled);
		}
	}
	if (layerMapContainer) {
		setLayerMapModalities(layerMapContainer, activeModalities);
	}
	if (modalityNote) {
		const activeList = ['Text'];
		if (modelModalities.vision && activeModalities.vision) activeList.push('Vision');
		if (modelModalities.audio && activeModalities.audio) activeList.push('Audio');
		const skippedList = [];
		if (modelModalities.vision && !activeModalities.vision) skippedList.push('Vision');
		if (modelModalities.audio && !activeModalities.audio) skippedList.push('Audio');
		if (skippedList.length) {
			modalityNote.textContent = `${activeList.join(' + ')} run; ${skippedList.join(' & ')} skipped (0 FLOPs).`;
		} else {
			modalityNote.textContent = `${activeList.join(' + ')} run concurrently and sync at Merge.`;
		}
	}
}

function updateModelCard(title, lines, ctxSummary = '') {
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
	if (modelCtxWrap && modelCtxSummary) {
		if (ctxSummary) {
			modelCtxWrap.hidden = false;
			modelCtxSummary.textContent = ctxSummary;
		} else {
			modelCtxWrap.hidden = true;
			modelCtxSummary.textContent = '';
		}
	}
	if (!modelCardHidden) showModelCard();
}

function hideModelCard() {
	modelCardHidden = true;
	mountHeaderOverlays();
}

function showModelCard() {
	modelCardHidden = false;
	mountHeaderOverlays();
}

function configureCamera() {
	cameraFocusAnim = null;
	const isMobile = stage.clientWidth <= 800;
	const bounds = viewBounds.clone();
	for (const line of sectionLines) line.visible = !isMobile;
	const worldHeaderVisible = Boolean(layerMapWorldObj && worldHeaderInner);
	if (worldHeaderVisible) {
		bounds.max.y = Math.max(bounds.max.y, layerMapAnchorPos.y + 4);
	}
	const size = bounds.getSize(new THREE.Vector3());
	const center = bounds.getCenter(new THREE.Vector3());
	const verticalFov = THREE.MathUtils.degToRad(camera.fov);

	// Dynamically reserve exact pixel height for #llm-model-card + #llm-layer-map (HUD or world-anchored) & legend
	const viewportH = Math.max(320, stage.clientHeight);
	const worldHeaderHeightPx = worldHeaderVisible ? ((worldHeaderInner.offsetHeight || 110) + 18) : 0;
	const headStackHeightPx = headStack && headStack.offsetHeight > 0 ? (headStack.offsetHeight + 22) : 14;
	const mobileControlsPx = isMobile ? 42 : 0;
	const hudTopPx = headStackHeightPx + worldHeaderHeightPx + mobileControlsPx;
	const hudBottomPx = 76;
	const availFrac = THREE.MathUtils.clamp(1 - (hudTopPx + hudBottomPx) / viewportH, 0.42, 0.88);

	const effectiveW = branchView3D ? (size.x * 0.912 + size.z * 0.410) : size.x;
	const fitHeight = (size.y / availFrac) / (2 * Math.tan(verticalFov / 2));
	const fitWidth = effectiveW / (2 * Math.tan(verticalFov / 2) * camera.aspect);
	const distance = Math.max(fitHeight, fitWidth) * (branchView3D ? 1.06 : 1.05);

	// Shift target upward (and rightward on screen away from 44px mobile rail) so scene centers cleanly
	const visibleWorldH = 2 * distance * Math.tan(verticalFov / 2);
	const visibleWorldW = visibleWorldH * camera.aspect;
	const shiftFrac = (hudTopPx - hudBottomPx) / (2 * viewportH);
	center.y += visibleWorldH * shiftFrac;
	if (isMobile) {
		center.x -= visibleWorldW * (22 / Math.max(240, stage.clientWidth));
	}

	const direction = branchView3D
		? new THREE.Vector3(0.70, 0.30, 1.56).normalize()
		: new THREE.Vector3(0.55, 0.22, 1.0).normalize();
	camera.position.copy(center).add(direction.multiplyScalar(distance));
	controls.target.copy(center);
	controls.minDistance = distance * 0.015;
	controls.maxDistance = distance * 2.8;
	camera.near = Math.max(0.05, distance * 0.0003);
	camera.far = Math.max(3000, distance * 6);
	camera.updateProjectionMatrix();
	controls.update();
	initialDistance = distance;
	hasInteracted = false;
	currentLabelScale = 1;
	stage.style.setProperty('--label-scale', '1');
	currentLayerMapScale = 1;
	if (worldHeaderInner) {
		worldHeaderInner.style.setProperty('--layer-map-scale', '1');
	}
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
	for (const line of sectionLines) line.visible = !isMobile;
	if (currentSkeleton && isMobile !== lastLayoutIsMobile) {
		renderSkeleton(currentSkeleton);
		return;
	}
	if (!hasInteracted) configureCamera();
}

function resetView() {
	hideTooltip();
	showModelCard();
	hasInteracted = false;
	configureCamera();
}

/* --- Hover Tooltip (KaTeX) & Click-to-Pin Block Inspector -------- */

function setHovered(mesh) {
	if (hovered === mesh) return;
	if (hovered && hovered !== inspectedMesh) {
		const mat = hovered.userData.visualMaterial || hovered.material;
		const vis = hovered.userData.visualMesh || hovered;
		mat.emissiveIntensity = Number.isFinite(hovered.userData.baseEmissive) ? hovered.userData.baseEmissive : 0;
		vis.scale.setScalar(1);
	}
	hovered = mesh;
	if (hovered && hovered !== inspectedMesh) {
		const mat = hovered.userData.visualMaterial || hovered.material;
		const vis = hovered.userData.visualMesh || hovered;
		mat.emissiveIntensity = currentTheme === 'light' ? 0.18 : 0.34;
		vis.scale.setScalar(1.025);
	}
}

function showTooltip(mesh, event) {
	const rect = stage.getBoundingClientRect();
	const exp = mesh.userData.explanation;
	tooltip.replaceChildren();

	const head = document.createElement('div');
	head.className = 'llm-tooltip-head';
	const name = document.createElement('strong');
	name.textContent = exp ? exp.title : mesh.userData.name;
	const sub = document.createElement('span');
	sub.className = 'llm-tooltip-sub';
	sub.textContent = exp ? exp.subtitle : (mesh.userData.kind === 'weight' ? 'Parameter' : 'Operation');
	head.append(name, sub);
	tooltip.append(head);

	if (mesh.userData.shape) {
		const shape = document.createElement('span');
		shape.className = 'llm-tooltip-shape';
		shape.textContent = `shape ${mesh.userData.shape}`;
		tooltip.append(shape);
	}

	if (exp && exp.shortSummary) {
		const desc = document.createElement('div');
		desc.className = 'llm-tooltip-description';
		desc.textContent = exp.shortSummary;
		tooltip.append(desc);
	}

	if (exp && exp.latex) {
		const formulaEl = document.createElement('div');
		formulaEl.className = 'llm-tooltip-formula';
		renderLatex(formulaEl, exp.latex, true);
		tooltip.append(formulaEl);
	}

	const cta = document.createElement('div');
	cta.className = 'llm-tooltip-cta';
	const metaSpan = document.createElement('span');
	metaSpan.textContent = (exp && exp.meta) ? exp.meta : '';
	const clickHint = document.createElement('span');
	clickHint.textContent = 'Click block for full breakdown →';
	cta.append(metaSpan, clickHint);
	tooltip.append(cta);

	tooltip.classList.add('is-visible');
	const tw = tooltip.offsetWidth;
	const th = tooltip.offsetHeight;
	let x = event.clientX - rect.left + 14;
	let y = event.clientY - rect.top + 14;
	if (x + tw > rect.width - 10) x = event.clientX - rect.left - tw - 14;
	if (y + th > rect.height - 10) y = event.clientY - rect.top - th - 14;
	tooltip.style.left = `${Math.max(8, x)}px`;
	tooltip.style.top = `${Math.max(8, y)}px`;
}

function hideTooltip() {
	tooltip.classList.remove('is-visible');
	setHovered(null);
}

function clearInspectedHighlight() {
	if (!flowRunning && !flowPaused) resetFlowEdges();
	if (inspectedMesh) {
		const mat = inspectedMesh.userData.visualMaterial || inspectedMesh.material;
		const vis = inspectedMesh.userData.visualMesh || inspectedMesh;
		mat.emissiveIntensity = Number.isFinite(inspectedMesh.userData.baseEmissive) ? inspectedMesh.userData.baseEmissive : 0;
		vis.scale.setScalar(1);
	}
}

function highlightInspectedConnections(mesh) {
	if (!mesh) return;
	const pal = palette();
	const mat = mesh.userData.visualMaterial || mesh.material;
	const vis = mesh.userData.visualMesh || mesh;
	mat.emissive.setHex(pal.inspect.emissive);
	mat.emissiveIntensity = currentTheme === 'light' ? 0.25 : 0.45;
	vis.scale.setScalar(1.04);

	if (!flowRunning && !flowPaused && mesh.userData.nodeId) {
		const connected = edgeVisualsByNode.get(mesh.userData.nodeId) || [];
		for (const visual of connected) {
			visual.material.color.setHex(pal.inspect.edge);
			visual.material.opacity = 0.96;
		}
	}
}

function fmtStatNum(value) {
	if (!Number.isFinite(value)) return '—';
	const abs = Math.abs(value);
	if (abs >= 100) return value.toFixed(1);
	if (abs >= 10) return value.toFixed(2);
	return value.toFixed(3);
}

function fmtSparsityPct(value) {
	if (!Number.isFinite(value)) return '—';
	const pct = value <= 1 ? value * 100 : value;
	return `${pct.toFixed(1)}%`;
}

function buildLiveSparklineSvg(values) {
	const ns = 'http://www.w3.org/2000/svg';
	const w = 280;
	const h = 54;
	const padX = 6;
	const padY = 6;
	const midY = h / 2;
	const maxBarH = (h / 2) - padY;

	const svg = document.createElementNS(ns, 'svg');
	svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
	svg.setAttribute('class', 'llm-live-spark-svg');
	svg.setAttribute('role', 'img');
	svg.setAttribute('aria-label', 'Activation sample distribution');

	const baseline = document.createElementNS(ns, 'line');
	baseline.setAttribute('x1', String(padX));
	baseline.setAttribute('x2', String(w - padX));
	baseline.setAttribute('y1', String(midY));
	baseline.setAttribute('y2', String(midY));
	baseline.setAttribute('stroke', currentTheme === 'dark' ? 'rgba(148,163,184,0.32)' : 'rgba(100,116,139,0.32)');
	baseline.setAttribute('stroke-width', '1');
	baseline.setAttribute('stroke-dasharray', '2 2');
	svg.appendChild(baseline);

	const nums = values.map((v) => Number(v)).filter((v) => Number.isFinite(v));
	if (!nums.length) return svg;

	const absMax = Math.max(1e-6, ...nums.map((v) => Math.abs(v)));
	const usableW = w - padX * 2;
	const step = usableW / nums.length;
	const barW = Math.max(2, step * 0.62);
	const posColor = currentTheme === 'dark' ? '#34d399' : '#059669';
	const negColor = currentTheme === 'dark' ? '#fb923c' : '#d97706';
	const lineColor = currentTheme === 'dark' ? '#60a5fa' : '#2563eb';
	const pts = [];

	nums.forEach((val, idx) => {
		const norm = THREE.MathUtils.clamp(val / absMax, -1, 1);
		const cx = padX + (idx + 0.5) * step;
		const bh = Math.max(1.2, Math.abs(norm) * maxBarH);
		const y = norm >= 0 ? midY - bh : midY;
		const rect = document.createElementNS(ns, 'rect');
		rect.setAttribute('x', (cx - barW / 2).toFixed(2));
		rect.setAttribute('y', y.toFixed(2));
		rect.setAttribute('width', barW.toFixed(2));
		rect.setAttribute('height', bh.toFixed(2));
		rect.setAttribute('rx', '1');
		rect.setAttribute('fill', norm >= 0 ? posColor : negColor);
		rect.setAttribute('fill-opacity', '0.78');
		svg.appendChild(rect);
		pts.push(`${cx.toFixed(2)},${(midY - norm * maxBarH).toFixed(2)}`);
	});

	if (pts.length >= 2) {
		const poly = document.createElementNS(ns, 'polyline');
		poly.setAttribute('fill', 'none');
		poly.setAttribute('stroke', lineColor);
		poly.setAttribute('stroke-width', '1.35');
		poly.setAttribute('stroke-linejoin', 'round');
		poly.setAttribute('stroke-linecap', 'round');
		poly.setAttribute('points', pts.join(' '));
		svg.appendChild(poly);
	}
	return svg;
}

function renderInspectorLiveTensor(data) {
	if (!inspectorLiveWrap || !inspectorLiveContent) return;
	inspectorLiveContent.replaceChildren();

	const tokenPos = Number.isFinite(data?.token_pos) ? data.token_pos : (liveBridge.selectedTokenPos ?? 0);
	const tokObj = Array.isArray(liveBridge.tokens)
		? liveBridge.tokens.find((t) => (t.pos ?? -1) === tokenPos) || liveBridge.tokens[tokenPos]
		: null;
	const tokLabel = tokObj && tokObj.text !== undefined ? ` "${tokObj.text}"` : '';
	const shapeLabel = Array.isArray(data?.shape) && data.shape.length ? `[${data.shape.join(', ')}]` : '';
	const dtypeLabel = data?.dtype ? ` · ${data.dtype}` : '';
	if (inspectorLiveMeta) {
		inspectorLiveMeta.textContent = `tok #${tokenPos}${tokLabel}${dtypeLabel}${shapeLabel ? ` · ${shapeLabel}` : ''}`;
	}

	// 1. Stat grid: RMS, Min, Max, Mean, Sparsity (only when numeric tensor stats exist)
	const hasNumericStats = [data?.rms, data?.min, data?.max, data?.mean, data?.sparsity].some((v) => Number.isFinite(v));
	if (hasNumericStats) {
		const grid = document.createElement('div');
		grid.className = 'llm-live-stats-grid';
		const stats = [
			['RMS', fmtStatNum(data?.rms)],
			['Min', fmtStatNum(data?.min)],
			['Max', fmtStatNum(data?.max)],
			['Mean', fmtStatNum(data?.mean)],
			['Sparsity', fmtSparsityPct(data?.sparsity)],
		];
		for (const [k, v] of stats) {
			const cell = document.createElement('div');
			cell.className = 'llm-live-stat';
			const kEl = document.createElement('span');
			kEl.className = 'llm-live-stat-k';
			kEl.textContent = k;
			const vEl = document.createElement('span');
			vEl.className = 'llm-live-stat-v';
			vEl.textContent = v;
			cell.append(kEl, vEl);
			grid.append(cell);
		}
		inspectorLiveContent.append(grid);
	}

	// 2. Sparkline / activation bar chart from sample_values
	if (Array.isArray(data?.sample_values) && data.sample_values.length) {
		const block = document.createElement('div');
		block.className = 'llm-live-block';
		const sub = document.createElement('div');
		sub.className = 'llm-live-subhead';
		const title = document.createElement('span');
		title.textContent = `Activation samples (${data.sample_values.length} pts)`;
		const range = document.createElement('span');
		range.textContent = `[${fmtStatNum(data?.min)}, ${fmtStatNum(data?.max)}]`;
		sub.append(title, range);
		block.append(sub, buildLiveSparklineSvg(data.sample_values));
		inspectorLiveContent.append(block);
	}

	// 3. Active MoE expert chips
	if (Array.isArray(data?.active_experts) && data.active_experts.length) {
		const block = document.createElement('div');
		block.className = 'llm-live-block';
		const sub = document.createElement('div');
		sub.className = 'llm-live-subhead';
		const title = document.createElement('span');
		title.textContent = 'Active MoE experts';
		sub.append(title);
		const chips = document.createElement('div');
		chips.className = 'llm-live-experts';
		for (const exp of data.active_experts) {
			const chip = document.createElement('span');
			chip.className = 'llm-live-expert-chip';
			if (exp && typeof exp === 'object') {
				const id = exp.id ?? exp.expert ?? '?';
				const wt = Number.isFinite(exp.weight) ? ` (${exp.weight.toFixed(2)})` : '';
				chip.textContent = `#${id}${wt}`;
			} else {
				chip.textContent = `#${exp}`;
			}
			chips.append(chip);
		}
		block.append(sub, chips);
		inspectorLiveContent.append(block);
	}

	// 4. Attention weight bars
	const attnRows = [];
	if (data?.attn_weights && Array.isArray(data.attn_weights.tokens) && Array.isArray(data.attn_weights.scores)) {
		const len = Math.min(data.attn_weights.tokens.length, data.attn_weights.scores.length);
		for (let i = 0; i < len; i++) {
			attnRows.push({
				token: String(data.attn_weights.tokens[i]),
				score: Number(data.attn_weights.scores[i]) || 0,
			});
		}
	} else if (Array.isArray(data?.attn_weights)) {
		for (const item of data.attn_weights) {
			if (!item) continue;
			attnRows.push({
				token: String(item.token ?? `#${item.pos ?? '?'}`),
				score: Number(item.score ?? item.weight ?? 0),
			});
		}
	}
	if (attnRows.length) {
		const block = document.createElement('div');
		block.className = 'llm-live-block';
		const sub = document.createElement('div');
		sub.className = 'llm-live-subhead';
		const title = document.createElement('span');
		title.textContent = 'Attention weights';
		sub.append(title);
		const list = document.createElement('div');
		list.className = 'llm-live-attn-list';
		const maxScore = Math.max(0.01, ...attnRows.map((r) => r.score));
		for (const row of attnRows.slice(0, 12)) {
			const rowEl = document.createElement('div');
			rowEl.className = 'llm-live-attn-row';
			const tokEl = document.createElement('span');
			tokEl.className = 'llm-live-attn-tok';
			tokEl.textContent = `"${row.token}"`;
			tokEl.title = row.token;
			const track = document.createElement('div');
			track.className = 'llm-live-attn-track';
			const fill = document.createElement('div');
			fill.className = 'llm-live-attn-fill';
			fill.style.width = `${THREE.MathUtils.clamp((row.score / Math.max(1, maxScore)) * 100, 2, 100).toFixed(1)}%`;
			track.append(fill);
			const valEl = document.createElement('span');
			valEl.className = 'llm-live-attn-val';
			valEl.textContent = row.score.toFixed(2);
			rowEl.append(tokEl, track, valEl);
			list.append(rowEl);
		}
		block.append(sub, list);
		inspectorLiveContent.append(block);
	}

	// 5. Top 10 / Top 20 Next Tokens at LM Head / Output nodes
	const rawTopTokens = Array.isArray(data?.top_tokens) && data.top_tokens.length
		? data.top_tokens
		: (liveBridge.finalTopProbs && liveBridge.finalTopProbs.length && (
			(data?.node_id && /final\.|output\.|lm_head|logits|softcap|argmax/i.test(data.node_id))
			|| (inspectedMesh?.userData?.explanation?.subtitle || '').includes('Output Head')
		) ? liveBridge.finalTopProbs : []);

	if (rawTopTokens.length) {
		const block = document.createElement('div');
		block.className = 'llm-live-block';
		const sub = document.createElement('div');
		sub.className = 'llm-live-subhead';
		const title = document.createElement('span');
		const list = document.createElement('div');
		list.className = 'llm-live-topk-list';

		const drawRows = () => {
			const limit = inspectorTopKLimit === 20 && rawTopTokens.length > 10 ? 20 : 10;
			const shown = rawTopTokens.slice(0, limit);
			title.textContent = `Top ${shown.length} Next Tokens`;
			list.replaceChildren();
			const maxProb = Math.max(0.01, ...shown.map((t) => Number(t?.prob) || 0));
			shown.forEach((entry, idx) => {
				const row = document.createElement('div');
				row.className = `llm-live-topk-row${idx === 0 ? ' is-top' : ''}`;
				const rankEl = document.createElement('span');
				rankEl.className = 'llm-live-topk-rank';
				rankEl.textContent = `#${idx + 1}`;
				const rawTok = String(entry?.token ?? '');
				const tokDisp = rawTok.replace(/\n/g, '\\n') || ' ';
				const tokEl = document.createElement('span');
				tokEl.className = 'llm-live-attn-tok';
				tokEl.textContent = `"${tokDisp}"`;
				const prob = Number(entry?.prob) || 0;
				const track = document.createElement('div');
				track.className = 'llm-live-attn-track';
				const fill = document.createElement('div');
				fill.className = 'llm-live-attn-fill';
				fill.style.width = `${Math.max(2, Math.min(100, (prob / maxProb) * 100)).toFixed(1)}%`;
				track.append(fill);
				const valEl = document.createElement('span');
				valEl.className = 'llm-live-attn-val';
				const pct = prob * 100;
				valEl.textContent = pct >= 1 ? `${pct.toFixed(1)}%` : (pct >= 0.05 ? `${pct.toFixed(2)}%` : '<0.1%');
				const logitTxt = Number.isFinite(entry?.logit) ? ` · logit ${entry.logit.toFixed(2)}` : '';
				row.title = `#${idx + 1} "${tokDisp}" · ${pct.toFixed(2)}%${logitTxt}`;
				row.append(rankEl, tokEl, track, valEl);
				list.append(row);
			});
		};

		sub.append(title);
		if (rawTopTokens.length > 10) {
			const toggleBtn = document.createElement('button');
			toggleBtn.type = 'button';
			toggleBtn.className = 'llm-live-topk-toggle';
			const syncLabel = () => {
				toggleBtn.textContent = inspectorTopKLimit === 20 ? 'Show Top 10' : `Show Top ${Math.min(20, rawTopTokens.length)}`;
			};
			syncLabel();
			toggleBtn.addEventListener('click', () => {
				inspectorTopKLimit = inspectorTopKLimit === 20 ? 10 : 20;
				syncLabel();
				drawRows();
			});
			sub.append(toggleBtn);
		}
		drawRows();
		block.append(sub, list);
		inspectorLiveContent.append(block);
	}
}

async function loadInspectorLiveTensor(mesh) {
	if (!inspectorLiveWrap || !inspectorLiveContent) return;
	if (!liveBridge.connected || !mesh?.userData?.nodeId) {
		inspectorLiveWrap.hidden = true;
		return;
	}
	const reqId = ++liveTensorRequestSeq;
	const nodeId = mesh.userData.nodeId;
	const tokenPos = Number.isFinite(liveBridge.selectedTokenPos) ? liveBridge.selectedTokenPos : 0;
	const isOutputNode = /final\.|output\.|lm_head|logits|softcap|argmax/i.test(nodeId)
		|| (mesh?.userData?.explanation?.subtitle || '').includes('Output Head');

	inspectorLiveWrap.hidden = false;
	if (inspectorLiveMeta) inspectorLiveMeta.textContent = `tok #${tokenPos}`;
	inspectorLiveContent.replaceChildren();

	if (!liveBridge.supportsTensor) {
		if (isOutputNode && liveBridge.finalTopProbs.length) {
			renderInspectorLiveTensor({
				node_id: nodeId,
				token_pos: tokenPos,
				top_tokens: liveBridge.finalTopProbs,
			});
		} else {
			const note = document.createElement('p');
			note.className = 'llm-live-note';
			note.textContent = liveBridge.finalTopProbs.length
				? 'Connected to llama-server · Inspect an Output Head / LM Head block to view Top-20 next-token probabilities (per-layer tensors require llama-viz-bridge).'
				: 'Connected to llama-server · Click Run live to stream real tokens & Top-20 next-token probabilities.';
			inspectorLiveContent.append(note);
		}
		return;
	}

	const loadingNote = document.createElement('p');
	loadingNote.className = 'llm-live-note';
	loadingNote.textContent = 'Fetching live tensor stats…';
	inspectorLiveContent.append(loadingNote);

	try {
		const data = await fetchBridgeTensor(liveBridge.url, nodeId, tokenPos);
		if (reqId !== liveTensorRequestSeq || !liveBridge.connected) return;
		if (!data) {
			inspectorLiveContent.replaceChildren();
			if (isOutputNode && liveBridge.finalTopProbs.length) {
				renderInspectorLiveTensor({
					node_id: nodeId,
					token_pos: tokenPos,
					top_tokens: liveBridge.finalTopProbs,
				});
			} else {
				const note = document.createElement('p');
				note.className = 'llm-live-note';
				note.textContent = 'Per-layer tensor stats are not exposed by this server.';
				inspectorLiveContent.append(note);
			}
			return;
		}
		renderInspectorLiveTensor(data);
	} catch (err) {
		if (reqId !== liveTensorRequestSeq || !liveBridge.connected) return;
		inspectorLiveContent.replaceChildren();
		const note = document.createElement('p');
		note.className = 'llm-live-note is-error';
		note.textContent = err?.message || 'Live tensor unavailable (run inference first).';
		inspectorLiveContent.append(note);
	}
}

function openInspectorForMesh(mesh) {
	if (!mesh || !inspector) return;
	clearInspectedHighlight();
	inspectedMesh = mesh;
	highlightInspectedConnections(mesh);
	if (tokenJourneyEl && mesh.userData.nodeId) {
		highlightJourneyNode(tokenJourneyEl, mesh.userData.nodeId);
	}

	const exp = mesh.userData.explanation;
	if (!exp) return;

	inspectorTitle.textContent = exp.title;
	inspectorSubtitle.textContent = exp.subtitle;
	renderLatex(inspectorFormula, exp.latex, true);

	inspectorSymbols.replaceChildren();
	for (const item of exp.symbols || []) {
		const li = document.createElement('li');
		const symSpan = document.createElement('span');
		symSpan.className = 'llm-sym-key';
		renderLatex(symSpan, item.sym, false);
		const meanSpan = document.createElement('span');
		meanSpan.textContent = item.meaning;
		li.append(symSpan, meanSpan);
		inspectorSymbols.append(li);
	}

	inspectorIntuition.textContent = exp.intuition || exp.shortSummary || '';

	if (liveBridge.connected) {
		loadInspectorLiveTensor(mesh);
	} else if (inspectorLiveWrap) {
		inspectorLiveWrap.hidden = true;
	}

	inspectorShapes.replaceChildren();
	inspectorShapesWrap.hidden = !(exp.shapeRows && exp.shapeRows.length);
	for (const row of exp.shapeRows || []) {
		const div = document.createElement('div');
		div.className = 'llm-shape-row';
		const left = document.createElement('span');
		left.className = 'llm-shape-name';
		const role = document.createElement('span');
		role.className = 'llm-shape-role';
		role.textContent = row.role;
		left.append(role, document.createTextNode(row.name));
		const dims = document.createElement('span');
		dims.className = 'llm-shape-dims';
		dims.textContent = row.shape;
		div.append(left, dims);
		inspectorShapes.append(div);
	}

	inspectorLinks.replaceChildren();
	const hasLinks = (exp.upstream && exp.upstream.length) || (exp.downstream && exp.downstream.length);
	inspectorLinksWrap.hidden = !hasLinks;
	for (const up of exp.upstream || []) {
		const btn = document.createElement('button');
		btn.type = 'button';
		btn.className = 'llm-conn-chip';
		btn.textContent = `← ${up.label}`;
		btn.title = `Jump to upstream block: ${up.label}`;
		btn.addEventListener('click', () => jumpToNodeId(up.id));
		inspectorLinks.append(btn);
	}
	for (const dn of exp.downstream || []) {
		const btn = document.createElement('button');
		btn.type = 'button';
		btn.className = 'llm-conn-chip';
		btn.textContent = `${dn.label} →`;
		btn.title = `Jump to downstream block: ${dn.label}`;
		btn.addEventListener('click', () => jumpToNodeId(dn.id));
		inspectorLinks.append(btn);
	}

	inspector.hidden = false;
	hideTooltip();
}

function findMeshForNodeId(nodeId) {
	if (!nodeId) return null;
	const item = flowNodeItems.get(nodeId);
	if (item && item.mesh) return item.mesh;
	const mainMesh = blockMeshes.find((m) => m.userData.nodeId === nodeId && !m.userData.isWeight);
	if (mainMesh) return mainMesh;
	return blockMeshes.find((m) => m.userData.nodeId === nodeId) || null;
}

function focusCameraOnMesh(mesh) {
	if (!mesh) return;
	const targetPos = new THREE.Vector3();
	mesh.getWorldPosition(targetPos);
	const offset = camera.position.clone().sub(controls.target);
	const currentDist = offset.length();
	if (currentDist > 0.001) {
		const maxFocusDist = Math.max(initialDistance * 0.52, 46);
		if (currentDist > maxFocusDist) {
			offset.setLength(maxFocusDist);
		}
	}
	cameraFocusAnim = {
		startTarget: controls.target.clone(),
		endTarget: targetPos,
		startPos: camera.position.clone(),
		endPos: targetPos.clone().add(offset),
		startTime: performance.now(),
		duration: 360,
	};
	hasInteracted = true;
}

function jumpToNodeId(nodeId) {
	const mesh = findMeshForNodeId(nodeId);
	if (mesh) {
		focusCameraOnMesh(mesh);
		openInspectorForMesh(mesh);
	}
}

function closeInspector() {
	clearInspectedHighlight();
	inspectedMesh = null;
	if (inspectorLiveWrap) inspectorLiveWrap.hidden = true;
	if (inspector) inspector.hidden = true;
	if (!flowRunning && !flowPaused && tokenJourneyEl) {
		clearJourneyHighlight(tokenJourneyEl);
	}
}

if (inspectorClose) {
	inspectorClose.addEventListener('click', closeInspector);
}

/* --- Raycasting & Pointer Interaction ---------------------------- */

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
	renderer.domElement.style.cursor = mesh ? 'pointer' : 'grab';
	if (mesh) {
		setHovered(mesh);
		showTooltip(mesh, event);
	} else {
		hideTooltip();
	}
});

renderer.domElement.addEventListener('pointerleave', (event) => {
	if (event.pointerType === 'mouse') hideTooltip();
});

renderer.domElement.addEventListener('pointerdown', (event) => {
	pointerDown = { x: event.clientX, y: event.clientY };
	hasInteracted = true;
});

renderer.domElement.addEventListener('pointerup', (event) => {
	if (!pointerDown) return;
	const travelled = Math.hypot(event.clientX - pointerDown.x, event.clientY - pointerDown.y);
	pointerDown = null;
	if (travelled > 5) return;
	const mesh = pick(event);
	if (mesh) {
		openInspectorForMesh(mesh);
	} else {
		closeInspector();
	}
});

controls.addEventListener('start', () => {
	cameraFocusAnim = null;
	isDragging = true;
	hasInteracted = true;
	hideTooltip();
});

controls.addEventListener('end', () => {
	isDragging = false;
});

/* --- Panel, Trace, Cache, Verification & Modals ------------------ */

function setPanelStatus(message, isError = false) {
	if (!panelStatus) return;
	panelStatus.textContent = message;
	panelStatus.classList.toggle('is-error', isError);
}

function setSelectedPreset(activeButton) {
	for (const btn of presetButtons) {
		btn.classList.toggle('is-selected', btn === activeButton);
	}
}

function renderTraceBox(entries) {
	if (!traceList) return;
	traceList.replaceChildren();
	if (!entries || !entries.length) {
		const li = document.createElement('li');
		li.className = 'llm-trace-item is-idle';
		li.innerHTML = 'Enter a Hugging Face URL to run <code>generate_from_hf.py</code> in-browser (Pyodide). Only metadata (<code>config.json</code>) is read — never weights.';
		traceList.append(li);
		return;
	}
	for (const entry of entries) {
		const li = document.createElement('li');
		li.className = `llm-trace-item is-${entry.status || 'done'}`;
		const title = document.createElement('strong');
		title.textContent = `[${entry.step}] ${entry.title}`;
		const sub = document.createElement('span');
		sub.className = 'llm-trace-sub';
		sub.textContent = entry.detail || '';
		li.append(title, sub);
		traceList.append(li);
	}
	traceList.scrollTop = traceList.scrollHeight;
}

function renderTraceDetailModal() {
	if (!traceDetailList) return;
	traceDetailList.replaceChildren();
	if (!currentTrace || !currentTrace.length) {
		const p = document.createElement('p');
		p.className = 'llm-modal-hint';
		p.textContent = 'No Hugging Face pipeline trace yet. Enter a Hugging Face URL in the left panel to run generate_from_hf.py via Pyodide and inspect every config field read.';
		traceDetailList.append(p);
		return;
	}
	for (const entry of currentTrace) {
		const card = document.createElement('div');
		card.className = 'llm-trace-card';
		const head = document.createElement('div');
		head.className = 'llm-trace-card-head';
		const pill = document.createElement('span');
		pill.className = `llm-trace-pill${entry.status === 'warning' ? ' is-warning' : ''}`;
		pill.textContent = entry.step;
		const title = document.createElement('span');
		title.className = 'llm-trace-card-title';
		title.textContent = entry.title;
		head.append(pill, title);
		card.append(head);

		if (entry.detail) {
			const detail = document.createElement('p');
			detail.className = 'llm-trace-card-detail';
			detail.textContent = entry.detail;
			card.append(detail);
		}
		if (entry.fields && typeof entry.fields === 'object') {
			const kv = document.createElement('div');
			kv.className = 'llm-trace-kv';
			for (const [k, v] of Object.entries(entry.fields)) {
				const row = document.createElement('div');
				const label = document.createElement('span');
				label.textContent = `${k}: `;
				row.append(label, document.createTextNode(Array.isArray(v) ? v.join(', ') : String(v)));
				kv.append(row);
			}
			card.append(kv);
		}
		traceDetailList.append(card);
	}
}

function hasAutoMapWarning() {
	return Boolean(currentAutoMapWarning && currentAutoMapWarning.has_auto_map !== false);
}

function updateVerificationBadge(report) {
	if (!verifyBadge || !verifyText || !report) return;
	const passed = report.checks.filter((c) => c.ok).length;
	const total = report.checks.length;
	const autoMap = hasAutoMapWarning();
	verifyBadge.classList.toggle('is-error', !report.ok);
	verifyBadge.classList.toggle('has-warning', report.ok && autoMap);
	if (!report.ok) {
		verifyText.textContent = `Audit: ${report.errors.length} issue(s) (${passed}/${total} passed)`;
	} else if (autoMap) {
		verifyText.textContent = `${passed}/${total} passed · custom auto_map`;
	} else if (liveBridge.connected) {
		verifyText.textContent = `Verified · ${passed}/${total} checks passed · live ${liveBridge.modeTag}`;
	} else {
		verifyText.textContent = `Verified · ${passed}/${total} checks passed`;
	}
}

function openVerifyModal() {
	if (!verifyModal || !currentVerification) return;
	const rep = currentVerification;
	const passed = rep.checks.filter((c) => c.ok).length;
	verifySummary.classList.toggle('is-error', !rep.ok);
	verifySummary.replaceChildren();

	const summaryLine = document.createElement('div');
	if (rep.ok) {
		const liveSourceLabel = liveBridge.modeTag === 'llama-server'
			? 'llama-server'
			: (liveBridge.modeTag === 'ggml_cgraph' ? 'llama.cpp ggml_cgraph' : 'mock replay');
		const liveNote = liveBridge.connected
			? ` Live llama.cpp: ${liveSourceLabel} (${liveBridge.url}).`
			: '';
		summaryLine.textContent = `All ${passed}/${rep.checks.length} architecture & data-flow verification checks passed (${rep.nodes} ops, ${rep.edges} edges, ${rep.external_inputs} external input(s)).${liveNote}`;
	} else {
		summaryLine.textContent = `${rep.errors.length} verification error(s) found across ${rep.checks.length} checks.`;
	}
	verifySummary.append(summaryLine);

	if (hasAutoMapWarning()) {
		const warn = currentAutoMapWarning;
		const banner = document.createElement('div');
		banner.className = 'llm-automap-banner';
		const head = document.createElement('div');
		head.className = 'llm-automap-banner-head';
		head.textContent = '⚠ Custom auto_map (trust_remote_code) model code';
		const body = document.createElement('div');
		body.textContent = warn.message || 'This Hugging Face repo defines custom modeling_*.py code via auto_map. Forward-pass ops beyond config.json / checkpoint keys may be simplified.';
		banner.append(head, body);
		const metaBits = [];
		if (warn.model_type) metaBits.push(`model_type: ${warn.model_type}`);
		if (typeof warn.checkpoint_verified === 'boolean') {
			metaBits.push(`checkpoint keys: ${warn.checkpoint_verified ? 'verified' : 'not found'}`);
		}
		if (metaBits.length) {
			const meta = document.createElement('span');
			meta.className = 'llm-automap-banner-meta';
			meta.textContent = metaBits.join(' · ');
			banner.append(meta);
		}
		verifySummary.append(banner);
	}

	verifyChecksEl.replaceChildren();
	for (const check of rep.checks) {
		const card = document.createElement('div');
		card.className = 'llm-verify-card';
		const head = document.createElement('div');
		head.className = 'llm-verify-card-head';
		const title = document.createElement('span');
		title.className = 'llm-verify-card-title';
		title.textContent = check.title;
		const pill = document.createElement('span');
		pill.className = `llm-verify-pill ${check.ok ? 'is-ok' : 'is-err'}`;
		pill.textContent = check.ok ? 'PASS' : 'FAIL';
		head.append(title, pill);
		const detail = document.createElement('p');
		detail.className = 'llm-verify-card-detail';
		detail.textContent = check.detail;
		card.append(head, detail);

		if (check.errors && check.errors.length) {
			const ul = document.createElement('ul');
			ul.className = 'llm-verify-err-list';
			for (const err of check.errors.slice(0, 12)) {
				const li = document.createElement('li');
				li.textContent = err;
				ul.append(li);
			}
			card.append(ul);
		}
		verifyChecksEl.append(card);
	}
	verifyModal.hidden = false;
}

function openJsonModal(tab = 'json') {
	if (!jsonModal) return;
	if (skeletonInput && currentSkeletonText) {
		skeletonInput.value = currentSkeletonText;
		skeletonInput.scrollTop = 0;
	}
	renderTraceDetailModal();
	switchJsonModalTab(tab);
	jsonModal.hidden = false;
}

function switchJsonModalTab(tab) {
	const isJson = tab === 'json';
	tabJsonBtn?.classList.toggle('is-active', isJson);
	tabTraceBtn?.classList.toggle('is-active', !isJson);
	tabJsonBtn?.setAttribute('aria-selected', String(isJson));
	tabTraceBtn?.setAttribute('aria-selected', String(!isJson));
	if (paneJson) paneJson.hidden = !isJson;
	if (paneTrace) paneTrace.hidden = isJson;
}

function downloadCurrentSkeleton() {
	if (!currentSkeleton) return;
	const id = (currentSkeleton.model && (currentSkeleton.model.id || currentSkeleton.model.name)) || 'skeleton';
	const filename = `${String(id).replace(/[^a-zA-Z0-9._-]+/g, '-')}.skeleton.json`;
	const blob = new Blob([currentSkeletonText || JSON.stringify(currentSkeleton, null, 2)], { type: 'application/json' });
	const url = URL.createObjectURL(blob);
	const a = document.createElement('a');
	a.href = url;
	a.download = filename;
	document.body.appendChild(a);
	a.click();
	a.remove();
	URL.revokeObjectURL(url);
}

function refreshCacheUI() {
	if (!cacheSection || !cacheList) return;
	const items = listCachedSkeletons();
	cacheSection.hidden = items.length === 0;
	cacheList.replaceChildren();
	for (const entry of items) {
		const li = document.createElement('li');
		li.className = 'llm-cache-row';
		const loadBtn = document.createElement('button');
		loadBtn.type = 'button';
		loadBtn.className = 'llm-cache-load';
		const nameSpan = document.createElement('span');
		nameSpan.className = 'llm-cache-name';
		nameSpan.textContent = entry.repoId;
		const metaSpan = document.createElement('span');
		metaSpan.className = 'llm-cache-meta';
		metaSpan.textContent = `${entry.nodes} ops`;
		loadBtn.append(nameSpan, metaSpan);
		loadBtn.addEventListener('click', () => {
			if (liveBridge.connected) disconnectLiveBridge(true);
			setSelectedPreset(null);
			if (hfUrlInput) hfUrlInput.value = entry.repoId;
			currentTrace = entry.trace || [];
			currentVerification = entry.verification || null;
			currentAutoMapWarning = entry.autoMapWarning || entry.skeleton?.model?.auto_map_warning || null;
			currentSkeletonText = JSON.stringify(entry.skeleton, null, 2);
			renderTraceBox([
				{ step: 'Cache', status: 'done', title: `Loaded ${entry.repoId} from browser cache`, detail: `${entry.nodes} ops · ${entry.edges} edges (cached locally)` },
				...currentTrace.map((t) => ({ ...t, status: t.status || 'done' })),
			]);
			renderSkeleton(entry.skeleton);
		});

		const delBtn = document.createElement('button');
		delBtn.type = 'button';
		delBtn.className = 'llm-cache-del';
		delBtn.title = `Remove ${entry.repoId} from cache`;
		delBtn.textContent = '×';
		delBtn.addEventListener('click', () => {
			deleteCachedSkeleton(entry.repoId);
			refreshCacheUI();
		});
		li.append(loadBtn, delBtn);
		cacheList.append(li);
	}
}

/* --- Skeleton Loading & HF Generation ---------------------------- */

function validateSkeletonShape(skeleton) {
	if (!skeleton || typeof skeleton !== 'object') throw new Error('Skeleton must be a JSON object.');
	if (!skeleton.graph || !Array.isArray(skeleton.graph.nodes)) throw new Error('Skeleton is missing graph.nodes.');
	if (!skeleton.tensors || typeof skeleton.tensors !== 'object') throw new Error('Skeleton is missing tensors.');
	return skeleton;
}

async function fetchSkeletonData(url) {
	const response = await fetch(url, { cache: 'no-store' });
	if (!response.ok) throw new Error(`Could not load ${url} (${response.status}).`);
	const text = await response.text();
	return { text, data: validateSkeletonShape(JSON.parse(text)) };
}

async function loadSampleSkeleton(url, label, activeBtn = null) {
	if (liveBridge.connected) disconnectLiveBridge(true);
	setPanelStatus(`Loading ${label} skeleton…`);
	const { text, data } = await fetchSkeletonData(url);
	setSelectedPreset(activeBtn);
	currentSkeletonText = text;
	currentVerification = null;
	currentAutoMapWarning = null;
	currentTrace = [
		{
			step: 'Sample',
			status: 'done',
			title: `Loaded built-in ${label} skeleton`,
			detail: `Source: ${url} (${data.graph.nodes.length} ops, ${data.graph.edges.length} edges).`,
			fields: {
				url,
				model: data.model?.name || label,
				architecture: data.model?.architecture || '—',
				layers: data.model?.config?.num_hidden_layers || data.model?.config?.n_layer || '—',
			},
		},
	];
	renderTraceBox(currentTrace);
	renderSkeleton(data);
}

async function loadCustomSkeletonSource(source) {
	const text = String(source || '').trim();
	if (!text) throw new Error('Paste a skeleton JSON object or URL first.');
	setPanelStatus('Loading custom skeleton…');
	let skeleton;
	let raw = text;
	if (text.startsWith('{')) {
		skeleton = validateSkeletonShape(JSON.parse(text));
	} else {
		const loaded = await fetchSkeletonData(text);
		skeleton = loaded.data;
		raw = loaded.text;
	}
	if (liveBridge.connected) disconnectLiveBridge(true);
	setSelectedPreset(null);
	currentSkeletonText = raw;
	currentVerification = null;
	currentAutoMapWarning = skeleton?.model?.auto_map_warning || null;
	currentTrace = [
		{
			step: 'Custom',
			status: 'done',
			title: 'Loaded custom skeleton JSON',
			detail: `${skeleton.model?.name || 'Custom model'} (${skeleton.graph.nodes.length} ops, ${skeleton.graph.edges.length} edges).`,
		},
	];
	renderTraceBox(currentTrace);
	renderSkeleton(skeleton);
}

async function runHfGeneration(rawUrl) {
	const trimmed = String(rawUrl || '').trim();
	if (!trimmed) {
		setPanelStatus('Enter a Hugging Face model URL or org/model first.', true);
		return;
	}
	// Check browser cache first for instant load (user can clear cache to regenerate)
	const liveSteps = [];
	const pushStep = (entry) => {
		const idx = liveSteps.findIndex((s) => s.step === entry.step && s.status === 'running');
		if (idx >= 0) liveSteps[idx] = entry;
		else liveSteps.push(entry);
		renderTraceBox(liveSteps);
	};

	if (hfGenerateButton) {
		hfGenerateButton.disabled = true;
		hfGenerateButton.textContent = 'Generating…';
	}
	setPanelStatus('Fetching Hugging Face metadata & running Python generator…');
	try {
		const result = await generateFromHuggingFace(trimmed, pushStep);
		if (liveBridge.connected) disconnectLiveBridge(true);
		currentTrace = (result.trace || []).map((t) => ({ ...t, status: t.status || 'done' }));
		currentVerification = result.verification;
		currentAutoMapWarning = result.autoMapWarning || result.auto_map_warning || result.skeleton?.model?.auto_map_warning || null;
		currentSkeletonText = result.text;
		renderTraceBox(currentTrace);
		saveCachedSkeleton(result);
		refreshCacheUI();
		setSelectedPreset(null);
		renderSkeleton(result.skeleton);
	} catch (error) {
		console.error(error);
		const msg = error && error.message ? error.message : 'Could not generate skeleton from Hugging Face URL.';
		pushStep({ step: 'Error', status: 'error', title: 'Generation failed', detail: msg });
		currentTrace = [...liveSteps];
		setPanelStatus(msg, true);
	} finally {
		if (hfGenerateButton) {
			hfGenerateButton.disabled = false;
			hfGenerateButton.textContent = 'Generate';
		}
	}
}

/* --- Sidebar Tabs, Token Journey & Live llama.cpp Bridge --------- */

function switchSidebarTab(tab) {
	const isJourney = tab === 'journey';
	activeSidebarTab = isJourney ? 'journey' : 'controls';
	tabControlsBtn?.classList.toggle('is-active', !isJourney);
	tabJourneyBtn?.classList.toggle('is-active', isJourney);
	tabControlsBtn?.setAttribute('aria-selected', String(!isJourney));
	tabJourneyBtn?.setAttribute('aria-selected', String(isJourney));
	if (tabPanelControls) {
		tabPanelControls.hidden = isJourney;
		tabPanelControls.classList.toggle('is-active', !isJourney);
	}
	if (tabPanelJourney) {
		tabPanelJourney.hidden = !isJourney;
		tabPanelJourney.classList.toggle('is-active', isJourney);
	}
	if (isJourney && panel?.classList.contains('is-collapsed')) {
		setPanelCollapsed(false);
	}
	if (isJourney && tokenJourneyEl) {
		if (flowRunning || flowPaused) {
			const activeIds = flowActiveItems.map((it) => it?.node?.id).filter(Boolean);
			const waitingIds = flowWaitingItems.map((it) => it?.node?.id).filter(Boolean);
			if (activeIds.length || waitingIds.length) {
				highlightJourneyNode(tokenJourneyEl, activeIds, waitingIds);
			}
		} else if (inspectedMesh?.userData?.nodeId) {
			highlightJourneyNode(tokenJourneyEl, inspectedMesh.userData.nodeId);
		}
	}
}

function handleSelectJourneyToken(pos) {
	if (!Number.isFinite(pos)) return;
	liveBridge.selectedTokenPos = pos;
	if (liveBridge.connected && inspectedMesh && !inspector?.hidden) {
		loadInspectorLiveTensor(inspectedMesh);
	}
}

function handleSelectJourneyNode(nodeId) {
	const mesh = findMeshForNodeId(nodeId);
	if (!mesh) return;
	focusCameraOnMesh(mesh);
	openInspectorForMesh(mesh);
}

function renderCurrentTokenJourney(skeleton) {
	if (!tokenJourneyEl || !skeleton) return;
	const meta = renderTokenJourney(tokenJourneyEl, skeleton, {
		tokens: liveBridge.connected && liveBridge.tokens ? liveBridge.tokens : undefined,
		selectedTokenPos: liveBridge.connected && Number.isFinite(liveBridge.selectedTokenPos)
			? liveBridge.selectedTokenPos
			: undefined,
		liveNodeStats: liveBridge.connected ? liveBridge.liveNodeStats : undefined,
		logitLensByLayer: liveBridge.connected ? liveBridge.logitLensByLayer : undefined,
		onSelectToken: handleSelectJourneyToken,
		onSelectNode: handleSelectJourneyNode,
	});
	if (journeyCountEl) {
		const count = Number.isFinite(meta?.stepCount)
			? meta.stepCount
			: (tokenJourneyEl.querySelectorAll('.llm-tj-step').length || (skeleton.graph && skeleton.graph.nodes ? skeleton.graph.nodes.length : 0));
		journeyCountEl.textContent = String(count);
	}
}

function setLlamaOutput(message, isError = false) {
	if (!llamaOutputEl) return;
	llamaOutputEl.textContent = message;
	llamaOutputEl.classList.toggle('is-error', isError);
}

function updateLlamaStatusText() {
	if (!llamaStatusTextEl || !liveBridge.connected) return;
	const modelName = liveBridge.health?.model_name || currentSkeleton?.model?.name || 'model';
	let text = `Connected · ${modelName} (${liveBridge.modeTag})`;
	if (liveBridge.lastGenerated) {
		const { token, prob } = liveBridge.lastGenerated;
		const pct = Number.isFinite(prob) ? ` (${Math.round(prob * 100)}%)` : '';
		text += ` · Next: "${token}"${pct}`;
	}
	llamaStatusTextEl.textContent = text;
}

function disconnectLiveBridge(silent = false) {
	if (liveBridge.abortController) {
		try {
			liveBridge.abortController.abort();
		} catch {
			// ignore abort errors
		}
		liveBridge.abortController = null;
	}
	liveBridge.connected = false;
	liveBridge.url = '';
	liveBridge.health = null;
	liveBridge.modeTag = '';
	liveBridge.supportsGraph = false;
	liveBridge.supportsTensor = false;
	liveBridge.tokens = null;
	liveBridge.selectedTokenPos = null;
	liveBridge.liveNodeStats = new Map();
	liveBridge.logitLensByLayer = new Map();
	liveBridge.finalTopProbs = [];
	liveBridge.running = false;
	liveBridge.lastGenerated = null;

	if (llamaStatusEl) llamaStatusEl.hidden = true;
	if (llamaInferBox) llamaInferBox.hidden = true;
	if (inspectorLiveWrap) inspectorLiveWrap.hidden = true;
	if (llamaConnectBtn) {
		llamaConnectBtn.disabled = false;
		llamaConnectBtn.textContent = 'Connect';
		llamaConnectBtn.classList.remove('llm-panel-button--disconnect');
	}
	if (llamaRunBtn) {
		llamaRunBtn.disabled = false;
		llamaRunBtn.textContent = 'Run live';
	}
	if (!silent) {
		if (currentSkeleton) renderCurrentTokenJourney(currentSkeleton);
		if (currentVerification) updateVerificationBadge(currentVerification);
		setPanelStatus('Disconnected from live llama.cpp.');
	}
}

function skeletonMatchesHint(skeleton, hint) {
	if (!skeleton || !hint) return false;
	const arch = String(hint.architecture || '').toLowerCase();
	const modelId = String(skeleton.model?.id || '').toLowerCase();
	const modelName = String(skeleton.model?.name || '').toLowerCase();
	const modelArch = String(skeleton.model?.architecture || '').toLowerCase();
	if (arch && (modelId.includes(arch) || modelName.includes(arch) || modelArch.includes(arch))) {
		return true;
	}
	if (hint.presetUrl) {
		const activePreset = presetButtons.find((b) => b.classList.contains('is-selected'));
		if (activePreset && activePreset.getAttribute('data-preset-url') === hint.presetUrl) {
			return true;
		}
	}
	return false;
}

async function connectLiveBridge() {
	if (liveBridge.connected) {
		disconnectLiveBridge(false);
		return;
	}
	const rawUrl = llamaUrlInput?.value || 'http://127.0.0.1:8080';
	let baseUrl;
	try {
		baseUrl = normalizeBridgeUrl(rawUrl);
	} catch (err) {
		setPanelStatus(err?.message || 'Invalid llama.cpp server URL.', true);
		return;
	}
	if (llamaUrlInput) llamaUrlInput.value = baseUrl;

	if (llamaConnectBtn) {
		llamaConnectBtn.disabled = true;
		llamaConnectBtn.textContent = 'Connecting…';
	}
	setPanelStatus(`Connecting to llama.cpp at ${baseUrl}…`);
	try {
		const health = await checkBridgeHealth(baseUrl);
		const isPlainServer = health?.mode === 'llama-server';
		const supportsGraph = Boolean(health?.supportsGraph ?? !isPlainServer);
		const supportsTensor = Boolean(health?.supportsTensor ?? !isPlainServer);
		const modeTag = isPlainServer
			? 'llama-server'
			: ((health?.mode === 'bridge' || health?.mode === 'llama.cpp' || health?.source === 'ggml_cgraph') ? 'ggml_cgraph' : 'mock');

		let graph = null;
		let graphText = null;
		let matchedPresetBtn = null;
		let graphActionNote = '';

		if (health?.shouldReplaceGraph !== false && supportsGraph) {
			const fetched = await fetchBridgeGraph(baseUrl);
			if (fetched) {
				graph = validateSkeletonShape(fetched);
				graphText = JSON.stringify(graph, null, 2);
				graphActionNote = `Loaded live architecture graph from ${baseUrl}/graph (${graph.graph.nodes.length} ops, ${graph.graph.edges.length} edges).`;
			}
		} else {
			const hint = detectModelHintFromServer(health);
			if (hint?.presetUrl && !skeletonMatchesHint(currentSkeleton, hint)) {
				try {
					const loaded = await fetchSkeletonData(hint.presetUrl);
					graph = loaded.data;
					graphText = loaded.text;
					matchedPresetBtn = presetButtons.find((b) => b.getAttribute('data-preset-url') === hint.presetUrl) || null;
					graphActionNote = `Synced matching ${hint.architecture || hint.modelName || 'model'} architecture (${hint.presetUrl}) for live llama-server.`;
				} catch {
					// Preserve current diagram cleanly if preset fetch fails
				}
			}
			if (!graphActionNote) {
				graphActionNote = `Connected to llama-server (${health?.model_name || 'model'}) while preserving the active architecture diagram.`;
			}
		}

		liveBridge.connected = true;
		liveBridge.url = baseUrl;
		liveBridge.health = health;
		liveBridge.modeTag = modeTag;
		liveBridge.supportsGraph = supportsGraph;
		liveBridge.supportsTensor = supportsTensor;
		liveBridge.tokens = null;
		liveBridge.selectedTokenPos = null;
		liveBridge.liveNodeStats = new Map();
		liveBridge.logitLensByLayer = new Map();
		liveBridge.finalTopProbs = [];
		liveBridge.lastGenerated = null;

		if (llamaStatusEl) llamaStatusEl.hidden = false;
		if (llamaInferBox) llamaInferBox.hidden = false;
		updateLlamaStatusText();
		setLlamaOutput(
			isPlainServer
				? 'Ready — click Run live to stream tokens & Top-20 probabilities'
				: 'Ready — click Run live to stream activations & Logit Lens'
		);

		if (llamaConnectBtn) {
			llamaConnectBtn.disabled = false;
			llamaConnectBtn.textContent = 'Disconnect';
			llamaConnectBtn.classList.add('llm-panel-button--disconnect');
		}

		currentTrace = [
			{
				step: 'Live',
				status: 'done',
				title: `Connected to live ${modeTag}`,
				detail: graphActionNote,
				fields: {
					url: baseUrl,
					mode: health?.mode || modeTag,
					source: health?.source || modeTag,
					model: health?.model_name || graph?.model?.name || currentSkeleton?.model?.name || '—',
					layers: health?.n_layers ?? graph?.model?.config?.num_hidden_layers ?? currentSkeleton?.model?.config?.num_hidden_layers ?? '—',
					n_ctx: health?.n_ctx ?? '—',
				},
			},
		];
		renderTraceBox(currentTrace);

		if (graph) {
			setSelectedPreset(matchedPresetBtn);
			currentAutoMapWarning = null;
			currentVerification = null;
			currentSkeletonText = graphText;
			renderSkeleton(graph);
		} else {
			if (currentSkeleton) renderCurrentTokenJourney(currentSkeleton);
			if (currentVerification) updateVerificationBadge(currentVerification);
			if (inspectedMesh && !inspector?.hidden) {
				loadInspectorLiveTensor(inspectedMesh);
			}
		}
		setPanelStatus(`Connected to ${health?.model_name || graph?.model?.name || currentSkeleton?.model?.name || 'llama.cpp'} (${modeTag}).`);
	} catch (err) {
		console.error(err);
		disconnectLiveBridge(true);
		setPanelStatus(err?.message || `Could not connect to llama.cpp at ${baseUrl}.`, true);
	}
}

async function runLiveInference() {
	if (!liveBridge.connected) return;
	if (liveBridge.running && liveBridge.abortController) {
		liveBridge.abortController.abort();
		return;
	}
	const prompt = String(llamaPromptInput?.value || '').trim();
	if (!prompt) {
		setLlamaOutput('Enter a prompt first.', true);
		return;
	}

	liveBridge.liveNodeStats = new Map();
	liveBridge.logitLensByLayer = new Map();
	liveBridge.finalTopProbs = [];
	liveBridge.lastGenerated = null;
	updateLlamaStatusText();

	const controller = new AbortController();
	liveBridge.abortController = controller;
	liveBridge.running = true;
	if (llamaRunBtn) llamaRunBtn.textContent = 'Stop';
	setLlamaOutput('Streaming live forward pass…');
	setPanelStatus(`Running live inference on "${prompt}"…`);

	const syncJourney = () => {
		if (!tokenJourneyEl) return;
		updateJourneyLiveData(tokenJourneyEl, {
			tokens: liveBridge.tokens,
			selectedTokenPos: liveBridge.selectedTokenPos,
			liveNodeStats: liveBridge.liveNodeStats,
			logitLensByLayer: liveBridge.logitLensByLayer,
		});
	};

	try {
		const res = await streamBridgeInference(
			liveBridge.url,
			{ prompt, maxTokens: 1, logitLens: true, nProbs: 20, signal: controller.signal },
			{
				signal: controller.signal,
				onTokens(payload) {
					const toks = Array.isArray(payload) ? payload : (Array.isArray(payload?.tokens) ? payload.tokens : []);
					liveBridge.tokens = toks;
					if (toks.length) {
						const last = toks[toks.length - 1];
						liveBridge.selectedTokenPos = Number.isFinite(last?.pos) ? last.pos : (toks.length - 1);
					} else {
						liveBridge.selectedTokenPos = 0;
					}
					setLlamaOutput(`Tokenized into ${toks.length} token(s)…`);
					syncJourney();
				},
				onLayer(payload) {
					if (!payload || typeof payload !== 'object') return;
					if (payload.node_stats && typeof payload.node_stats === 'object') {
						for (const [nodeId, stats] of Object.entries(payload.node_stats)) {
							liveBridge.liveNodeStats.set(nodeId, stats);
						}
					}
					if (Number.isFinite(payload.layer)) {
						if (Array.isArray(payload.logit_lens) && payload.logit_lens.length) {
							liveBridge.logitLensByLayer.set(payload.layer, payload.logit_lens);
							const top = payload.logit_lens[0];
							if (top) {
								const pct = Number.isFinite(top.prob) ? ` (${Math.round(top.prob * 100)}%)` : '';
								setLlamaOutput(`Layer ${payload.layer + 1} · Logit Lens: "${top.token}"${pct}`);
							}
						} else {
							setLlamaOutput(`Streaming layer ${payload.layer + 1}…`);
						}
						highlightLayerMapTile(payload.layer);
					}
					syncJourney();
				},
				onGenerated(payload) {
					const topProbs = Array.isArray(payload?.top_probs) ? payload.top_probs : [];
					if (topProbs.length) {
						liveBridge.finalTopProbs = topProbs;
						liveBridge.logitLensByLayer.set('final', topProbs);
					}
					const tokText = payload?.token?.text ?? topProbs?.[0]?.token ?? '';
					const topProb = topProbs?.[0]?.prob;
					if (tokText !== '') {
						liveBridge.lastGenerated = { token: String(tokText), prob: topProb };
						updateLlamaStatusText();
						const pct = Number.isFinite(topProb) ? ` (${Math.round(topProb * 100)}%)` : '';
						setLlamaOutput(`Predicted next token: "${tokText}"${pct}`);
					}
				},
				onDone(payload) {
					liveBridge.running = false;
					liveBridge.abortController = null;
					if (llamaRunBtn) llamaRunBtn.textContent = 'Run live';
					if (!liveBridge.lastGenerated && payload?.generated_text) {
						setLlamaOutput(`Generated: "${payload.generated_text}"`);
					}
					syncJourney();
					if (inspectedMesh && !inspector?.hidden) {
						loadInspectorLiveTensor(inspectedMesh);
					}
					const doneSummary = liveBridge.liveNodeStats.size > 0
						? `Live pass complete (${liveBridge.liveNodeStats.size} node stats captured).`
						: `Live pass complete (${liveBridge.tokens?.length || 0} tokens, top-${liveBridge.finalTopProbs.length} next-token probs).`;
					setPanelStatus(doneSummary);
				},
				onError(err) {
					if (err && err.name === 'AbortError') return;
					setLlamaOutput(err?.message || 'Live stream error.', true);
					setPanelStatus(err?.message || 'Live inference stream error.', true);
				},
			}
		);
		if (res && res.aborted) {
			setLlamaOutput('Live inference stopped.');
		}
	} catch (err) {
		if (!(err && err.name === 'AbortError')) {
			console.error(err);
			setLlamaOutput(err?.message || 'Live inference failed.', true);
			setPanelStatus(err?.message || 'Live inference failed.', true);
		} else {
			setLlamaOutput('Live inference stopped.');
		}
	} finally {
		liveBridge.running = false;
		liveBridge.abortController = null;
		if (llamaRunBtn) llamaRunBtn.textContent = 'Run live';
	}
}

/* --- Event Wiring ------------------------------------------------ */

tabControlsBtn?.addEventListener('click', () => switchSidebarTab('controls'));
tabJourneyBtn?.addEventListener('click', () => switchSidebarTab('journey'));
llamaOpenJourneyBtn?.addEventListener('click', () => switchSidebarTab('journey'));

llamaConnectBtn?.addEventListener('click', connectLiveBridge);
llamaUrlInput?.addEventListener('keydown', (e) => {
	if (e.key === 'Enter') {
		e.preventDefault();
		if (!liveBridge.connected) connectLiveBridge();
	}
});
llamaRunBtn?.addEventListener('click', runLiveInference);
llamaPromptInput?.addEventListener('keydown', (e) => {
	if (e.key === 'Enter') {
		e.preventDefault();
		runLiveInference();
	}
});

function setPanelCollapsed(collapsed) {
	if (!panel || !panelToggle) return;
	panel.classList.toggle('is-collapsed', collapsed);
	panelToggle.setAttribute('aria-expanded', String(!collapsed));
	const label = collapsed ? 'Expand control panel' : 'Minimize control panel';
	panelToggle.setAttribute('aria-label', label);
	panelToggle.title = label;
	if (panelToggleIcon) panelToggleIcon.textContent = collapsed ? '›' : '‹';
	window.setTimeout(resize, 240);
}

panelToggle?.addEventListener('click', () => setPanelCollapsed(!panel.classList.contains('is-collapsed')));
if (window.matchMedia('(max-width: 800px)').matches) setPanelCollapsed(true);

resetButton?.addEventListener('click', resetView);

headToggleButton?.addEventListener('click', () => {
	expandAllHeads = !expandAllHeads;
	if (currentSkeleton) renderSkeleton(currentSkeleton);
});

scaleToggleButton?.addEventListener('click', () => {
	blockScaleMode = blockScaleMode === 'log' ? 'relative' : 'log';
	if (scaleToggleButton) {
		scaleToggleButton.textContent = blockScaleMode === 'relative' ? 'Scale: Relative' : 'Scale: Log';
		scaleToggleButton.setAttribute('aria-pressed', String(blockScaleMode === 'relative'));
	}
	if (currentSkeleton) renderSkeleton(currentSkeleton);
});

layerMapToggleButton?.addEventListener('click', () => {
	layerMapHidden = !layerMapHidden;
	syncLayerMapVisibility();
});

modelCardPinBtn?.addEventListener('click', (e) => {
	e.stopPropagation();
	modelCardPinned = !modelCardPinned;
	mountHeaderOverlays();
	if (!hasInteracted) configureCamera();
});

modelCardHideBtn?.addEventListener('click', (e) => {
	e.stopPropagation();
	modelCardHidden = true;
	mountHeaderOverlays();
	if (!hasInteracted) configureCamera();
});

modelCardToggleButton?.addEventListener('click', () => {
	modelCardHidden = false;
	mountHeaderOverlays();
	if (!hasInteracted) configureCamera();
});

modVisionBtn?.addEventListener('click', () => {
	activeModalities.vision = !activeModalities.vision;
	syncModalityControls();
	if (currentSkeleton) setupFlow(currentSkeleton, flowNodeItems);
});

modAudioBtn?.addEventListener('click', () => {
	activeModalities.audio = !activeModalities.audio;
	syncModalityControls();
	if (currentSkeleton) setupFlow(currentSkeleton, flowNodeItems);
});

openLlamaGuideBtn?.addEventListener('click', () => {
	if (llamaGuideModal) llamaGuideModal.hidden = false;
});
llamaGuideClose?.addEventListener('click', () => {
	if (llamaGuideModal) llamaGuideModal.hidden = true;
});
llamaGuideModal?.addEventListener('click', (e) => {
	if (e.target === llamaGuideModal) llamaGuideModal.hidden = true;
});

openMmGuideBtn?.addEventListener('click', () => {
	if (mmGuideModal) mmGuideModal.hidden = false;
});
mmGuideClose?.addEventListener('click', () => {
	if (mmGuideModal) mmGuideModal.hidden = true;
});
mmGuideModal?.addEventListener('click', (e) => {
	if (e.target === mmGuideModal) mmGuideModal.hidden = true;
});

branch3DButton?.addEventListener('click', () => {
	branchView3D = !branchView3D;
	if (branch3DButton) branch3DButton.textContent = branchView3D ? 'Flat layout' : '3D branches';
	if (currentSkeleton) renderSkeleton(currentSkeleton);
});

flowToggleButton?.addEventListener('click', () => {
	if (flowRunning) pauseFlow();
	else startFlow();
});

flowResetButton?.addEventListener('click', resetFlowVisuals);
flowSpeedInput?.addEventListener('input', updateFlowSpeed);

presetButtons.forEach((btn) => {
	btn.addEventListener('click', async () => {
		const url = btn.getAttribute('data-preset-url');
		const label = btn.getAttribute('data-preset-label') || btn.textContent.trim();
		if (!url) return;
		btn.disabled = true;
		try {
			await loadSampleSkeleton(url, label, btn);
		} catch (err) {
			setPanelStatus(err?.message || `Could not load ${label}.`, true);
		} finally {
			btn.disabled = false;
		}
	});
});

hfGenerateButton?.addEventListener('click', () => runHfGeneration(hfUrlInput?.value));
hfUrlInput?.addEventListener('keydown', (e) => {
	if (e.key === 'Enter') {
		e.preventDefault();
		runHfGeneration(hfUrlInput.value);
	}
});

document.querySelectorAll('[data-hf-example]').forEach((btn) => {
	btn.addEventListener('click', () => {
		const repo = btn.getAttribute('data-hf-example');
		if (hfUrlInput && repo) {
			hfUrlInput.value = `https://huggingface.co/${repo}`;
			runHfGeneration(hfUrlInput.value);
		}
	});
});

cacheClearBtn?.addEventListener('click', () => {
	clearCachedSkeletons();
	refreshCacheUI();
});

// JSON & Trace modal wiring
viewJsonBtn?.addEventListener('click', () => openJsonModal('json'));
openTraceModalBtn?.addEventListener('click', () => openJsonModal('trace'));
downloadJsonBtn?.addEventListener('click', downloadCurrentSkeleton);
modalDownloadBtn?.addEventListener('click', downloadCurrentSkeleton);
tabJsonBtn?.addEventListener('click', () => switchJsonModalTab('json'));
tabTraceBtn?.addEventListener('click', () => switchJsonModalTab('trace'));
jsonModalClose?.addEventListener('click', () => { if (jsonModal) jsonModal.hidden = true; });
jsonModal?.addEventListener('click', (e) => { if (e.target === jsonModal) jsonModal.hidden = true; });

copyJsonBtn?.addEventListener('click', async () => {
	try {
		await navigator.clipboard.writeText(skeletonInput?.value || currentSkeletonText || '');
		const old = copyJsonBtn.textContent;
		copyJsonBtn.textContent = 'Copied!';
		window.setTimeout(() => { copyJsonBtn.textContent = old; }, 1400);
	} catch {
		setPanelStatus('Could not copy to clipboard.', true);
	}
});

renderSkeletonButton?.addEventListener('click', async () => {
	renderSkeletonButton.disabled = true;
	try {
		await loadCustomSkeletonSource(skeletonInput?.value || '');
		if (jsonModal) jsonModal.hidden = true;
	} catch (err) {
		setPanelStatus(err?.message || 'Invalid skeleton JSON.', true);
	} finally {
		renderSkeletonButton.disabled = false;
	}
});

const triggerFileOpen = () => skeletonFileInput?.click();
openSkeletonButton?.addEventListener('click', triggerFileOpen);
modalOpenFileBtn?.addEventListener('click', triggerFileOpen);

skeletonFileInput?.addEventListener('change', async () => {
	const file = skeletonFileInput.files && skeletonFileInput.files[0];
	if (!file) return;
	try {
		const text = await file.text();
		await loadCustomSkeletonSource(text);
		if (jsonModal) jsonModal.hidden = true;
	} catch (err) {
		setPanelStatus(err?.message || 'Could not read skeleton file.', true);
	} finally {
		skeletonFileInput.value = '';
	}
});

// Verification modal wiring
verifyBadge?.addEventListener('click', openVerifyModal);
verifyModalClose?.addEventListener('click', () => { if (verifyModal) verifyModal.hidden = true; });
verifyModal?.addEventListener('click', (e) => { if (e.target === verifyModal) verifyModal.hidden = true; });

window.addEventListener('keydown', (e) => {
	if (e.key === 'Escape') {
		if (llamaGuideModal && !llamaGuideModal.hidden) llamaGuideModal.hidden = true;
		else if (mmGuideModal && !mmGuideModal.hidden) mmGuideModal.hidden = true;
		else if (jsonModal && !jsonModal.hidden) jsonModal.hidden = true;
		else if (verifyModal && !verifyModal.hidden) verifyModal.hidden = true;
		else closeInspector();
	}
});

/* --- Animation Loop ---------------------------------------------- */

function animate() {
	if (cameraFocusAnim) {
		const rawT = (performance.now() - cameraFocusAnim.startTime) / cameraFocusAnim.duration;
		const t = rawT >= 1 ? 1 : 1 - Math.pow(1 - Math.max(0, rawT), 3);
		controls.target.lerpVectors(cameraFocusAnim.startTarget, cameraFocusAnim.endTarget, t);
		camera.position.lerpVectors(cameraFocusAnim.startPos, cameraFocusAnim.endPos, t);
		if (rawT >= 1) cameraFocusAnim = null;
	}
	controls.update();
	updateFlowPulses(performance.now());
	const distance = camera.position.distanceTo(controls.target);
	const labelScale = THREE.MathUtils.clamp(initialDistance / distance, 0.55, 2.2);
	if (Math.abs(labelScale - currentLabelScale) > 0.01) {
		currentLabelScale = labelScale;
		stage.style.setProperty('--label-scale', labelScale.toFixed(3));
	}
	if (layerMapWorldObj && worldHeaderInner) {
		const mapScale = THREE.MathUtils.clamp(initialDistance / distance, 0.25, 2.4);
		if (Math.abs(mapScale - currentLayerMapScale) > 0.005) {
			currentLayerMapScale = mapScale;
			worldHeaderInner.style.setProperty('--layer-map-scale', mapScale.toFixed(3));
		}
	}
	renderer.render(scene, camera);
	labelRenderer.render(scene, camera);
}

/* --- Theme Management -------------------------------------------- */

function applyTheme(theme, rebuild = true) {
	currentTheme = theme === 'dark' ? 'dark' : 'light';
	const dark = currentTheme === 'dark';
	document.body.classList.toggle('llm-dark', dark);
	document.documentElement.style.colorScheme = dark ? 'dark' : 'light';
	syncLightingForTheme();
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
	} catch {
		// ignore storage errors
	}
	if (rebuild && currentSkeleton) renderSkeleton(currentSkeleton);
}

themeToggle?.addEventListener('click', () => applyTheme(currentTheme === 'dark' ? 'light' : 'dark'));

let savedTheme = 'dark';
try {
	const stored = localStorage.getItem('llm-theme');
	if (stored === 'light' || stored === 'dark') savedTheme = stored;
} catch {
	// ignore
}
applyTheme(savedTheme, false);

/* --- Startup ----------------------------------------------------- */

async function start() {
	window.addEventListener('resize', resize);
	if (typeof ResizeObserver !== 'undefined') {
		new ResizeObserver(resize).observe(stage);
	}
	refreshCacheUI();
	updateFlowSpeed();
	renderer.setAnimationLoop(animate);
	try {
		await loadSampleSkeleton(NANO_SKELETON_URL, 'nano-gpt', nanoSampleButton);
		loading.classList.add('is-hidden');
	} catch (error) {
		console.error(error);
		setPanelStatus(error?.message || 'Could not load the sample skeleton.', true);
		loading.textContent = `Could not load the sample skeleton: ${error?.message || error}`;
		loading.classList.add('is-error');
	}
}

start();
