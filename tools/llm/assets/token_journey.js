/* Token Journey ("Journey of a token") — Left Sidebar Timeline Module
 *
 * Exports:
 *   - renderTokenJourney(container, skeleton, options)
 *   - highlightJourneyNode(container, activeNodeIds, waitingNodeIds = [])
 *   - clearJourneyHighlight(container)
 *   - updateJourneyLiveData(container, { tokens, selectedTokenPos, liveNodeStats, logitLensByLayer })
 */

const ILLUSTRATIVE_TEXT_TOKENS = [
	{ text: 'The', id: 464 },
	{ text: 'model', id: 2746 },
	{ text: 'predicts', id: 20689 },
	{ text: 'the', id: 262 },
	{ text: 'next', id: 1306 },
	{ text: 'token', id: 11241 },
	{ text: 'from', id: 422 },
	{ text: 'rich', id: 5527 },
	{ text: 'context', id: 4732 },
	{ text: 'across', id: 1973 },
	{ text: 'many', id: 867 },
	{ text: 'layers', id: 7679 },
	{ text: 'of', id: 286 },
	{ text: 'learned', id: 4499 },
	{ text: 'weights', id: 12161 },
	{ text: 'today', id: 1909 },
];

const VALID_SECTIONS = new Set([
	'vision',
	'audio',
	'embedding',
	'attention',
	'ssm',
	'encoder',
	'mlp',
	'output',
]);

const containerStates = new WeakMap();

/* --- Helpers ------------------------------------------------------- */

function normalizeSection(section) {
	const key = String(section || 'attention').toLowerCase();
	return VALID_SECTIONS.has(key) ? key : 'attention';
}

function inferTokenKind(text) {
	const s = String(text || '').trim();
	if (/^\[?(IMG|IMAGE|VIS|PATCH)/i.test(s)) return 'vision';
	if (/^\[?(AUD|AUDIO|MEL|SPEC)/i.test(s)) return 'audio';
	return 'text';
}

function formatNumber(n) {
	if (typeof n !== 'number' || !Number.isFinite(n)) return String(n ?? '');
	if (Math.abs(n) >= 1000) return Math.round(n).toLocaleString('en-US');
	return String(n);
}

function formatFloat(n, digits = 2) {
	if (typeof n !== 'number' || !Number.isFinite(n)) return '—';
	return n.toFixed(digits);
}

function formatPercent(prob) {
	const p = typeof prob === 'number' && Number.isFinite(prob) ? prob * 100 : 0;
	if (p >= 10 || p === 0) return `${Math.round(p)}%`;
	if (p >= 1) return `${p.toFixed(1)}%`;
	return `${p.toFixed(2)}%`;
}

function formatTokenDisplay(text) {
	const raw = String(text ?? '');
	if (raw === '') return '∅';
	if (/^\s+$/.test(raw)) return '␠'.repeat(Math.min(raw.length, 3));
	return raw.replace(/\n/g, '↵').replace(/\t/g, '⇥');
}

function formatTokenQuoted(token) {
	if (!token) return '""';
	const disp = formatTokenDisplay(token.text).trim();
	if (token.kind === 'vision' || token.kind === 'audio') {
		return disp || (token.kind === 'vision' ? '[IMG]' : '[AUD]');
	}
	return `"${disp || formatTokenDisplay(token.text)}"`;
}

function lookupMapOrObj(source, key) {
	if (!source) return undefined;
	if (source instanceof Map) {
		if (source.has(key)) return source.get(key);
		if (typeof key === 'number' && source.has(String(key))) return source.get(String(key));
		if (typeof key === 'string' && /^-?\d+$/.test(key) && source.has(Number(key))) {
			return source.get(Number(key));
		}
		return undefined;
	}
	if (typeof source === 'object') {
		if (Object.prototype.hasOwnProperty.call(source, key)) return source[key];
		const strKey = String(key);
		if (Object.prototype.hasOwnProperty.call(source, strKey)) return source[strKey];
	}
	return undefined;
}

function hasAnyEntries(source) {
	if (!source) return false;
	if (source instanceof Map) return source.size > 0;
	if (typeof source === 'object') return Object.keys(source).length > 0;
	return false;
}

function getAllNumericLayerKeys(logitLensByLayer) {
	if (!logitLensByLayer) return [];
	const keys = [];
	if (logitLensByLayer instanceof Map) {
		for (const k of logitLensByLayer.keys()) {
			if (typeof k === 'string' && !/^-?\d+$/.test(k)) continue;
			const n = Number(k);
			if (Number.isFinite(n)) keys.push(n);
		}
	} else if (typeof logitLensByLayer === 'object') {
		for (const k of Object.keys(logitLensByLayer)) {
			if (!/^-?\d+$/.test(k)) continue;
			const n = Number(k);
			if (Number.isFinite(n)) keys.push(n);
		}
	}
	return keys.sort((a, b) => a - b);
}

function normalizeIdList(input) {
	if (!input) return [];
	if (typeof input === 'string') return input ? [input] : [];
	if (input instanceof Set || Array.isArray(input)) {
		const out = [];
		const seen = new Set();
		for (const item of input) {
			if (typeof item === 'string' && item && !seen.has(item)) {
				seen.add(item);
				out.push(item);
			}
		}
		return out;
	}
	return [];
}

function normalizePrediction(pred) {
	if (!pred || typeof pred !== 'object') return { token: '', prob: 0 };
	const token = String(pred.token ?? pred.content ?? pred.text ?? '');
	const rawProb = pred.prob ?? pred.probability ?? 0;
	const prob = typeof rawProb === 'number' && Number.isFinite(rawProb) ? rawProb : 0;
	return { token, prob };
}

/* --- Token Synthesis & Normalization ------------------------------- */

function normalizeProvidedTokens(rawTokens) {
	return rawTokens.map((item, idx) => {
		if (typeof item === 'string') {
			return { id: idx, text: item, pos: idx, kind: inferTokenKind(item) };
		}
		const text = String(item?.text ?? item?.token ?? '');
		const pos = Number.isFinite(Number(item?.pos)) ? Number(item.pos) : idx;
		const id = Number.isFinite(Number(item?.id)) ? Number(item.id) : idx;
		const kind = item?.kind || inferTokenKind(text);
		return { id, text, pos, kind };
	});
}

function synthesizeTokens(skeleton) {
	const nodes = Array.isArray(skeleton?.graph?.nodes) ? skeleton.graph.nodes : [];
	const rawSeqLen = Number(skeleton?.input?.sequence_length);
	const seqLen = Number.isFinite(rawSeqLen) && rawSeqLen > 0
		? Math.min(Math.max(Math.round(rawSeqLen), 1), 32)
		: 8;
	const inputIds = Array.isArray(skeleton?.input?.tokens) ? skeleton.input.tokens : [];
	const hasNonZeroIds = inputIds.some((v) => Number(v) > 0);

	const mergeNode = nodes.find((n) => n.op === 'modality_merge');
	const hasVision = nodes.some((n) => normalizeSection(n.section) === 'vision');
	const hasAudio = nodes.some((n) => normalizeSection(n.section) === 'audio');

	const tokens = [];
	let textIdx = 0;
	let imgIdx = 0;
	let audIdx = 0;

	const pushKind = (kind) => {
		const pos = tokens.length;
		if (kind === 'vision') {
			imgIdx += 1;
			tokens.push({ id: 100000 + imgIdx, text: `[IMG ${imgIdx}]`, pos, kind: 'vision' });
		} else if (kind === 'audio') {
			audIdx += 1;
			tokens.push({ id: 200000 + audIdx, text: `[AUD ${audIdx}]`, pos, kind: 'audio' });
		} else {
			const sample = ILLUSTRATIVE_TEXT_TOKENS[textIdx % ILLUSTRATIVE_TEXT_TOKENS.length];
			const id = hasNonZeroIds && Number.isFinite(Number(inputIds[textIdx]))
				? Number(inputIds[textIdx])
				: sample.id;
			textIdx += 1;
			tokens.push({ id, text: sample.text, pos, kind: 'text' });
		}
	};

	const modalities = mergeNode?.attrs?.modalities;
	const counts = mergeNode?.attrs?.token_counts;
	if (Array.isArray(modalities) && Array.isArray(counts) && modalities.length === counts.length) {
		for (let i = 0; i < modalities.length; i += 1) {
			const mod = String(modalities[i] || 'text').toLowerCase();
			const count = Math.min(Math.max(Number(counts[i]) || 0, 0), 32 - tokens.length);
			const kind = mod.includes('vis') || mod.includes('img')
				? 'vision'
				: mod.includes('aud')
					? 'audio'
					: 'text';
			for (let c = 0; c < count; c += 1) pushKind(kind);
		}
	} else {
		const visCount = hasVision ? Math.min(2, Math.max(1, Math.floor(seqLen / 4))) : 0;
		const audCount = hasAudio ? Math.min(2, Math.max(1, Math.floor(seqLen / 4))) : 0;
		const txtCount = Math.max(1, seqLen - visCount - audCount);
		for (let i = 0; i < visCount; i += 1) pushKind('vision');
		for (let i = 0; i < audCount; i += 1) pushKind('audio');
		for (let i = 0; i < txtCount; i += 1) pushKind('text');
	}

	if (tokens.length === 0) {
		for (let i = 0; i < seqLen; i += 1) pushKind('text');
	}
	return tokens;
}

function defaultSelectedPos(tokens) {
	if (!tokens || tokens.length === 0) return 0;
	for (let i = tokens.length - 1; i >= 0; i -= 1) {
		if (tokens[i].kind === 'text') return tokens[i].pos;
	}
	return tokens[tokens.length - 1].pos;
}

function findTokenByPos(tokens, pos) {
	if (!tokens || tokens.length === 0) return null;
	const exact = tokens.find((t) => t.pos === pos);
	if (exact) return exact;
	const clamped = Math.min(Math.max(0, Number(pos) || 0), tokens.length - 1);
	return tokens[clamped] || tokens[0];
}

/* --- Topological Sort, Stage Grouping & Parallel Branch Detection --- */

function nodePhaseRank(node) {
	const layer = Number.isFinite(Number(node.layer)) ? Number(node.layer) : -1;
	const sec = normalizeSection(node.section);
	if (layer < 0) {
		if (sec === 'vision') return 0;
		if (sec === 'audio') return 1;
		if (sec === 'embedding') return 2;
		if (sec === 'output') return 100000;
		return 3;
	}
	let sub = 1;
	if (sec === 'embedding') sub = 0;
	else if (sec === 'attention' || sec === 'ssm' || sec === 'encoder') sub = 1;
	else if (sec === 'mlp') sub = 2;
	else sub = 3;
	return 10 + layer * 10 + sub;
}

function topologicalOrderNodes(skeleton) {
	const nodes = Array.isArray(skeleton?.graph?.nodes) ? skeleton.graph.nodes : [];
	const edges = Array.isArray(skeleton?.graph?.edges) ? skeleton.graph.edges : [];
	if (nodes.length <= 1) return nodes.slice();

	const byId = new Map();
	const origIdx = new Map();
	const phase = new Map();
	const inDegree = new Map();
	const outgoing = new Map();

	nodes.forEach((n, idx) => {
		byId.set(n.id, n);
		origIdx.set(n.id, idx);
		phase.set(n.id, nodePhaseRank(n));
		inDegree.set(n.id, 0);
		outgoing.set(n.id, []);
	});

	for (const e of edges) {
		if (!e || !byId.has(e.from) || !byId.has(e.to) || e.from === e.to) continue;
		outgoing.get(e.from).push(e.to);
		inDegree.set(e.to, inDegree.get(e.to) + 1);
	}

	const compareIds = (a, b) => {
		const pa = phase.get(a);
		const pb = phase.get(b);
		if (pa !== pb) return pa - pb;
		return origIdx.get(a) - origIdx.get(b);
	};

	const ready = [];
	for (const n of nodes) {
		if (inDegree.get(n.id) === 0) ready.push(n.id);
	}
	ready.sort(compareIds);

	const ordered = [];
	const visited = new Set();

	while (ready.length > 0) {
		const id = ready.shift();
		if (visited.has(id)) continue;
		visited.add(id);
		ordered.push(byId.get(id));
		for (const nextId of outgoing.get(id)) {
			const nextDeg = inDegree.get(nextId) - 1;
			inDegree.set(nextId, nextDeg);
			if (nextDeg === 0) {
				let pos = ready.length;
				for (let i = 0; i < ready.length; i += 1) {
					if (compareIds(nextId, ready[i]) < 0) {
						pos = i;
						break;
					}
				}
				ready.splice(pos, 0, nextId);
			}
		}
	}

	if (ordered.length < nodes.length) {
		for (const n of nodes) {
			if (!visited.has(n.id)) ordered.push(n);
		}
	}
	return ordered;
}

function cleanLayerLabel(rawLabel, layerIdx) {
	if (!rawLabel) return '';
	const joined = String(rawLabel)
		.split(/\r?\n/)
		.map((s) => s.trim())
		.filter(Boolean)
		.join(' · ');
	const stripped = joined.replace(new RegExp(`^(?:L|Layer\\s*)${layerIdx + 1}\\s*[·:\\-–]?\\s*`, 'i'), '').trim();
	return stripped || joined;
}

function computeStageWaves(stageNodes, allEdges) {
	if (!stageNodes || stageNodes.length <= 1) {
		return stageNodes && stageNodes.length ? [stageNodes.slice()] : [];
	}

	const byId = new Map();
	const idxMap = new Map();
	const inDeg = new Map();
	const out = new Map();

	stageNodes.forEach((n, idx) => {
		byId.set(n.id, n);
		idxMap.set(n.id, idx);
		inDeg.set(n.id, 0);
		out.set(n.id, []);
	});

	for (const e of allEdges || []) {
		if (!e || e.from === e.to) continue;
		if (byId.has(e.from) && byId.has(e.to)) {
			out.get(e.from).push(e.to);
			inDeg.set(e.to, inDeg.get(e.to) + 1);
		}
	}

	const byOrigIdx = (a, b) => idxMap.get(a) - idxMap.get(b);
	let frontier = stageNodes.filter((n) => inDeg.get(n.id) === 0).map((n) => n.id).sort(byOrigIdx);
	const waves = [];
	const seen = new Set();

	while (frontier.length > 0) {
		const waveNodes = [];
		const next = [];
		for (const id of frontier) {
			if (seen.has(id)) continue;
			seen.add(id);
			waveNodes.push(byId.get(id));
			for (const toId of out.get(id)) {
				const d = inDeg.get(toId) - 1;
				inDeg.set(toId, d);
				if (d === 0) next.push(toId);
			}
		}
		if (waveNodes.length) waves.push(waveNodes);
		frontier = next.sort(byOrigIdx);
	}

	if (seen.size < stageNodes.length) {
		const leftover = stageNodes.filter((n) => !seen.has(n.id));
		if (leftover.length) waves.push(leftover);
	}
	return waves;
}

function shortBranchTag(node) {
	const op = String(node.op || '').toLowerCase();
	const raw = stripLayerPrefix(node.label);
	const low = `${raw} ${node.id || ''}`.toLowerCase();

	if (op === 'input') return 'Stream';
	if (op === 'embedding_lookup') return low.includes('pos') ? 'Pos' : 'Token';
	if (op === 'cache_read') {
		if (low.includes('k_read') || /\bk\b/.test(low)) return 'Shared K';
		if (low.includes('v_read') || /\bv\b/.test(low)) return 'Shared V';
		if (low.includes('index')) return 'Index KV';
		return 'Shared KV';
	}
	if (low.includes('shared_gate')) return 'Shared Gate';
	if (low.includes('shared_up') || low.includes('shared up')) return 'Shared Up';
	if (low.includes('shared_down')) return 'Shared Down';
	if (low.includes('shared')) return 'Shared';
	if (low.includes('router') || low.includes('moe_gate')) return 'Router';
	if (low.includes('latent_down')) return 'Latent';
	if (low.includes('decay')) return 'Decay';
	if (low.includes('beta')) return 'Beta';
	if (low.includes('gate_proj') || low.includes('gate projection') || /\bgate\b/.test(low) && op === 'linear') return 'Gate';
	if (low.includes('up_proj') || low.includes('up projection') || /\bup\b/.test(low) && op === 'linear') return 'Up';
	if (low.includes('z_slice') || low.includes('z gate')) return 'Z Gate';
	if (low.includes('xbc')) return 'X/B/C';
	if (low.includes('dt_slice') || low.includes('Δt')) return 'Δt';
	if (low.includes('x_slice')) return 'X';
	if (low.includes('b_slice')) return 'B';
	if (low.includes('c_slice')) return 'C';
	if (low.includes('wq_a') || low.includes('q_proj') || low.includes('q_slice') || low.includes('q projection') || low.includes('q slice')) return 'Q';
	if (low.includes('wkv_c')) return 'Comp KV';
	if (low.includes('wkv')) return 'KV';
	if (low.includes('k_proj') || low.includes('k_slice') || low.includes('k_read') || low.includes('k projection') || low.includes('k slice')) return 'K';
	if (low.includes('v_proj') || low.includes('v_slice') || low.includes('v_read') || low.includes('v projection') || low.includes('v slice')) return 'V';
	if (low.includes('compressed_read')) return 'Comp KV';
	if (low.includes('index')) return 'Index';
	if (op === 'input') return 'Stream';
	return raw.split(/\s+/).slice(0, 2).join(' ') || op;
}

function summarizeParallelPaths(waves) {
	const firstWave = waves[0] || [];
	const tags = [];
	const seen = new Set();
	for (const node of firstWave) {
		const tag = shortBranchTag(node);
		if (tag && !seen.has(tag)) {
			seen.add(tag);
			tags.push(tag);
		}
	}
	if (tags.length >= 2 && tags.length <= 5) {
		const joined = tags.join(' · ');
		if (joined.length <= 34) return joined;
	}
	return '';
}

function findConvergenceTarget(groupWaves, stageNodes, allEdges) {
	const groupIds = new Set();
	for (const w of groupWaves) {
		for (const n of w) groupIds.add(n.id);
	}
	if (groupIds.size < 2) return null;

	const stageById = new Map(stageNodes.map((n) => [n.id, n]));
	const stageIdx = new Map(stageNodes.map((n, i) => [n.id, i]));
	const outEdges = new Map();
	const inEdges = new Map();

	for (const e of allEdges || []) {
		if (!e || e.from === e.to) continue;
		if (!outEdges.has(e.from)) outEdges.set(e.from, []);
		outEdges.get(e.from).push(e.to);
		if (!inEdges.has(e.to)) inEdges.set(e.to, []);
		inEdges.get(e.to).push(e.from);
	}

	// Track which initial branch (from first wave) reaches each downstream node in this stage
	const firstWave = groupWaves[0] || [];
	const branchRoots = new Map();
	firstWave.forEach((n, i) => branchRoots.set(n.id, new Set([i])));

	// Propagate branch sets forward through stageNodes in topological order
	let maxGroupIdx = -1;
	for (const id of groupIds) {
		const idx = stageIdx.get(id);
		if (idx !== undefined && idx > maxGroupIdx) maxGroupIdx = idx;
	}

	for (const n of stageNodes) {
		const cur = branchRoots.get(n.id) || new Set();
		for (const src of inEdges.get(n.id) || []) {
			const srcSet = branchRoots.get(src);
			if (srcSet) {
				for (const b of srcSet) cur.add(b);
			}
		}
		if (cur.size > 0) branchRoots.set(n.id, cur);
	}

	// First node AFTER the parallel group inside this stage that merges >= 2 distinct branches
	for (const n of stageNodes) {
		if (groupIds.has(n.id)) continue;
		const idx = stageIdx.get(n.id) ?? -1;
		if (idx <= maxGroupIdx) continue;
		const branches = branchRoots.get(n.id);
		if (branches && branches.size >= 2) {
			return n;
		}
	}

	// Fallback: check direct multi-parent outside stage (e.g. modality_merge)
	const externalHits = new Map();
	for (const id of groupIds) {
		for (const toId of outEdges.get(id) || []) {
			if (groupIds.has(toId) || stageById.has(toId)) continue;
			externalHits.set(toId, (externalHits.get(toId) || 0) + 1);
		}
	}
	for (const [toId, cnt] of externalHits.entries()) {
		if (cnt >= 2) return { id: toId, op: '', label: toId, section: '' };
	}
	return null;
}

function buildStageSegments(stageNodes, allEdges) {
	const waves = computeStageWaves(stageNodes, allEdges);
	const orderedInStage = waves.flat();
	const segments = [];

	let i = 0;
	while (i < waves.length) {
		if (waves[i].length <= 1) {
			if (waves[i][0]) segments.push({ type: 'single', node: waves[i][0] });
			i += 1;
			continue;
		}

		// Coalesce consecutive parallel waves (length > 1) into one Parallel Branches group
		const groupWaves = [];
		while (i < waves.length && waves[i].length > 1) {
			groupWaves.push(waves[i]);
			i += 1;
		}
		const maxPaths = Math.max(...groupWaves.map((w) => w.length));
		const pathSummary = summarizeParallelPaths(groupWaves);
		const convergeNode = findConvergenceTarget(groupWaves, orderedInStage, allEdges);

		segments.push({
			type: 'parallel',
			waves: groupWaves,
			maxPaths,
			pathSummary,
			convergeTitle: convergeNode ? describeStepTitle(convergeNode) : '',
			convergeNodeId: convergeNode ? convergeNode.id : null,
		});
	}

	return { segments, orderedInStage };
}

function buildStages(skeleton, orderedNodes) {
	const layerLabels = skeleton?.model?.layer_labels || {};
	const allEdges = Array.isArray(skeleton?.graph?.edges) ? skeleton.graph.edges : [];
	const layerSections = new Map();
	for (const n of orderedNodes) {
		const layer = Number.isFinite(Number(n.layer)) ? Number(n.layer) : -1;
		if (layer < 0) continue;
		if (!layerSections.has(layer)) layerSections.set(layer, new Set());
		layerSections.get(layer).add(normalizeSection(n.section));
	}

	const mergeNode = orderedNodes.find((n) => n.op === 'modality_merge') || null;
	const hasVision = orderedNodes.some((n) => normalizeSection(n.section) === 'vision' && (Number(n.layer) < 0 || !Number.isFinite(Number(n.layer))));
	const hasAudio = orderedNodes.some((n) => normalizeSection(n.section) === 'audio' && (Number(n.layer) < 0 || !Number.isFinite(Number(n.layer))));
	const hasParallelPrefill = Boolean(mergeNode && (hasVision || hasAudio));

	const stageMap = new Map();
	const stages = [];

	const getOrCreateStage = (key, spec) => {
		if (!stageMap.has(key)) {
			const stage = { ...spec, key, nodes: [] };
			stageMap.set(key, stage);
			stages.push(stage);
		}
		return stageMap.get(key);
	};

	for (const node of orderedNodes) {
		const layer = Number.isFinite(Number(node.layer)) ? Number(node.layer) : -1;
		const sec = normalizeSection(node.section);

		if (layer < 0) {
			if (sec === 'vision') {
				getOrCreateStage('vision', {
					section: 'vision',
					layerIndex: -1,
					baseTitle: 'Vision Encoder',
					subtitle: hasParallelPrefill ? 'Parallel branch → Modality Merge' : 'Image patches → visual tokens',
					modalityTag: 'vision',
					isParallelPrefill: hasParallelPrefill,
					lensLayer: null,
				}).nodes.push(node);
			} else if (sec === 'audio') {
				getOrCreateStage('audio', {
					section: 'audio',
					layerIndex: -1,
					baseTitle: 'Audio Encoder',
					subtitle: hasParallelPrefill ? 'Parallel branch → Modality Merge' : 'Mel spectrogram → audio tokens',
					modalityTag: 'audio',
					isParallelPrefill: hasParallelPrefill,
					lensLayer: null,
				}).nodes.push(node);
			} else if (sec === 'output') {
				getOrCreateStage('output', {
					section: 'output',
					layerIndex: -1,
					baseTitle: 'Output Head',
					subtitle: 'Final norm & next-token logits',
					modalityTag: null,
					isParallelPrefill: false,
					lensLayer: 'final',
				}).nodes.push(node);
			} else {
				getOrCreateStage('embedding', {
					section: 'embedding',
					layerIndex: -1,
					baseTitle: 'Input & Embedding',
					subtitle: hasParallelPrefill ? 'Text embed + Modality Merge sync' : 'Token ID → dense residual vector',
					modalityTag: null,
					isParallelPrefill: hasParallelPrefill,
					lensLayer: null,
				}).nodes.push(node);
			}
			continue;
		}

		const hasMlpInLayer = layerSections.get(layer)?.has('mlp') || false;
		const rawLabel = layerLabels[String(layer)] || layerLabels[layer] || '';
		const niceLabel = cleanLayerLabel(rawLabel, layer);
		const displayLayerNum = layer + 1;

		if (sec === 'mlp') {
			const st = getOrCreateStage(`L${layer}:mlp`, {
				section: 'mlp',
				layerIndex: layer,
				baseTitle: 'MLP / MoE',
				subtitle: niceLabel ? `Layer ${displayLayerNum} · ${niceLabel}` : `Layer ${displayLayerNum}`,
				modalityTag: null,
				isParallelPrefill: false,
				lensLayer: layer,
			});
			st.nodes.push(node);
		} else if (sec === 'ssm') {
			const st = getOrCreateStage(`L${layer}:ssm`, {
				section: 'ssm',
				layerIndex: layer,
				baseTitle: 'SSM / Mixing',
				subtitle: niceLabel ? `Layer ${displayLayerNum} · ${niceLabel}` : `Layer ${displayLayerNum} · State-Space`,
				modalityTag: null,
				isParallelPrefill: false,
				lensLayer: hasMlpInLayer ? null : layer,
			});
			st.nodes.push(node);
		} else {
			const stageSec = sec === 'encoder' ? 'encoder' : 'attention';
			const st = getOrCreateStage(`L${layer}:attn`, {
				section: stageSec,
				layerIndex: layer,
				baseTitle: stageSec === 'encoder' ? 'Encoder Mixing' : 'Attention / Mixing',
				subtitle: niceLabel ? `Layer ${displayLayerNum} · ${niceLabel}` : `Layer ${displayLayerNum}`,
				modalityTag: null,
				isParallelPrefill: false,
				lensLayer: hasMlpInLayer ? null : layer,
			});
			st.nodes.push(node);
		}
	}

	stages.forEach((stage, idx) => {
		stage.number = idx + 1;
		if (stage.section === 'mlp') {
			const hasMoe = stage.nodes.some((n) => n.op === 'moe_experts' || n.op === 'topk');
			stage.baseTitle = hasMoe ? 'MLP / MoE' : 'MLP Feed-Forward';
		}
		if (stage.section === 'attention') {
			const hasDelta = stage.nodes.some((n) => n.op === 'delta_scan');
			if (hasDelta && !stage.nodes.some((n) => n.op === 'qk_dot')) {
				stage.baseTitle = 'Linear Attention / Delta';
			}
		}
		const { segments, orderedInStage } = buildStageSegments(stage.nodes, allEdges);
		stage.nodes = orderedInStage;
		stage.segments = segments;
		stage.parallelGroupCount = segments.filter((s) => s.type === 'parallel').length;
	});

	return {
		stages,
		hasParallelPrefill,
		prefillBranches: [
			...(hasVision ? ['Vision'] : []),
			...(hasAudio ? ['Audio'] : []),
			'Text',
		],
	};
}

/* --- Shape Formatting ---------------------------------------------- */

function formatShape(shape, seqLen, section) {
	if (!Array.isArray(shape) || shape.length === 0) return '';
	const isEncoderOnly = section === 'vision' || section === 'audio';
	const useT = !isEncoderOnly && Number.isFinite(seqLen) && seqLen > 1;
	const dims = shape.map((dim, idx) => {
		if (useT && dim === seqLen) {
			if (shape.length === 1) return 'T';
			if (shape.length === 2 && idx === 0) return 'T';
			if (shape.length === 3 && (idx === 1 || (idx === 2 && shape[1] === seqLen))) return 'T';
			if (shape.length === 4 && idx === 2) return 'T';
		}
		return String(dim);
	});
	return `[${dims.join(', ')}]`;
}

function formatNumericShape(shape) {
	if (!Array.isArray(shape) || shape.length === 0) return '';
	return `[${shape.join(', ')}]`;
}

function getPrimaryInputTensor(node, tensors) {
	const inputs = Array.isArray(node.inputs) ? node.inputs : [];
	if (inputs.length === 0) return null;
	for (const id of inputs) {
		const t = tensors?.[id];
		if (!t) continue;
		if (/mask/i.test(id) && inputs.length > 1) continue;
		return t;
	}
	return tensors?.[inputs[0]] || null;
}

function buildShapeTransition(node, skeleton) {
	const tensors = skeleton?.tensors || {};
	const seqLen = Number(skeleton?.input?.sequence_length);
	const sec = normalizeSection(node.section);

	const inT = getPrimaryInputTensor(node, tensors);
	const outT = tensors[node.output] || null;

	const inFmt = inT ? formatShape(inT.shape, seqLen, sec) : '';
	const outFmt = outT ? formatShape(outT.shape, seqLen, sec) : '';
	const inNum = inT ? formatNumericShape(inT.shape) : '';
	const outNum = outT ? formatNumericShape(outT.shape) : '';

	let display = '';
	let exactTitle = '';
	if (inFmt && outFmt) {
		display = `${inFmt} → ${outFmt}`;
		exactTitle = `${inNum} → ${outNum}`;
	} else if (outFmt) {
		display = outFmt;
		exactTitle = outNum;
	} else if (inFmt) {
		display = inFmt;
		exactTitle = inNum;
	}
	return { display, exactTitle, inShape: inT?.shape || null, outShape: outT?.shape || null };
}

/* --- Human-Friendly Titles & Plain-English Captions ---------------- */

function stripLayerPrefix(label) {
	return String(label || '')
		.replace(/^Layer\s*\d+\s*[·:\-–]\s*/i, '')
		.replace(/^L\d+\s*[·:\-–]\s*/i, '')
		.trim();
}

function lastDim(shape) {
	if (!Array.isArray(shape) || shape.length === 0) return null;
	return shape[shape.length - 1];
}

function describeStepTitle(node) {
	const op = String(node.op || '').toLowerCase();
	const raw = stripLayerPrefix(node.label);
	const low = `${raw} ${node.id || ''}`.toLowerCase();
	const sec = normalizeSection(node.section);

	switch (op) {
		case 'embedding_lookup':
			if (low.includes('pos')) return 'Position Embedding Lookup';
			return 'Token Embedding Lookup';
		case 'patch_embed':
			return 'Image Patch Embedding';
		case 'modality_merge':
			return 'Multimodal Stream Merge';
		case 'per_layer_embedding':
			return 'Per-Layer Embedding Injection';
		case 'engram_lookup':
			return 'Engram N-Gram Lookup';
		case 'engram_add':
			return 'Engram Gated Injection';
		case 'expand_copies':
			return raw || 'Hyper-Connections Expand';
		case 'hc_pre':
			return sec === 'output' ? 'Hyper-Connections Collapse' : 'Hyper-Connections Pre-Mix';
		case 'hc_post':
			return 'Hyper-Connections Post-Mix';
		case 'rmsnorm':
			if (sec === 'output' || low.includes('final')) return 'Final RMSNorm';
			if (/\bq\b/.test(low) && low.includes('norm')) return 'Q RMSNorm (QK-Norm)';
			if (/\bk\b/.test(low) && low.includes('norm')) return 'K RMSNorm (QK-Norm)';
			if (low.includes('post')) return raw || 'Post-Sublayer RMSNorm';
			if (low.includes('gated')) return 'Gated RMSNorm';
			if (sec === 'mlp' || low.includes('ffn') || low.includes('mlp')) return 'Pre-MLP RMSNorm';
			if (sec === 'ssm') return 'Pre-SSM RMSNorm';
			if (sec === 'vision') return raw || 'Vision RMSNorm';
			if (sec === 'audio') return raw || 'Audio RMSNorm';
			return 'Pre-Attn RMSNorm';
		case 'layernorm':
			if (sec === 'output' || low.includes('final')) return 'Final LayerNorm';
			if (sec === 'mlp' || low.includes('ln2')) return 'Pre-MLP LayerNorm';
			return 'Pre-Attn LayerNorm';
		case 'linear':
			if (sec === 'output' || low.includes('lm_head') || low.includes('lm head')) return 'LM Head Vocab Logits';
			if (low.includes('router') || low.includes('moe_gate')) return 'MoE Router Gate MatMul';
			if (low.includes('qkv')) return 'Query / Key / Value MatMul';
			if (low.includes('q_proj') || low.includes('q projection') || low.includes('q_a') || low.includes('q_b')) {
				return raw.includes('low-rank') || low.includes('q_a') ? 'Query Low-Rank MatMul' : 'Query (Q) MatMul';
			}
			if (low.includes('k_proj') || low.includes('k projection') || low.includes('kv_a') || low.includes('kv_b')) {
				if (low.includes('kv')) return raw || 'Latent KV MatMul';
				return 'Key (K) MatMul';
			}
			if (low.includes('v_proj') || low.includes('v projection')) return 'Value (V) MatMul';
			if (low.includes('o_proj') || low.includes('attn output') || low.includes('output projection') || low.includes('c_proj')) {
				return 'Attention Output MatMul';
			}
			if (low.includes('projector')) return sec === 'audio' ? 'Audio Multimodal Projector' : 'Vision Multimodal Projector';
			if (sec === 'ssm' && (low.includes('in_proj') || low.includes('in projection'))) return 'SSM Input MatMul';
			if (sec === 'ssm' && (low.includes('out_proj') || low.includes('out projection'))) return 'SSM Output MatMul';
			if (sec === 'audio' && (low.includes('in_proj') || low.includes('in projection'))) return 'Audio Input Projection';
			if (low.includes('shared_gate')) return 'Shared Expert Gate MatMul';
			if (low.includes('shared_up')) return 'Shared Expert Up MatMul';
			if (low.includes('shared_down')) return 'Shared Expert Down MatMul';
			if (low.includes('gate')) return 'MLP Gate MatMul';
			if (low.includes('up') || low.includes('fc')) return 'MLP Up-Projection MatMul';
			if (low.includes('down') || low.includes('proj')) return sec === 'mlp' ? 'MLP Down-Projection MatMul' : (raw || 'Linear Projection');
			return raw || 'Linear MatMul';
		case 'slice':
			if (low.includes('q_slice') || low.includes('q slice')) return 'Split Query (Q) Slice';
			if (low.includes('k_slice') || low.includes('k slice')) return 'Split Key (K) Slice';
			if (low.includes('v_slice') || low.includes('v slice')) return 'Split Value (V) Slice';
			return raw || 'Channel Slice';
		case 'reshape_heads':
			if (low.includes('q')) return 'Split Q into Attention Heads';
			if (low.includes('k')) return 'Split K into Attention Heads';
			if (low.includes('v')) return 'Split V into Attention Heads';
			return raw || 'Reshape into Heads';
		case 'reshape_groups':
			return raw || 'Reshape Feature Groups';
		case 'rope':
			if (low.includes('inverse')) return 'Inverse RoPE Rotation';
			if (low.includes('k')) return 'K RoPE Position Rotation';
			if (low.includes('q')) return 'Q RoPE Position Rotation';
			return 'RoPE Position Rotation';
		case 'repeat_kv':
			if (low.includes('k')) return 'GQA Repeat Key Heads';
			if (low.includes('v')) return 'GQA Repeat Value Heads';
			return 'GQA Repeat KV Heads';
		case 'qk_dot':
			return raw.includes('Index') ? 'Indexer Q · Kᵀ Dot Product' : 'Q · Kᵀ Dot Product';
		case 'sparse_attention':
			return 'Sparse Attention Q · Kᵀ';
		case 'cross_attention':
			return 'Cross-Attention Q · Kᵀ';
		case 'scale':
			return 'Scale Scores by 1/√d';
		case 'causal_mask':
			return low.includes('sliding') ? (raw || 'Sliding Window Causal Mask') : 'Causal Attention Mask';
		case 'softmax':
			return sec === 'output' ? 'Output Token Probabilities' : 'Softmax Attention Weights';
		case 'weighted_values':
			return 'A · V Weighted Sum';
		case 'concat_heads':
			return 'Concat Attention Heads';
		case 'concat_kv':
			return 'Concat Window + Compressed KV';
		case 'compress_pool':
			return 'Compressed KV Pooling';
		case 'cache_read':
			return raw ? `Cache Read · ${raw}` : 'Shared KV Cache Read';
		case 'lookahead_index':
			return 'Lookahead Top-K Indexer';
		case 'loop_blend':
			return 'Recurrent Loop Message Blend';
		case 'ssm_scan':
			return 'Selective State-Space Scan (SSD)';
		case 'delta_scan':
			return low.includes('kda') ? 'KDA Linear Delta Scan' : 'Gated DeltaNet Linear Scan';
		case 'conv1d':
			return 'Causal 1D Convolution';
		case 'conv2d':
			return raw || '2D Strided Convolution';
		case 'depthwise_conv':
			return 'Depthwise 1D Convolution';
		case 'pool2d':
			return '2D Spatial Patch Pooling';
		case 'gelu':
			return 'GELU Nonlinearity';
		case 'silu':
			return raw.includes('Gate') ? 'Gate SiLU Activation' : 'SiLU Nonlinearity';
		case 'swiglu':
			return 'SwiGLU Gated Activation';
		case 'relu2':
			return low.includes('shared') ? 'Shared Expert ReLU²' : 'ReLU² Activation';
		case 'multiply':
			if (low.includes('gate') && low.includes('up')) return 'Gated Elementwise Gate × Up';
			if (low.includes('y × z') || low.includes('gate_mul')) return 'SSM Output Gate (Y × Z)';
			return raw || 'Elementwise Multiply';
		case 'topk':
			return sec === 'mlp' ? `MoE Router ${raw || 'Top-K'}` : (raw || 'Top-K Selection');
		case 'moe_experts':
			return raw ? `MoE Experts (${raw})` : 'MoE Active Experts';
		case 'residual_add':
			if (low.includes('shared')) return 'Combine Routed + Shared Experts';
			return 'Residual Stream Add';
		case 'gated_residual':
			return 'Gated Residual Add';
		case 'add':
			if (low.includes('embed')) return 'Add Token + Position Embeddings';
			if (low.includes('routed') || low.includes('shared')) return 'Sum Routed + Shared Experts';
			return raw || 'Elementwise Add';
		case 'softcap':
			return 'Logit Softcapping (tanh)';
		case 'argmax':
			return 'Argmax Next-Token Pick';
		case 'input':
			return raw ? `Stream Entry · ${raw.replace(/\s*residual in$/i, '')}` : 'Layer Residual Stream Entry';
		default:
			return raw || op.replace(/_/g, ' ');
	}
}

function describeStepCaption(node, skeleton, token, shapeInfo) {
	const op = String(node.op || '').toLowerCase();
	const attrs = node.attrs || {};
	const sec = normalizeSection(node.section);
	const raw = stripLayerPrefix(node.label);
	const low = `${raw} ${node.id || ''}`.toLowerCase();

	const inD = lastDim(shapeInfo.inShape);
	const outD = lastDim(shapeInfo.outShape);
	const tokPos = token ? token.pos : 0;
	const tokId = token ? token.id : 0;
	const tokDisp = formatTokenQuoted(token);

	switch (op) {
		case 'embedding_lookup':
			if (low.includes('pos')) {
				return `Position #${tokPos} → looked up as [1 × ${outD ?? '?'}] positional vector`;
			}
			return `Token ID ${tokId} (${tokDisp}) → looked up as [1 × ${outD ?? '?'}] dense embedding vector`;
		case 'patch_embed': {
			const ps = attrs.patch_size ? `${attrs.patch_size}×${attrs.patch_size}` : 'image';
			return `Projects ${ps} pixel patches into [${shapeInfo.outShape?.[0] ?? '?'} × ${outD ?? '?'}] visual patch embeddings`;
		}
		case 'modality_merge': {
			const mods = Array.isArray(attrs.modalities) ? attrs.modalities : [];
			const cnts = Array.isArray(attrs.token_counts) ? attrs.token_counts : [];
			const breakdown = mods.length === cnts.length && mods.length > 0
				? mods.map((m, i) => `${cnts[i]} ${m}`).join(' + ')
				: 'text & media tokens';
			return `Sync barrier: merges parallel ${breakdown} streams into one [${shapeInfo.outShape?.[0] ?? 'T'} × ${outD ?? '?'}] sequence`;
		}
		case 'per_layer_embedding':
			return `Injects a lightweight token-specific residual signal directly into this layer's hidden state`;
		case 'engram_lookup':
			return `Hashes local token n-grams around ${tokDisp} to retrieve static memory vectors`;
		case 'engram_add':
			return `Gates and blends retrieved Engram memory into token #${tokPos}'s residual stream`;
		case 'expand_copies':
			return `Duplicates the [1 × ${outD ?? '?'}] residual stream into parallel Hyper-Connection lanes`;
		case 'hc_pre':
			return sec === 'output'
				? `Collapses parallel Hyper-Connection lanes back into a single [1 × ${outD ?? '?'}] vector`
				: `Mixes parallel Hyper-Connection lanes into one [1 × ${outD ?? '?'}] sublayer input`;
		case 'hc_post':
			return `Writes the sublayer update back across the parallel Hyper-Connection residual lanes`;
		case 'rmsnorm':
			if (sec === 'output' || low.includes('final')) {
				return `Normalizes final [1 × ${outD ?? '?'}] representation to unit RMS before vocabulary logits`;
			}
			if ((/\bq\b/.test(low) || /\bk\b/.test(low)) && low.includes('norm')) {
				return `Normalizes per-head ${/\bq\b/.test(low) ? 'Query' : 'Key'} vector (dim ${outD ?? '?'}) to stabilize attention logits`;
			}
			if (sec === 'mlp' || low.includes('ffn') || low.includes('mlp')) {
				return `Normalizes token vector [1 × ${outD ?? '?'}] to unit RMS magnitude before MLP`;
			}
			if (sec === 'ssm') {
				return `Normalizes token vector [1 × ${outD ?? '?'}] to unit RMS magnitude for state-space mixing`;
			}
			return `Normalizes token vector [1 × ${outD ?? '?'}] to unit RMS magnitude before attention`;
		case 'layernorm':
			if (sec === 'output' || low.includes('final')) {
				return `Centers and normalizes final [1 × ${outD ?? '?'}] vector before predicting the next token`;
			}
			return `Centers (zero-mean, unit-variance) this [1 × ${outD ?? '?'}] vector before ${sec === 'mlp' ? 'MLP' : 'attention'}`;
		case 'linear':
			if (sec === 'output' || low.includes('lm_head') || low.includes('lm head')) {
				return `Multiplies [1 × ${inD ?? '?'}] vector against ${formatNumber(outD)} vocab embeddings to score every next token`;
			}
			if (low.includes('router') || low.includes('moe_gate')) {
				return `Scores all ${formatNumber(outD)} experts for token #${tokPos} to decide which specialists activate`;
			}
			if (low.includes('qkv')) {
				return `Projects [1 × ${inD ?? '?'}] token vector into fused Q, K, V vectors ([1 × ${outD ?? '?'}])`;
			}
			if (low.includes('q_proj') || low.includes('q projection') || low.includes('q_a') || low.includes('q_b')) {
				return `Projects token #${tokPos} into Query vector (dim ${inD ?? '?'} → ${outD ?? '?'}) to ask what past context it needs`;
			}
			if (low.includes('k_proj') || low.includes('k projection')) {
				return `Projects token #${tokPos} into Key vector (dim ${inD ?? '?'} → ${outD ?? '?'}) advertising what info it holds`;
			}
			if (low.includes('v_proj') || low.includes('v projection')) {
				return `Projects token #${tokPos} into Value vector (dim ${inD ?? '?'} → ${outD ?? '?'}) carrying payload to pass forward`;
			}
			if (low.includes('o_proj') || low.includes('attn output') || low.includes('output projection') || low.includes('c_proj')) {
				return `Mixes concatenated head outputs back into model residual dim (${inD ?? '?'} → ${outD ?? '?'})`;
			}
			if (low.includes('projector')) {
				return `Maps ${sec} features (${inD ?? '?'}) into the LLM's shared ${outD ?? '?'}-dim embedding space`;
			}
			if (sec === 'ssm' && (low.includes('in_proj') || low.includes('in projection'))) {
				return `Expands [1 × ${inD ?? '?'}] vector into gated Z, state inputs X/B/C, and step size Δt ([1 × ${outD ?? '?'}])`;
			}
			if (sec === 'ssm' && (low.includes('out_proj') || low.includes('out projection'))) {
				return `Projects gated SSM state output back into the ${outD ?? '?'}-dim residual stream`;
			}
			if (sec === 'audio' && (low.includes('in_proj') || low.includes('in projection'))) {
				return `Projects flattened spectrogram frames (${inD ?? '?'} → ${outD ?? '?'}) into Conformer model width`;
			}
			if (low.includes('shared_up')) {
				return `Always-on shared expert expands token vector (${inD ?? '?'} → ${outD ?? '?'}) in parallel with MoE routing`;
			}
			if (low.includes('shared_down')) {
				return `Projects always-on shared expert activations (${inD ?? '?'} → ${outD ?? '?'}) back to residual width`;
			}
			if (low.includes('gate')) {
				return `Computes gating branch (${inD ?? '?'} → ${outD ?? '?'}) controlling which MLP features pass through`;
			}
			if (low.includes('up') || low.includes('fc')) {
				return `Expands token vector into wider intermediate space (${inD ?? '?'} → ${outD ?? '?'}) for nonlinear mixing`;
			}
			if (low.includes('down') || (sec === 'mlp' && low.includes('proj'))) {
				return `Compresses expanded MLP activations (${inD ?? '?'} → ${outD ?? '?'}) back to residual width`;
			}
			return `Applies learned matrix multiplication transforming feature dimension ${inD ?? '?'} → ${outD ?? '?'}`;
		case 'slice':
			return `Splits channel slice [${attrs.start ?? 0}:${attrs.stop ?? outD ?? '?'}] ([1 × ${outD ?? '?'}]) for its parallel branch`;
		case 'reshape_heads': {
			const h = attrs.heads ?? shapeInfo.outShape?.[0] ?? '?';
			const hd = attrs.head_dim ?? outD ?? '?';
			return `Reshapes flat vector into ${h} parallel heads × ${hd}-dim subspaces`;
		}
		case 'reshape_groups':
			return `Reorganizes feature channels into ${formatNumericShape(shapeInfo.outShape)} grouped layout`;
		case 'rope':
			return `Rotates ${low.includes('k') ? 'Key' : 'Query'} coordinate pairs by position #${tokPos} rotary angles`;
		case 'repeat_kv':
			return `Broadcasts shared KV heads to match all Query heads (Grouped-Query Attention)`;
		case 'qk_dot': {
			const heads = shapeInfo.outShape?.[0] ?? attrs.heads ?? '';
			const headTxt = heads ? ` across ${heads} heads` : '';
			return `Multiplies Q × Kᵀ${headTxt} to score how strongly token #${tokPos} matches every earlier token`;
		}
		case 'sparse_attention':
			return `Computes Q × Kᵀ scores only over the top-k selected sparse context positions`;
		case 'cross_attention':
			return `Scores decoder Query against encoder Keys to pull relevant source context`;
		case 'scale':
			return `Divides Q · Kᵀ scores by √${attrs.head_dim ?? 'd'} so softmax gradients stay well-behaved`;
		case 'causal_mask':
			return low.includes('sliding')
				? `Masks future tokens and tokens outside the local sliding window to −∞`
				: `Masks all future positions (> #${tokPos}) to −∞ so token #${tokPos} only attends to past tokens`;
		case 'softmax':
			if (sec === 'output') {
				return `Converts ${formatNumber(outD)} raw vocabulary logits into next-token probabilities summing to 1`;
			}
			return `Normalizes masked scores into attention weights (0–100%) summing to 1 across visible tokens`;
		case 'weighted_values':
			return `Computes weighted sum A · V, blending earlier tokens' Value vectors into token #${tokPos}`;
		case 'concat_heads':
			return `Concatenates all ${attrs.heads ?? ''} attention head outputs back into a single [1 × ${outD ?? '?'}] vector`;
		case 'concat_kv':
			return `Joins local sliding-window KV cache with long-range compressed KV tokens`;
		case 'compress_pool':
			return `Pools token states into compact compressed KV slots for long-context reuse`;
		case 'cache_read':
			return `Reuses cached K/V states produced by an earlier KV-source layer without recomputing`;
		case 'lookahead_index':
			return `Selects the highest-relevance context positions for sparse attention lookup`;
		case 'loop_blend':
			return `Blends recurrent loop state from prior iterations into the current token representation`;
		case 'ssm_scan': {
			const h = attrs.n_heads ? `${attrs.n_heads} heads` : 'recurrent state';
			const ds = attrs.d_state ? ` (d_state=${attrs.d_state})` : '';
			return `Updates ${h}${ds} linearly along the sequence, folding token #${tokPos} into compressed memory`;
		}
		case 'delta_scan':
			return `Updates associative fast-weight state via gated delta rule in linear O(T) time`;
		case 'conv1d':
			return `Mixes token #${tokPos} with its ${attrs.kernel_size ? `${attrs.kernel_size - 1} preceding` : 'local'} neighbors via causal 1D convolution`;
		case 'conv2d':
			return `Downsamples 2D spectrogram/spatial grid with strided convolution (${shapeInfo.outShape ? shapeInfo.outShape.join('×') : ''})`;
		case 'depthwise_conv':
			return `Applies per-channel local 1D convolution inside the Conformer audio block`;
		case 'pool2d':
			return `Pools neighboring visual patches (${attrs.kernel_size || 2}×${attrs.kernel_size || 2}) to shrink visual token count`;
		case 'gelu':
			return `Applies smooth GELU nonlinearity elementwise across [1 × ${outD ?? '?'}] activations`;
		case 'silu':
			return `Applies smooth SiLU (x · σ(x)) gating nonlinearity across [1 × ${outD ?? '?'}] features`;
		case 'swiglu':
			return `Multiplies SiLU(gate) × up branch to selectively filter [1 × ${outD ?? '?'}] MLP features`;
		case 'relu2':
			return `Applies squared ReLU (max(0, x)²) for sparse, sharp MLP feature activation`;
		case 'multiply':
			if (low.includes('gate') && low.includes('up')) {
				return `Elementwise multiplies activated gate × up features ([1 × ${outD ?? '?'}])`;
			}
			return `Modulates stream activations elementwise with learned gating branch ([1 × ${outD ?? '?'}])`;
		case 'topk': {
			const k = attrs.top_k ?? attrs.k ?? raw.match(/\d+/)?.[0];
			return sec === 'mlp'
				? `Picks the top-${k || 'K'} highest-scoring experts and normalizes their routing weights`
				: `Selects top-${k || 'K'} highest-scoring context indices for sparse attention`;
		}
		case 'moe_experts': {
			const active = attrs.top_k ?? attrs.num_experts_per_tok ?? raw.match(/top-(\d+)/i)?.[1];
			const total = attrs.num_experts ?? raw.match(/^(\d+)/)?.[1];
			const summary = active && total ? `top-${active} of ${total} experts` : 'selected sparse experts';
			return `Runs token #${tokPos} only through ${summary} and combines their weighted [1 × ${outD ?? '?'}] outputs`;
		}
		case 'residual_add':
			if (low.includes('shared')) {
				return `Sums always-on shared expert output with sparse routed experts ([1 × ${outD ?? '?'}])`;
			}
			return `Adds this sublayer's update back onto token #${tokPos}'s residual stream ([1 × ${outD ?? '?'}])`;
		case 'gated_residual':
			return `Adds sublayer output onto the residual stream with a learned per-layer gate ([1 × ${outD ?? '?'}])`;
		case 'add':
			if (low.includes('embed')) {
				return `Sums token embedding + positional embedding into the initial [1 × ${outD ?? '?'}] residual vector`;
			}
			if (low.includes('routed') || low.includes('shared')) {
				return `Combines routed MoE expert output with the shared expert branch ([1 × ${outD ?? '?'}])`;
			}
			return `Combines two [1 × ${outD ?? '?'}] activation branches elementwise`;
		case 'softcap':
			return `Smoothly bounds extreme logits with tanh softcapping (${attrs.cap ?? '30.0'}) before sampling`;
		case 'argmax':
			return `Selects the highest-scoring vocabulary ID as the predicted next token after ${tokDisp}`;
		case 'input':
			return `Token #${tokPos}'s residual vector [1 × ${outD ?? '?'}] enters this representative layer block`;
		default:
			return `Transforms token representation into ${shapeInfo.display || `[1 × ${outD ?? '?'}]`}`;
	}
}

/* --- DOM Rendering Helpers ----------------------------------------- */

function el(tag, className, text) {
	const node = document.createElement(tag);
	if (className) node.className = className;
	if (text !== undefined && text !== null) node.textContent = text;
	return node;
}

function isStepBypassedForToken(node, tokenKind) {
	if (!tokenKind) return false;
	const sec = normalizeSection(node.section);
	if (sec === 'vision') return tokenKind !== 'vision';
	if (sec === 'audio') return tokenKind !== 'audio';
	if (node.op === 'embedding_lookup') return tokenKind === 'vision' || tokenKind === 'audio';
	return false;
}

function renderLiveChipsInto(hostEl, stat, tokens, finalTopPred = null) {
	hostEl.textContent = '';
	let count = 0;

	if (stat && typeof stat === 'object') {
		if (typeof stat.rms === 'number' && Number.isFinite(stat.rms)) {
			const chip = el('span', 'llm-tj-chip llm-tj-chip--rms', `RMS ${formatFloat(stat.rms, 2)}`);
			const parts = [];
			if (typeof stat.min === 'number' && Number.isFinite(stat.min)) parts.push(`min ${formatFloat(stat.min, 2)}`);
			if (typeof stat.max === 'number' && Number.isFinite(stat.max)) parts.push(`max ${formatFloat(stat.max, 2)}`);
			if (typeof stat.mean === 'number' && Number.isFinite(stat.mean)) parts.push(`mean ${formatFloat(stat.mean, 3)}`);
			if (parts.length) chip.title = parts.join(' · ');
			hostEl.appendChild(chip);
			count += 1;
		}

		if (Array.isArray(stat.active_experts) && stat.active_experts.length > 0) {
			const ids = stat.active_experts.map((item) => {
				if (typeof item === 'object' && item !== null) return `#${item.id}`;
				return `#${item}`;
			});
			const shown = ids.slice(0, 3).join(', ');
			const extra = ids.length > 3 ? ` +${ids.length - 3}` : '';
			const chip = el('span', 'llm-tj-chip llm-tj-chip--experts', `Experts ${shown}${extra}`);
			chip.title = `Active experts: ${ids.join(', ')}`;
			hostEl.appendChild(chip);
			count += 1;
		}

		if (Array.isArray(stat.attn_top) && stat.attn_top.length > 0) {
			const top = stat.attn_top[0];
			if (top && typeof top.weight === 'number') {
				const fromTok = findTokenByPos(tokens, top.from_pos);
				const tokLbl = fromTok ? formatTokenQuoted(fromTok) : `#${top.from_pos}`;
				const pct = Math.round(top.weight * 100);
				const chip = el('span', 'llm-tj-chip llm-tj-chip--attn', `Attn → ${tokLbl} ${pct}%`);
				chip.title = stat.attn_top
					.slice(0, 4)
					.map((a) => {
						const t = findTokenByPos(tokens, a.from_pos);
						return `${t ? formatTokenQuoted(t) : `#${a.from_pos}`}: ${Math.round((a.weight || 0) * 100)}%`;
					})
					.join(' · ');
				hostEl.appendChild(chip);
				count += 1;
			}
		}
	}

	if (count === 0 && finalTopPred) {
		const norm = normalizePrediction(finalTopPred);
		if (norm.token !== '') {
			const tokDisp = formatTokenDisplay(norm.token).trim() || formatTokenDisplay(norm.token);
			const chip = el(
				'span',
				'llm-tj-chip llm-tj-chip--rms',
				`Top: "${tokDisp}" ${formatPercent(norm.prob)}`,
			);
			chip.title = `LM Head top prediction: "${tokDisp}" (${(norm.prob * 100).toFixed(1)}%)`;
			hostEl.appendChild(chip);
			count += 1;
		}
	}

	hostEl.hidden = count === 0;
}

function renderLogitLensInto(slotEl, predictions, layerLabelText, options = {}) {
	slotEl.textContent = '';
	if (!Array.isArray(predictions) || predictions.length === 0) {
		slotEl.hidden = true;
		return;
	}

	const normalized = predictions.map(normalizePrediction).filter((p) => p.token !== '' || p.prob > 0);
	if (normalized.length === 0) {
		slotEl.hidden = true;
		return;
	}

	const isFinal = Boolean(options.isFinal);
	const showRankedBars = isFinal && normalized.length > 3;

	const bar = el('div', `llm-tj-lens${showRankedBars ? ' is-final-dist' : ''}`);
	const head = el('div', 'llm-tj-lens-head');
	head.appendChild(el('span', 'llm-tj-lens-label', layerLabelText || 'Layer guess'));

	if (showRankedBars) {
		const totalShown = Math.min(normalized.length, 20);
		const defaultVisible = Math.min(5, totalShown);
		const expanded = slotEl.dataset.lensExpanded === '1';

		if (totalShown > defaultVisible) {
			const toggleBtn = el(
				'button',
				'llm-tj-lens-toggle',
				expanded ? `Top ${defaultVisible}` : `Show top ${totalShown}`,
			);
			toggleBtn.type = 'button';
			toggleBtn.addEventListener('click', () => {
				slotEl.dataset.lensExpanded = slotEl.dataset.lensExpanded === '1' ? '0' : '1';
				renderLogitLensInto(slotEl, predictions, layerLabelText, options);
			});
			head.appendChild(toggleBtn);
		}

		const rows = el('div', 'llm-tj-lens-rows');
		const limit = expanded ? totalShown : defaultVisible;
		normalized.slice(0, limit).forEach((pred, idx) => {
			const pct = Math.max(0, Math.min(100, pred.prob * 100));
			const row = el('div', `llm-tj-lens-row${idx === 0 ? ' is-top' : ''}`);
			const rank = el('span', 'llm-tj-lens-rank', String(idx + 1));
			const tokText = `"${formatTokenDisplay(pred.token).trim() || formatTokenDisplay(pred.token)}"`;
			const tok = el('span', 'llm-tj-lens-row-tok', tokText);
			const track = el('span', 'llm-tj-lens-bar-track');
			const fill = el('span', 'llm-tj-lens-bar-fill');
			fill.style.width = `${Math.max(2, pct).toFixed(1)}%`;
			track.appendChild(fill);
			const pctEl = el('span', 'llm-tj-lens-row-pct', formatPercent(pred.prob));

			row.title = `#${idx + 1}: ${tokText} (${pct.toFixed(2)}%)`;
			row.appendChild(rank);
			row.appendChild(tok);
			row.appendChild(track);
			row.appendChild(pctEl);
			rows.appendChild(row);
		});

		bar.appendChild(head);
		bar.appendChild(rows);
		slotEl.appendChild(bar);
		slotEl.hidden = false;
		return;
	}

	const list = el('div', 'llm-tj-lens-preds');
	normalized.slice(0, 3).forEach((pred, idx) => {
		const pct = Math.round(pred.prob * 100);
		const item = el('span', `llm-tj-lens-pill${idx === 0 ? ' is-top' : ''}`);
		item.style.setProperty('--tj-prob', `${Math.max(4, Math.min(100, pct))}%`);
		const prefix = idx === 0 ? '→ ' : '';
		const tokText = `"${formatTokenDisplay(pred.token).trim() || formatTokenDisplay(pred.token)}"`;
		item.appendChild(el('span', 'llm-tj-lens-tok', `${prefix}${tokText}`));
		item.appendChild(el('span', 'llm-tj-lens-pct', formatPercent(pred.prob)));
		item.title = `Logit Lens: ${tokText} (${(pred.prob * 100).toFixed(1)}%)`;
		list.appendChild(item);
	});

	bar.appendChild(head);
	bar.appendChild(list);
	slotEl.appendChild(bar);
	slotEl.hidden = false;
}

function updateHeaderAndTokensDOM(state) {
	const { dom, tokens, selectedTokenPos, liveNodeStats, logitLensByLayer } = state;
	const selected = findTokenByPos(tokens, selectedTokenPos);

	dom.trackText.textContent = '';
	if (selected) {
		const kindWord = selected.kind === 'vision'
			? 'image token'
			: selected.kind === 'audio'
				? 'audio token'
				: 'token';
		dom.trackText.appendChild(document.createTextNode(`Tracking ${kindWord} #${selected.pos}: `));
		const pill = el('span', `llm-tj-track-token is-${selected.kind}`, formatTokenQuoted(selected));
		dom.trackText.appendChild(pill);
	} else {
		dom.trackText.textContent = 'Tracking token';
	}

	const isLive = hasAnyEntries(liveNodeStats) || hasAnyEntries(logitLensByLayer);
	dom.livePill.hidden = !isLive;

	dom.tokenStrip.textContent = '';
	for (const tok of tokens) {
		const isSel = selected && tok.pos === selected.pos;
		const btn = el(
			'button',
			`llm-tj-token is-${tok.kind}${isSel ? ' is-selected' : ''}`,
		);
		btn.type = 'button';
		btn.dataset.pos = String(tok.pos);
		btn.setAttribute('aria-pressed', isSel ? 'true' : 'false');
		btn.title = `Position #${tok.pos} · ID ${tok.id} · ${formatTokenDisplay(tok.text)}`;

		const idxEl = el('span', 'llm-tj-token-idx', String(tok.pos));
		const txtEl = el('span', 'llm-tj-token-txt', formatTokenDisplay(tok.text));
		btn.appendChild(idxEl);
		btn.appendChild(txtEl);

		btn.addEventListener('click', () => {
			if (state.selectedTokenPos === tok.pos) return;
			state.selectedTokenPos = tok.pos;
			applyTokenSelectionToDOM(state, true);
			if (typeof state.onSelectToken === 'function') {
				state.onSelectToken(tok.pos);
			}
		});

		dom.tokenStrip.appendChild(btn);
	}
}

function applyTokenSelectionToDOM(state, adjustModalityCollapse = false) {
	const { tokens, selectedTokenPos, skeleton, stepEntries, stageEntries } = state;
	const selected = findTokenByPos(tokens, selectedTokenPos);
	const kind = selected?.kind || 'text';

	updateHeaderAndTokensDOM(state);

	for (const entry of stepEntries) {
		entry.descEl.textContent = describeStepCaption(entry.node, skeleton, selected, entry.shapeInfo);
		const bypassed = isStepBypassedForToken(entry.node, kind);
		entry.stepEl.classList.toggle('is-bypassed', bypassed);
	}

	if (adjustModalityCollapse) {
		for (const stEntry of stageEntries) {
			if (stEntry.stage.modalityTag === 'vision') {
				setStageCollapsed(stEntry, kind !== 'vision');
			} else if (stEntry.stage.modalityTag === 'audio') {
				setStageCollapsed(stEntry, kind !== 'audio');
			}
		}
	}

	applyLiveDataToDOM(state);
}

function setStageCollapsed(stEntry, collapsed) {
	stEntry.collapsed = Boolean(collapsed);
	stEntry.stageEl.classList.toggle('is-collapsed', stEntry.collapsed);
	stEntry.headBtn.setAttribute('aria-expanded', stEntry.collapsed ? 'false' : 'true');
}

function applyLiveDataToDOM(state) {
	const { liveNodeStats, logitLensByLayer, stepEntries, lensSlots, tokens, stages, finalOutputStepId } = state;

	const isLive = hasAnyEntries(liveNodeStats) || hasAnyEntries(logitLensByLayer);
	state.dom.livePill.hidden = !isLive;

	const directFinal = lookupMapOrObj(logitLensByLayer, 'final');
	const finalTopPred = Array.isArray(directFinal) && directFinal.length > 0 ? directFinal[0] : null;

	for (const entry of stepEntries) {
		const stat = lookupMapOrObj(liveNodeStats, entry.node.id);
		const fallbackTop = (!stat && entry.node.id === finalOutputStepId) ? finalTopPred : null;
		renderLiveChipsInto(entry.liveChipsEl, stat, tokens, fallbackTop);
		entry.stepEl.classList.toggle('has-live', Boolean(stat || fallbackTop));
	}

	const allLensLayers = getAllNumericLayerKeys(logitLensByLayer);
	const highestLensLayer = allLensLayers.length > 0 ? allLensLayers[allLensLayers.length - 1] : null;
	const renderedLayerSet = new Set(
		stages.filter((s) => typeof s.lensLayer === 'number').map((s) => s.lensLayer),
	);

	for (const slot of lensSlots) {
		if (slot.lensLayer === 'final') {
			const preds = (Array.isArray(directFinal) && directFinal.length > 0)
				? directFinal
				: (
					highestLensLayer !== null && (!renderedLayerSet.has(highestLensLayer) || renderedLayerSet.size > 0)
						? lookupMapOrObj(logitLensByLayer, highestLensLayer)
						: null
				);
			const lbl = (Array.isArray(directFinal) && directFinal.length > 0)
				? `LM Head · Top ${Math.min(directFinal.length, 20)} next tokens`
				: highestLensLayer !== null
					? `Final guess (L${highestLensLayer + 1})`
					: 'Output guess';
			renderLogitLensInto(slot.el, preds, lbl, { isFinal: true });
		} else if (typeof slot.lensLayer === 'number') {
			const preds = lookupMapOrObj(logitLensByLayer, slot.lensLayer);
			renderLogitLensInto(slot.el, preds, `Layer ${slot.lensLayer + 1} guess`, { isFinal: false });
		}
	}
}

function createStepCard(node, globalStepIndex, state, stEntry, selectedToken, selectedKind, parallelCtx = null) {
	const nodeSec = normalizeSection(node.section);
	const shapeInfo = buildShapeTransition(node, state.skeleton);

	const stepEl = el('button', `llm-tj-step${parallelCtx ? ' is-parallel-branch' : ''}`);
	stepEl.type = 'button';
	stepEl.dataset.nodeId = node.id;
	stepEl.dataset.section = nodeSec;
	stepEl.dataset.op = String(node.op || '');

	const railDot = el('span', 'llm-tj-rail-dot');
	railDot.setAttribute('aria-hidden', 'true');

	const content = el('span', 'llm-tj-step-content');

	const topRow = el('span', 'llm-tj-step-top');
	const numEl = el('span', 'llm-tj-step-num', String(globalStepIndex));
	const titleEl = el('span', 'llm-tj-step-title', describeStepTitle(node));
	const waitBadge = el('span', 'llm-tj-wait-badge', 'Waiting');
	waitBadge.hidden = true;
	topRow.appendChild(numEl);
	topRow.appendChild(titleEl);
	topRow.appendChild(waitBadge);

	content.appendChild(topRow);

	const descEl = el('span', 'llm-tj-step-desc', describeStepCaption(node, state.skeleton, selectedToken, shapeInfo));
	content.appendChild(descEl);

	const footRow = el('span', 'llm-tj-step-foot');
	if (shapeInfo.display) {
		const shapePill = el('span', 'llm-tj-shape', shapeInfo.display);
		if (shapeInfo.exactTitle && shapeInfo.exactTitle !== shapeInfo.display) {
			shapePill.title = `Exact tensor shape: ${shapeInfo.exactTitle}`;
		}
		footRow.appendChild(shapePill);
	}
	const liveChipsEl = el('span', 'llm-tj-live-chips');
	liveChipsEl.hidden = true;
	footRow.appendChild(liveChipsEl);
	content.appendChild(footRow);

	stepEl.appendChild(railDot);
	stepEl.appendChild(content);

	if (isStepBypassedForToken(node, selectedKind)) {
		stepEl.classList.add('is-bypassed');
	}

	stepEl.addEventListener('click', () => {
		highlightJourneyNode(state.container, node.id);
		if (typeof state.onSelectNode === 'function') {
			state.onSelectNode(node.id);
		}
	});

	const stepEntry = {
		node,
		stepEl,
		descEl,
		liveChipsEl,
		waitBadge,
		shapeInfo,
		stEntry,
		parallelGroupEl: parallelCtx?.groupEl || null,
		waveEl: parallelCtx?.waveEl || null,
	};
	state.stepEntries.push(stepEntry);
	state.stepById.set(node.id, stepEntry);
	return stepEl;
}

/* --- Public Exported API ------------------------------------------- */

/**
 * Render the complete Token Journey view into `container`.
 *
 * @param {HTMLElement} container
 * @param {object} skeleton
 * @param {object} [options]
 * @param {Array<{id?:number,text:string,pos?:number,kind?:string}>} [options.tokens]
 * @param {number} [options.selectedTokenPos]
 * @param {Map<string,object>|Record<string,object>} [options.liveNodeStats]
 * @param {Map<number|string,Array>|Record<string,Array>} [options.logitLensByLayer]
 * @param {(pos:number)=>void} [options.onSelectToken]
 * @param {(nodeId:string)=>void} [options.onSelectNode]
 */
export function renderTokenJourney(container, skeleton, options = {}) {
	if (!container) return { stepCount: 0, stageCount: 0, tokens: [], selectedTokenPos: 0 };

	container.textContent = '';

	const nodes = Array.isArray(skeleton?.graph?.nodes) ? skeleton.graph.nodes : [];
	if (!skeleton || nodes.length === 0) {
		const empty = el('div', 'llm-tj llm-tj--empty');
		empty.appendChild(el('p', 'llm-tj-empty-msg', 'Load a model skeleton to trace a token through every operation.'));
		container.appendChild(empty);
		containerStates.delete(container);
		return { stepCount: 0, stageCount: 0, tokens: [], selectedTokenPos: 0 };
	}

	const tokens = Array.isArray(options.tokens) && options.tokens.length > 0
		? normalizeProvidedTokens(options.tokens)
		: synthesizeTokens(skeleton);

	const selectedTokenPos = Number.isFinite(Number(options.selectedTokenPos))
		? Number(options.selectedTokenPos)
		: defaultSelectedPos(tokens);

	const orderedNodes = topologicalOrderNodes(skeleton);
	const { stages, hasParallelPrefill, prefillBranches } = buildStages(skeleton, orderedNodes);
	const selectedToken = findTokenByPos(tokens, selectedTokenPos);
	const selectedKind = selectedToken?.kind || 'text';

	const root = el('div', 'llm-tj');

	// Top header + interactive token strip
	const header = el('div', 'llm-tj-header');
	const trackRow = el('div', 'llm-tj-track-row');
	const trackText = el('div', 'llm-tj-track-text');
	const livePill = el('span', 'llm-tj-live-badge', 'LIVE');
	livePill.hidden = true;
	trackRow.appendChild(trackText);
	trackRow.appendChild(livePill);

	const subtitle = el(
		'p',
		'llm-tj-subtitle',
		'Click any token to inspect its path; click any step to jump to its 3D block.',
	);
	const tokenStrip = el('div', 'llm-tj-token-strip');
	tokenStrip.setAttribute('role', 'group');
	tokenStrip.setAttribute('aria-label', 'Sequence tokens');

	header.appendChild(trackRow);
	header.appendChild(subtitle);
	header.appendChild(tokenStrip);
	root.appendChild(header);

	// Compact meta summary bar
	const totalParallelGroups = stages.reduce((acc, s) => acc + (s.parallelGroupCount || 0), 0);
	const metaBar = el('div', 'llm-tj-meta-bar');
	const metaParts = [`${stages.length} stages`, `${orderedNodes.length} ops`];
	if (totalParallelGroups > 0) {
		metaParts.push(`${totalParallelGroups} parallel forks`);
	}
	const metaText = el('span', 'llm-tj-meta-text', metaParts.join(' · '));
	metaBar.appendChild(metaText);

	let toggleAllBtn = null;
	if (stages.length > 3) {
		toggleAllBtn = el('button', 'llm-tj-meta-btn', 'Expand all');
		toggleAllBtn.type = 'button';
		metaBar.appendChild(toggleAllBtn);
	}
	root.appendChild(metaBar);

	// Chronological timeline
	const timeline = el('div', 'llm-tj-timeline');

	if (hasParallelPrefill && prefillBranches.length > 1) {
		const banner = el('div', 'llm-tj-parallel-banner');
		banner.appendChild(el('span', 'llm-tj-parallel-icon', '⑂'));
		banner.appendChild(
			el(
				'span',
				'llm-tj-parallel-banner-txt',
				`Parallel prefill: ${prefillBranches.join(' + ')} run concurrently → sync at Modality Merge`,
			),
		);
		timeline.appendChild(banner);
	}

	const stepEntries = [];
	const stepById = new Map();
	const stageEntries = [];
	const lensSlots = [];
	const parallelGroupEls = [];
	const waveEls = [];

	// Determine final LM Head / output step id for plain llama-server top-token chip fallback
	const outputStage = stages.find((s) => s.section === 'output');
	let finalOutputStepId = null;
	if (outputStage && outputStage.nodes.length > 0) {
		const lmHead = outputStage.nodes.find((n) => /lm_head|lm head/i.test(`${n.id} ${n.label}`));
		finalOutputStepId = (lmHead || outputStage.nodes[outputStage.nodes.length - 1]).id;
	}

	let globalStepIndex = 0;

	const state = {
		container,
		skeleton,
		tokens,
		selectedTokenPos,
		liveNodeStats: options.liveNodeStats || null,
		logitLensByLayer: options.logitLensByLayer || null,
		onSelectToken: typeof options.onSelectToken === 'function' ? options.onSelectToken : null,
		onSelectNode: typeof options.onSelectNode === 'function' ? options.onSelectNode : null,
		stages,
		stepEntries,
		stepById,
		stageEntries,
		lensSlots,
		parallelGroupEls,
		waveEls,
		finalOutputStepId,
		activeNodeIds: [],
		waitingNodeIds: [],
		dom: { root, trackText, livePill, tokenStrip, timeline },
	};

	for (const stage of stages) {
		const stageEl = el('section', 'llm-tj-stage');
		stageEl.dataset.section = stage.section;
		stageEl.dataset.stageKey = stage.key;

		const headBtn = el('button', 'llm-tj-stage-head');
		headBtn.type = 'button';

		const dot = el('span', 'llm-tj-stage-dot');
		dot.setAttribute('aria-hidden', 'true');

		const titleWrap = el('span', 'llm-tj-stage-titles');
		const titleMain = el('span', 'llm-tj-stage-title', `${stage.number}. ${stage.baseTitle}`);
		titleWrap.appendChild(titleMain);
		if (stage.subtitle) {
			titleWrap.appendChild(el('span', 'llm-tj-stage-sub', stage.subtitle));
		}

		const rightWrap = el('span', 'llm-tj-stage-right');
		if (stage.isParallelPrefill) {
			const parTag = el('span', 'llm-tj-stage-par', '∥');
			parTag.title = 'Runs in parallel during multimodal prefill';
			rightWrap.appendChild(parTag);
		}
		if (stage.modalityTag === 'vision') {
			rightWrap.appendChild(el('span', 'llm-tj-stage-mod is-vision', 'IMG'));
		} else if (stage.modalityTag === 'audio') {
			rightWrap.appendChild(el('span', 'llm-tj-stage-mod is-audio', 'AUD'));
		}
		rightWrap.appendChild(el('span', 'llm-tj-stage-count', `${stage.nodes.length}`));
		const chev = el('span', 'llm-tj-stage-chev', '▾');
		chev.setAttribute('aria-hidden', 'true');
		rightWrap.appendChild(chev);

		headBtn.appendChild(dot);
		headBtn.appendChild(titleWrap);
		headBtn.appendChild(rightWrap);

		const bodyEl = el('div', 'llm-tj-stage-body');

		const stEntry = { stage, stageEl, headBtn, bodyEl, collapsed: false };
		stageEntries.push(stEntry);

		const shouldCollapseInitially = (
			(stage.modalityTag === 'vision' && selectedKind !== 'vision') ||
			(stage.modalityTag === 'audio' && selectedKind !== 'audio')
		);
		setStageCollapsed(stEntry, shouldCollapseInitially);

		headBtn.addEventListener('click', () => {
			setStageCollapsed(stEntry, !stEntry.collapsed);
		});

		for (const seg of stage.segments) {
			if (seg.type === 'single') {
				if (seg.node.op === 'modality_merge' && hasParallelPrefill) {
					const syncChip = el(
						'div',
						'llm-tj-converge-cue is-sync',
						`↘ Sync barrier · converges ${prefillBranches.join(' + ')}`,
					);
					bodyEl.appendChild(syncChip);
				}
				globalStepIndex += 1;
				bodyEl.appendChild(createStepCard(seg.node, globalStepIndex, state, stEntry, selectedToken, selectedKind, null));
			} else if (seg.type === 'parallel') {
				const groupEl = el('div', 'llm-tj-parallel-group');
				groupEl.dataset.section = stage.section;
				groupEl.dataset.paths = String(seg.maxPaths);
				parallelGroupEls.push(groupEl);

				const pHead = el('div', 'llm-tj-parallel-head');
				const pBadge = el('span', 'llm-tj-parallel-badge', `⑂ Parallel · ${seg.maxPaths} paths`);
				pHead.appendChild(pBadge);
				if (seg.pathSummary) {
					pHead.appendChild(el('span', 'llm-tj-parallel-paths', seg.pathSummary));
				}
				groupEl.appendChild(pHead);

				const pBody = el('div', 'llm-tj-parallel-body');
				const multiWave = seg.waves.length > 1;
				seg.waves.forEach((waveNodes, wIdx) => {
					const waveEl = el('div', 'llm-tj-parallel-wave');
					waveEl.dataset.wave = String(wIdx + 1);
					waveEls.push(waveEl);

					if (multiWave) {
						const wLabel = el(
							'div',
							'llm-tj-wave-label',
							`Concurrent step ${wIdx + 1}/${seg.waves.length} · ${waveNodes.length} ops`,
						);
						waveEl.appendChild(wLabel);
					}

					const cardsWrap = el('div', 'llm-tj-parallel-cards');
					for (const node of waveNodes) {
						globalStepIndex += 1;
						cardsWrap.appendChild(
							createStepCard(node, globalStepIndex, state, stEntry, selectedToken, selectedKind, {
								groupEl,
								waveEl,
							}),
						);
					}
					waveEl.appendChild(cardsWrap);
					pBody.appendChild(waveEl);
				});
				groupEl.appendChild(pBody);

				if (seg.convergeTitle) {
					const foot = el('div', 'llm-tj-parallel-foot', `↘ Converges at ${seg.convergeTitle}`);
					groupEl.appendChild(foot);
				}

				bodyEl.appendChild(groupEl);
			}
		}

		if (stage.lensLayer !== null && stage.lensLayer !== undefined) {
			const lensSlotEl = el('div', 'llm-tj-lens-slot');
			lensSlotEl.dataset.layer = String(stage.lensLayer);
			lensSlotEl.hidden = true;
			bodyEl.appendChild(lensSlotEl);
			lensSlots.push({ lensLayer: stage.lensLayer, el: lensSlotEl });
		}

		stageEl.appendChild(headBtn);
		stageEl.appendChild(bodyEl);
		timeline.appendChild(stageEl);
	}

	if (toggleAllBtn) {
		const syncToggleLabel = () => {
			const anyCollapsed = stageEntries.some((s) => s.collapsed);
			toggleAllBtn.textContent = anyCollapsed ? 'Expand all' : 'Collapse all';
		};
		syncToggleLabel();
		toggleAllBtn.addEventListener('click', () => {
			const anyCollapsed = stageEntries.some((s) => s.collapsed);
			for (const stEntry of stageEntries) {
				setStageCollapsed(stEntry, !anyCollapsed);
			}
			syncToggleLabel();
		});
	}

	root.appendChild(timeline);
	container.appendChild(root);

	containerStates.set(container, state);

	updateHeaderAndTokensDOM(state);
	applyLiveDataToDOM(state);

	return {
		stepCount: orderedNodes.length,
		stageCount: stages.length,
		parallelGroupCount: totalParallelGroups,
		tokens: tokens.slice(),
		selectedTokenPos,
	};
}

/**
 * Highlight one or more active step cards (and optional waiting branch cards).
 *
 * Backwards-compatible with single-node inspector clicks (`highlightJourneyNode(el, 'L0.q_proj')`)
 * AND supports concurrent data-flow playback waves (`highlightJourneyNode(el, ['L0.q_proj', 'L0.k_proj', 'L0.v_proj'], ['embed.lookup'])`).
 *
 * @param {HTMLElement} container
 * @param {string|string[]|Set<string>|null} activeNodeIds
 * @param {string|string[]|Set<string>} [waitingNodeIds]
 */
export function highlightJourneyNode(container, activeNodeIds, waitingNodeIds = []) {
	if (!container) return;
	clearJourneyHighlight(container);

	const isFlowCall = Array.isArray(activeNodeIds) || activeNodeIds instanceof Set || (Array.isArray(waitingNodeIds) && waitingNodeIds.length > 0) || (waitingNodeIds instanceof Set && waitingNodeIds.size > 0);
	const activeList = normalizeIdList(activeNodeIds);
	const activeSet = new Set(activeList);
	const waitingList = normalizeIdList(waitingNodeIds).filter((id) => !activeSet.has(id));

	if (activeList.length === 0 && waitingList.length === 0) return;

	const state = containerStates.get(container);
	let scrollTarget = null;

	const resolveEntry = (nodeId) => {
		if (state && state.stepById.has(nodeId)) {
			return state.stepById.get(nodeId);
		}
		if (typeof container.querySelectorAll === 'function') {
			const steps = container.querySelectorAll('.llm-tj-step[data-node-id]');
			for (const step of steps) {
				if (step.dataset?.nodeId === nodeId) {
					return { stepEl: step, stEntry: null, waitBadge: null, parallelGroupEl: null, waveEl: null };
				}
			}
		}
		return null;
	};

	const expandParentStage = (entry) => {
		if (entry.stEntry && entry.stEntry.collapsed) {
			setStageCollapsed(entry.stEntry, false);
		} else if (!entry.stEntry && entry.stepEl?.closest) {
			const parentStage = entry.stepEl.closest('.llm-tj-stage');
			if (parentStage) parentStage.classList.remove('is-collapsed');
		}
	};

	for (const nodeId of activeList) {
		const entry = resolveEntry(nodeId);
		if (!entry) continue;
		expandParentStage(entry);
		entry.stepEl.classList.add('is-active');
		if (isFlowCall) entry.stepEl.classList.add('is-flow-active');
		if (entry.parallelGroupEl) entry.parallelGroupEl.classList.add('has-active');
		if (entry.waveEl) entry.waveEl.classList.add('has-active');
		if (!scrollTarget) {
			scrollTarget = (isFlowCall && activeList.length > 1 && entry.waveEl)
				? entry.waveEl
				: entry.stepEl;
		}
	}

	for (const nodeId of waitingList) {
		const entry = resolveEntry(nodeId);
		if (!entry) continue;
		expandParentStage(entry);
		entry.stepEl.classList.add('is-flow-waiting');
		if (entry.waitBadge) entry.waitBadge.hidden = false;
		if (entry.parallelGroupEl) entry.parallelGroupEl.classList.add('has-waiting');
		if (entry.waveEl) entry.waveEl.classList.add('has-waiting');
		if (!scrollTarget) scrollTarget = entry.stepEl;
	}

	if (state) {
		state.activeNodeIds = activeList;
		state.waitingNodeIds = waitingList;
	}

	if (scrollTarget && typeof scrollTarget.scrollIntoView === 'function') {
		try {
			scrollTarget.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
		} catch {
			scrollTarget.scrollIntoView();
		}
	}
}

/**
 * Clear active and waiting step highlights inside `container`.
 *
 * @param {HTMLElement} container
 */
export function clearJourneyHighlight(container) {
	if (!container) return;
	const state = containerStates.get(container);
	if (state) {
		for (const id of state.activeNodeIds || []) {
			const entry = state.stepById.get(id);
			if (!entry) continue;
			entry.stepEl.classList.remove('is-active', 'is-flow-active');
		}
		for (const id of state.waitingNodeIds || []) {
			const entry = state.stepById.get(id);
			if (!entry) continue;
			entry.stepEl.classList.remove('is-flow-waiting');
			if (entry.waitBadge) entry.waitBadge.hidden = true;
		}
		for (const g of state.parallelGroupEls || []) {
			g.classList.remove('has-active', 'has-waiting');
		}
		for (const w of state.waveEls || []) {
			w.classList.remove('has-active', 'has-waiting');
		}
		state.activeNodeIds = [];
		state.waitingNodeIds = [];
	}

	if (typeof container.querySelectorAll === 'function') {
		const steps = container.querySelectorAll('.llm-tj-step.is-active, .llm-tj-step.is-flow-active, .llm-tj-step.is-flow-waiting');
		for (const node of steps) {
			node.classList.remove('is-active', 'is-flow-active', 'is-flow-waiting');
		}
		const groups = container.querySelectorAll('.llm-tj-parallel-group.has-active, .llm-tj-parallel-group.has-waiting, .llm-tj-parallel-wave.has-active, .llm-tj-parallel-wave.has-waiting');
		for (const g of groups) {
			g.classList.remove('has-active', 'has-waiting');
		}
	}
}

/**
 * Update token pills, live per-step stat chips, and per-layer / LM Head Logit Lens badges
 * in-place without losing scroll position.
 *
 * @param {HTMLElement} container
 * @param {object} [data]
 * @param {Array} [data.tokens]
 * @param {number} [data.selectedTokenPos]
 * @param {Map<string,object>|Record<string,object>} [data.liveNodeStats]
 * @param {Map<number|string,Array>|Record<string,Array>} [data.logitLensByLayer]
 */
export function updateJourneyLiveData(container, data = {}) {
	if (!container || !data) return;
	const state = containerStates.get(container);
	if (!state) return;

	const prevScrollTop = container.scrollTop;
	let tokenChanged = false;

	if (Array.isArray(data.tokens) && data.tokens.length > 0) {
		state.tokens = normalizeProvidedTokens(data.tokens);
		tokenChanged = true;
		if (data.selectedTokenPos === undefined) {
			const stillExists = state.tokens.some((t) => t.pos === state.selectedTokenPos);
			if (!stillExists) {
				state.selectedTokenPos = defaultSelectedPos(state.tokens);
			}
		}
	}

	if (Number.isFinite(Number(data.selectedTokenPos))) {
		const nextPos = Number(data.selectedTokenPos);
		if (nextPos !== state.selectedTokenPos) {
			state.selectedTokenPos = nextPos;
			tokenChanged = true;
		}
	}

	if (data.liveNodeStats !== undefined) {
		state.liveNodeStats = data.liveNodeStats;
	}

	if (data.logitLensByLayer !== undefined) {
		state.logitLensByLayer = data.logitLensByLayer;
	}

	if (tokenChanged) {
		applyTokenSelectionToDOM(state, false);
	} else {
		applyLiveDataToDOM(state);
	}

	if (typeof prevScrollTop === 'number' && container.scrollTop !== prevScrollTop) {
		container.scrollTop = prevScrollTop;
	}
}
