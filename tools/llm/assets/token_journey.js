/* Token Journey ("Journey of a token") — Left Sidebar Timeline Module
 *
 * Exports:
 *   - renderTokenJourney(container, skeleton, options)
 *   - highlightJourneyNode(container, nodeId)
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
			const n = Number(k);
			if (Number.isFinite(n)) keys.push(n);
		}
	} else if (typeof logitLensByLayer === 'object') {
		for (const k of Object.keys(logitLensByLayer)) {
			const n = Number(k);
			if (Number.isFinite(n)) keys.push(n);
		}
	}
	return keys.sort((a, b) => a - b);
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

/* --- Topological Sort & Stage Grouping ----------------------------- */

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
		// Only respect forward dependencies in topological order.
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
				// Insert keeping ready sorted by (phase, origIdx)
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

	// Fallback for any disconnected/cyclic remainder preserving original order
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
	// Strip leading "L1 · " or "Layer 1 · " so we don't duplicate Layer N
	const stripped = joined.replace(new RegExp(`^(?:L|Layer\\s*)${layerIdx + 1}\\s*[·:\\-–]?\\s*`, 'i'), '').trim();
	return stripped || joined;
}

function buildStages(skeleton, orderedNodes) {
	const layerLabels = skeleton?.model?.layer_labels || {};
	const layerSections = new Map();
	for (const n of orderedNodes) {
		const layer = Number.isFinite(Number(n.layer)) ? Number(n.layer) : -1;
		if (layer < 0) continue;
		if (!layerSections.has(layer)) layerSections.set(layer, new Set());
		layerSections.get(layer).add(normalizeSection(n.section));
	}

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
					subtitle: 'Image patches → visual tokens',
					modalityTag: 'vision',
					lensLayer: null,
				}).nodes.push(node);
			} else if (sec === 'audio') {
				getOrCreateStage('audio', {
					section: 'audio',
					layerIndex: -1,
					baseTitle: 'Audio Encoder',
					subtitle: 'Mel spectrogram → audio tokens',
					modalityTag: 'audio',
					lensLayer: null,
				}).nodes.push(node);
			} else if (sec === 'output') {
				getOrCreateStage('output', {
					section: 'output',
					layerIndex: -1,
					baseTitle: 'Output Head',
					subtitle: 'Final norm & next-token logits',
					modalityTag: null,
					lensLayer: 'final',
				}).nodes.push(node);
			} else {
				getOrCreateStage('embedding', {
					section: 'embedding',
					layerIndex: -1,
					baseTitle: 'Input & Embedding',
					subtitle: 'Token ID → dense residual vector',
					modalityTag: null,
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
				lensLayer: hasMlpInLayer ? null : layer,
			});
			st.nodes.push(node);
		}
	}

	// Refine MLP stage titles (Dense MLP vs MoE) and assign sequential stage numbers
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
	});

	return stages;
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
	// Prefer non-mask, non-parameter activation/input tensors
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
			return 'ReLU² Activation';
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
			return `Concatenates ${breakdown} into one unified [${shapeInfo.outShape?.[0] ?? 'T'} × ${outD ?? '?'}] token stream`;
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

function renderLiveChipsInto(hostEl, stat, tokens) {
	hostEl.textContent = '';
	if (!stat || typeof stat !== 'object') {
		hostEl.hidden = true;
		return;
	}

	let count = 0;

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

	hostEl.hidden = count === 0;
}

function renderFinalTopTokensInto(slotEl, predictions, state) {
	slotEl.textContent = '';
	if (!Array.isArray(predictions) || predictions.length === 0) {
		slotEl.hidden = true;
		return;
	}

	const kLimit = state.finalTopK === 20 && predictions.length > 10 ? 20 : 10;
	const shown = predictions.slice(0, kLimit);
	const maxProb = Math.max(0.01, ...shown.map((p) => (typeof p?.prob === 'number' && Number.isFinite(p.prob) ? p.prob : 0)));

	const card = el('div', 'llm-tj-topk-card');
	const head = el('div', 'llm-tj-topk-head');
	head.appendChild(el('span', 'llm-tj-lens-label', `LM Head · Top ${shown.length} Next Tokens`));

	if (predictions.length > 10) {
		const toggleBtn = el(
			'button',
			'llm-tj-topk-toggle',
			state.finalTopK === 20 ? 'Show Top 10' : `Show Top ${Math.min(20, predictions.length)}`,
		);
		toggleBtn.type = 'button';
		toggleBtn.addEventListener('click', () => {
			state.finalTopK = state.finalTopK === 20 ? 10 : 20;
			renderFinalTopTokensInto(slotEl, predictions, state);
		});
		head.appendChild(toggleBtn);
	}
	card.appendChild(head);

	const list = el('div', 'llm-tj-topk-list');
	shown.forEach((pred, idx) => {
		const rawTok = String(pred?.token ?? '');
		const prob = typeof pred?.prob === 'number' && Number.isFinite(pred.prob) ? pred.prob : 0;
		const pctVal = prob * 100;
		const pctStr = pctVal >= 1 ? `${pctVal.toFixed(1)}%` : (pctVal >= 0.05 ? `${pctVal.toFixed(2)}%` : '<0.1%');

		const row = el('div', `llm-tj-topk-row${idx === 0 ? ' is-top' : ''}`);
		const rankEl = el('span', 'llm-tj-topk-rank', `#${idx + 1}`);
		const tokDisp = formatTokenDisplay(rawTok);
		const tokEl = el('span', 'llm-tj-topk-tok', `"${tokDisp}"`);
		const track = el('span', 'llm-tj-topk-track');
		const fill = el('span', 'llm-tj-topk-fill');
		fill.style.width = `${Math.max(2, Math.min(100, (prob / maxProb) * 100)).toFixed(1)}%`;
		track.appendChild(fill);
		const pctEl = el('span', 'llm-tj-topk-pct', pctStr);

		const logitPart = typeof pred?.logit === 'number' && Number.isFinite(pred.logit) ? ` · logit ${pred.logit.toFixed(2)}` : '';
		row.title = `#${idx + 1} "${tokDisp}" · ${(prob * 100).toFixed(2)}%${logitPart}`;

		row.appendChild(rankEl);
		row.appendChild(tokEl);
		row.appendChild(track);
		row.appendChild(pctEl);
		list.appendChild(row);
	});

	card.appendChild(list);
	slotEl.appendChild(card);
	slotEl.hidden = false;
}

function renderLogitLensInto(slotEl, predictions, layerLabelText) {
	slotEl.textContent = '';
	if (!Array.isArray(predictions) || predictions.length === 0) {
		slotEl.hidden = true;
		return;
	}

	const bar = el('div', 'llm-tj-lens');
	const head = el('div', 'llm-tj-lens-head');
	head.appendChild(el('span', 'llm-tj-lens-label', layerLabelText || 'Layer guess'));

	const list = el('div', 'llm-tj-lens-preds');
	predictions.slice(0, 3).forEach((pred, idx) => {
		const rawTok = String(pred?.token ?? '');
		const prob = typeof pred?.prob === 'number' && Number.isFinite(pred.prob) ? pred.prob : 0;
		const pct = Math.round(prob * 100);
		const item = el('span', `llm-tj-lens-pill${idx === 0 ? ' is-top' : ''}`);
		item.style.setProperty('--tj-prob', `${Math.max(4, Math.min(100, pct))}%`);
		const prefix = idx === 0 ? '→ ' : '';
		const tokText = `"${formatTokenDisplay(rawTok).trim() || formatTokenDisplay(rawTok)}"`;
		item.appendChild(el('span', 'llm-tj-lens-tok', `${prefix}${tokText}`));
		item.appendChild(el('span', 'llm-tj-lens-pct', `${pct}%`));
		item.title = `Logit Lens: ${tokText} (${(prob * 100).toFixed(1)}%)`;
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

	// Update tracking headline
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

	// Rebuild token strip pills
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

	// Update per-step token-aware captions & bypassed dimming
	for (const entry of stepEntries) {
		entry.descEl.textContent = describeStepCaption(entry.node, skeleton, selected, entry.shapeInfo);
		const bypassed = isStepBypassedForToken(entry.node, kind);
		entry.stepEl.classList.toggle('is-bypassed', bypassed);
	}

	// Auto-expand active modality encoder, collapse inactive modality encoders
	if (adjustModalityCollapse) {
		for (const stEntry of stageEntries) {
			if (stEntry.stage.modalityTag === 'vision') {
				setStageCollapsed(stEntry, kind !== 'vision');
			} else if (stEntry.stage.modalityTag === 'audio') {
				setStageCollapsed(stEntry, kind !== 'audio');
			}
		}
	}

	// Also refresh attention live chips in case token labels changed
	applyLiveDataToDOM(state);
}

function setStageCollapsed(stEntry, collapsed) {
	stEntry.collapsed = Boolean(collapsed);
	stEntry.stageEl.classList.toggle('is-collapsed', stEntry.collapsed);
	stEntry.headBtn.setAttribute('aria-expanded', stEntry.collapsed ? 'false' : 'true');
}

function applyLiveDataToDOM(state) {
	const { liveNodeStats, logitLensByLayer, stepEntries, lensSlots, tokens, stages } = state;

	const isLive = hasAnyEntries(liveNodeStats) || hasAnyEntries(logitLensByLayer);
	state.dom.livePill.hidden = !isLive;

	for (const entry of stepEntries) {
		const stat = lookupMapOrObj(liveNodeStats, entry.node.id);
		renderLiveChipsInto(entry.liveChipsEl, stat, tokens);
		entry.stepEl.classList.toggle('has-live', Boolean(stat));
	}

	const allLensLayers = getAllNumericLayerKeys(logitLensByLayer);
	const highestLensLayer = allLensLayers.length > 0 ? allLensLayers[allLensLayers.length - 1] : null;
	const renderedLayerSet = new Set(
		stages.filter((s) => typeof s.lensLayer === 'number').map((s) => s.lensLayer),
	);

	for (const slot of lensSlots) {
		if (slot.lensLayer === 'final') {
			const directFinal = lookupMapOrObj(logitLensByLayer, 'final');
			if (Array.isArray(directFinal) && directFinal.length > 5) {
				renderFinalTopTokensInto(slot.el, directFinal, state);
			} else {
				const preds = directFinal || (
					highestLensLayer !== null && (!renderedLayerSet.has(highestLensLayer) || renderedLayerSet.size > 0)
						? lookupMapOrObj(logitLensByLayer, highestLensLayer)
						: null
				);
				const lbl = directFinal
					? 'Output guess'
					: highestLensLayer !== null
						? `Final guess (L${highestLensLayer + 1})`
						: 'Output guess';
				renderLogitLensInto(slot.el, preds, lbl);
			}
		} else if (typeof slot.lensLayer === 'number') {
			const preds = lookupMapOrObj(logitLensByLayer, slot.lensLayer);
			renderLogitLensInto(slot.el, preds, `Layer ${slot.lensLayer + 1} guess`);
		}
	}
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
 * @param {Map<number,Array>|Record<string,Array>} [options.logitLensByLayer]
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
	const stages = buildStages(skeleton, orderedNodes);
	const selectedToken = findTokenByPos(tokens, selectedTokenPos);
	const selectedKind = selectedToken?.kind || 'text';

	// Build root DOM
	const root = el('div', 'llm-tj');

	// Top sticky header + token strip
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
	const metaBar = el('div', 'llm-tj-meta-bar');
	const metaText = el(
		'span',
		'llm-tj-meta-text',
		`${stages.length} stages · ${orderedNodes.length} ops`,
	);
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

	const stepEntries = [];
	const stepById = new Map();
	const stageEntries = [];
	const lensSlots = [];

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
		activeNodeId: null,
		finalTopK: 10,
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

		// Default collapse only inactive multimodal encoder branches so text token path is front-and-center
		const shouldCollapseInitially = (
			(stage.modalityTag === 'vision' && selectedKind !== 'vision') ||
			(stage.modalityTag === 'audio' && selectedKind !== 'audio')
		);
		setStageCollapsed(stEntry, shouldCollapseInitially);

		headBtn.addEventListener('click', () => {
			setStageCollapsed(stEntry, !stEntry.collapsed);
		});

		for (const node of stage.nodes) {
			globalStepIndex += 1;
			const nodeSec = normalizeSection(node.section);
			const shapeInfo = buildShapeTransition(node, skeleton);

			const stepEl = el('button', 'llm-tj-step');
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
			topRow.appendChild(numEl);
			topRow.appendChild(titleEl);

			content.appendChild(topRow);

			const descEl = el('span', 'llm-tj-step-desc', describeStepCaption(node, skeleton, selectedToken, shapeInfo));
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
				highlightJourneyNode(container, node.id);
				if (typeof state.onSelectNode === 'function') {
					state.onSelectNode(node.id);
				}
			});

			bodyEl.appendChild(stepEl);

			const stepEntry = { node, stepEl, descEl, liveChipsEl, shapeInfo, stEntry };
			stepEntries.push(stepEntry);
			stepById.set(node.id, stepEntry);
		}

		// Optional Logit Lens slot at end of layer / output stage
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
		tokens: tokens.slice(),
		selectedTokenPos,
	};
}

/**
 * Mark the matching `.llm-tj-step[data-node-id="..."]` as `.is-active`
 * and smoothly scroll it into view.
 *
 * @param {HTMLElement} container
 * @param {string} nodeId
 */
export function highlightJourneyNode(container, nodeId) {
	if (!container) return;
	clearJourneyHighlight(container);
	if (!nodeId) return;

	const state = containerStates.get(container);
	let target = null;
	if (state && state.stepById.has(nodeId)) {
		const entry = state.stepById.get(nodeId);
		if (entry.stEntry && entry.stEntry.collapsed) {
			setStageCollapsed(entry.stEntry, false);
		}
		target = entry.stepEl;
		state.activeNodeId = nodeId;
	} else if (typeof container.querySelector === 'function') {
		const steps = container.querySelectorAll('.llm-tj-step[data-node-id]');
		for (const step of steps) {
			if (step.dataset?.nodeId === nodeId) {
				target = step;
				const parentStage = step.closest?.('.llm-tj-stage');
				if (parentStage) parentStage.classList.remove('is-collapsed');
				break;
			}
		}
	}

	if (!target) return;
	target.classList.add('is-active');
	if (typeof target.scrollIntoView === 'function') {
		try {
			target.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
		} catch {
			target.scrollIntoView();
		}
	}
}

/**
 * Clear active step highlight inside `container`.
 *
 * @param {HTMLElement} container
 */
export function clearJourneyHighlight(container) {
	if (!container) return;
	const state = containerStates.get(container);
	if (state) {
		if (state.activeNodeId && state.stepById.has(state.activeNodeId)) {
			state.stepById.get(state.activeNodeId).stepEl.classList.remove('is-active');
		}
		state.activeNodeId = null;
	}
	if (typeof container.querySelectorAll === 'function') {
		const actives = container.querySelectorAll('.llm-tj-step.is-active');
		for (const node of actives) node.classList.remove('is-active');
	}
}

/**
 * Update token pills, live per-step stat chips, and per-layer Logit Lens badges
 * in-place without losing scroll position.
 *
 * @param {HTMLElement} container
 * @param {object} [data]
 * @param {Array} [data.tokens]
 * @param {number} [data.selectedTokenPos]
 * @param {Map<string,object>|Record<string,object>} [data.liveNodeStats]
 * @param {Map<number,Array>|Record<string,Array>} [data.logitLensByLayer]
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
		// Keep selectedTokenPos valid if new token list is shorter or if caller did not pass one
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
