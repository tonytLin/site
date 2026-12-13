/* Interactive HUD Layer Forward-Order Strip */

const ATTENTION_META = {
	sliding: {
		letter: 'S',
		shortLabel: 'Sliding',
		fullLabel: 'Sliding Attention',
		tone: 'sliding',
		order: 1,
	},
	full: {
		letter: 'F',
		shortLabel: 'Full',
		fullLabel: 'Full Attention',
		tone: 'full',
		order: 2,
	},
	compressed: {
		letter: 'C',
		shortLabel: 'Compressed',
		fullLabel: 'Compressed KV Attention',
		tone: 'compressed',
		order: 3,
	},
	ssm: {
		letter: 'M',
		shortLabel: 'Mamba / SSM',
		fullLabel: 'Mamba / SSM',
		tone: 'ssm',
		order: 4,
	},
	mamba: {
		letter: 'M',
		shortLabel: 'Mamba / SSM',
		fullLabel: 'Mamba / SSM',
		tone: 'ssm',
		order: 4,
	},
	mamba2: {
		letter: 'M',
		shortLabel: 'Mamba / SSM',
		fullLabel: 'Mamba-2 SSM',
		tone: 'ssm',
		order: 4,
	},
	delta: {
		letter: 'D',
		shortLabel: 'DeltaNet',
		fullLabel: 'Delta Linear Attention',
		tone: 'delta',
		order: 4,
	},
	kda: {
		letter: 'D',
		shortLabel: 'KDA Linear',
		fullLabel: 'Kimi Delta Attention',
		tone: 'delta',
		order: 4,
	},
	deltanet: {
		letter: 'D',
		shortLabel: 'DeltaNet',
		fullLabel: 'Gated DeltaNet',
		tone: 'delta',
		order: 4,
	},
	gated_deltanet: {
		letter: 'D',
		shortLabel: 'DeltaNet',
		fullLabel: 'Gated DeltaNet',
		tone: 'delta',
		order: 4,
	},
	sparse: {
		letter: 'A',
		shortLabel: 'Sparse MSA2',
		fullLabel: 'Sparse Attention (MSA2)',
		tone: 'sparse',
		order: 3,
	},
	msa2: {
		letter: 'A',
		shortLabel: 'Sparse MSA2',
		fullLabel: 'MiniMax Sparse Attention 2',
		tone: 'sparse',
		order: 3,
	},
	encoder: {
		letter: 'E',
		shortLabel: 'Encoder',
		fullLabel: 'Bidirectional Encoder',
		tone: 'encoder',
		order: 5,
	},
	bidirectional: {
		letter: 'E',
		shortLabel: 'Encoder',
		fullLabel: 'Bidirectional Encoder',
		tone: 'encoder',
		order: 5,
	},
	cross: {
		letter: 'X',
		shortLabel: 'Cross-Attn',
		fullLabel: 'Cross-Attention',
		tone: 'cross',
		order: 6,
	},
	cross_attention: {
		letter: 'X',
		shortLabel: 'Cross-Attn',
		fullLabel: 'Cross-Attention',
		tone: 'cross',
		order: 6,
	},
};

const SVG_NS = 'http://www.w3.org/2000/svg';

let tileByLayer = new Map();
let activeFlowTile = null;
let activeFlowGroup = null;
let selectedTile = null;

function resolveAttentionMeta(rawType) {
	const key = String(rawType || 'sliding').trim().toLowerCase();
	if (ATTENTION_META[key]) return ATTENTION_META[key];
	const clean = key.replace(/[_-]+/g, ' ');
	const title = clean ? clean.charAt(0).toUpperCase() + clean.slice(1) : 'Layer';
	return {
		letter: (clean[0] || 'L').toUpperCase(),
		shortLabel: title,
		fullLabel: title,
		tone: 'other',
		order: 99,
	};
}

function createArrowSvg(mini = false) {
	const svg = document.createElementNS(SVG_NS, 'svg');
	svg.setAttribute('viewBox', mini ? '0 0 12 10' : '0 0 16 12');
	svg.setAttribute('aria-hidden', 'true');
	svg.setAttribute('focusable', 'false');
	svg.classList.add('llm-lm-arrow');
	if (mini) svg.classList.add('llm-lm-arrow--mini');

	const path = document.createElementNS(SVG_NS, 'path');
	path.setAttribute(
		'd',
		mini
			? 'M1 5H9.5M7 2.2L10 5L7 7.8'
			: 'M1 6H13.2M10 2.5L13.8 6L10 9.5'
	);
	path.setAttribute('fill', 'none');
	path.setAttribute('stroke', 'currentColor');
	path.setAttribute('stroke-width', mini ? '1.4' : '1.5');
	path.setAttribute('stroke-linecap', 'round');
	path.setAttribute('stroke-linejoin', 'round');
	svg.append(path);
	return svg;
}

function createModalityBadge(kind) {
	const badge = document.createElement('span');
	badge.className = `llm-lm-badge llm-lm-badge--${kind}`;

	const icon = document.createElementNS(SVG_NS, 'svg');
	icon.setAttribute('viewBox', '0 0 12 12');
	icon.setAttribute('aria-hidden', 'true');
	icon.classList.add('llm-lm-badge-icon');

	if (kind === 'vision') {
		badge.title = 'Vision encoder branch feeds multimodal tokens into the decoder';
		const path = document.createElementNS(SVG_NS, 'path');
		path.setAttribute('d', 'M1.2 6C2.4 3.6 4.1 2.6 6 2.6C7.9 2.6 9.6 3.6 10.8 6C9.6 8.4 7.9 9.4 6 9.4C4.1 9.4 2.4 8.4 1.2 6Z');
		path.setAttribute('fill', 'none');
		path.setAttribute('stroke', 'currentColor');
		path.setAttribute('stroke-width', '1.25');
		const dot = document.createElementNS(SVG_NS, 'circle');
		dot.setAttribute('cx', '6');
		dot.setAttribute('cy', '6');
		dot.setAttribute('r', '1.6');
		dot.setAttribute('fill', 'currentColor');
		icon.append(path, dot);
		badge.append(icon, document.createTextNode('Vision'));
	} else {
		badge.title = 'Audio encoder branch feeds multimodal tokens into the decoder';
		const path = document.createElementNS(SVG_NS, 'path');
		path.setAttribute('d', 'M1.5 6V6M3.7 3.8V8.2M6 2.2V9.8M8.3 4.2V7.8M10.5 5.3V6.7');
		path.setAttribute('fill', 'none');
		path.setAttribute('stroke', 'currentColor');
		path.setAttribute('stroke-width', '1.35');
		path.setAttribute('stroke-linecap', 'round');
		icon.append(path);
		badge.append(icon, document.createTextNode('Audio'));
	}
	return badge;
}

function buildLegendItemChip(meta) {
	const item = document.createElement('span');
	item.className = 'llm-lm-legend-item';

	const chip = document.createElement('i');
	chip.className = `llm-lm-legend-chip llm-lm-tone--${meta.tone}`;
	chip.textContent = meta.letter;
	chip.setAttribute('aria-hidden', 'true');

	item.append(chip, document.createTextNode(meta.shortLabel));
	return item;
}

function buildLegendSwatch(modifier, label) {
	const item = document.createElement('span');
	item.className = 'llm-lm-legend-item';

	const swatch = document.createElement('i');
	swatch.className = `llm-lm-legend-swatch llm-lm-legend-swatch--${modifier}`;
	swatch.setAttribute('aria-hidden', 'true');

	item.append(swatch, document.createTextNode(label));
	return item;
}

function formatLayerAccessibleText(entry, total, meta) {
	const parts = [`Layer ${entry.layer + 1} of ${total}`, meta.fullLabel];
	if (entry.kv === 'producer') parts.push('KV Source');
	else if (entry.kv === 'shared') parts.push('Shared KV');
	if (entry.engram) parts.push('Engram');
	if (entry.index_source) parts.push('Sparse Index Source');
	if (Number(entry.compress_ratio) > 0) parts.push(`Compress ${entry.compress_ratio}x`);
	return parts.join(' · ');
}

function populatePopover(popover, entry, total, meta, hasSelectHandler, stepPos = null) {
	popover.replaceChildren();

	const main = document.createElement('div');
	main.className = 'llm-lm-popover-main';

	const layerEl = document.createElement('span');
	layerEl.className = 'llm-lm-popover-layer';
	layerEl.textContent = entry.loop
		? `Pass ${(stepPos ?? entry.layer) + 1} / ${total} (Phys L${entry.layer + 1})`
		: `Layer ${entry.layer + 1} / ${total}`;

	const sep = document.createElement('span');
	sep.className = 'llm-lm-popover-sep';
	sep.textContent = '·';

	const metaEl = document.createElement('span');
	metaEl.className = 'llm-lm-popover-meta';
	metaEl.textContent = meta.fullLabel;

	main.append(layerEl, sep, metaEl);
	popover.append(main);

	const tags = [];
	if (entry.kv === 'producer') {
		tags.push({ text: 'KV Source', cls: '' });
	} else if (entry.kv === 'shared') {
		tags.push({ text: 'Shared KV', cls: '' });
	}
	if (entry.engram) {
		tags.push({ text: 'Engram', cls: 'llm-lm-popover-tag--engram' });
	}
	if (entry.index_source) {
		tags.push({ text: 'Sparse Index Source', cls: 'llm-lm-popover-tag--index' });
	}
	if (Number(entry.compress_ratio) > 0) {
		tags.push({ text: `Compress ${entry.compress_ratio}×`, cls: '' });
	}
	if (entry.candidate_source) {
		tags.push({ text: 'Candidate Source', cls: '' });
	}
	if (entry.loop) {
		tags.push({
			text: typeof entry.loop === 'number' ? `Looped ×3 (Pass ${entry.loop})` : 'Looped core',
			cls: 'llm-lm-popover-tag--loop',
		});
	}

	if (tags.length || hasSelectHandler) {
		const tagsRow = document.createElement('div');
		tagsRow.className = 'llm-lm-popover-tags';
		for (const tag of tags) {
			const span = document.createElement('span');
			span.className = `llm-lm-popover-tag${tag.cls ? ` ${tag.cls}` : ''}`;
			span.textContent = tag.text;
			tagsRow.append(span);
		}
		if (hasSelectHandler) {
			const hint = document.createElement('span');
			hint.className = 'llm-lm-popover-tag llm-lm-popover-tag--hint';
			hint.textContent = 'Click to inspect';
			tagsRow.append(hint);
		}
		popover.append(tagsRow);
	}
}

function positionPopover(container, popover, tile) {
	const containerRect = container.getBoundingClientRect();
	const tileRect = tile.getBoundingClientRect();
	const layoutWidth = container.offsetWidth;
	const scale = layoutWidth > 0 ? (containerRect.width / layoutWidth) : 1;
	const safeScale = Number.isFinite(scale) && scale > 0.05 ? scale : 1;
	const containerWidth = layoutWidth || (containerRect.width / safeScale);
	const popWidth = popover.offsetWidth || 180;
	const tileCenterX = (tileRect.left - containerRect.left + tileRect.width / 2) / safeScale;
	if (popWidth >= containerWidth - 12) {
		popover.style.left = `${(containerWidth - popWidth) / 2}px`;
		return;
	}
	const minLeft = 6;
	const maxLeft = containerWidth - popWidth - 6;
	const clampedLeft = Math.min(maxLeft, Math.max(minLeft, tileCenterX - popWidth / 2));
	popover.style.left = `${clampedLeft}px`;
}

function applyPinButtonState(btn, pinned) {
	if (!btn) return;
	const isPinned = Boolean(pinned);
	btn.classList.toggle('is-pinned', isPinned);
	btn.setAttribute('aria-pressed', String(isPinned));
	btn.textContent = isPinned ? 'Pinned' : 'Pin';
	btn.title = isPinned
		? 'Unpin layer map so it stays anchored above the diagram in world space'
		: 'Pin layer map to top of screen so it follows camera movement';
	btn.setAttribute(
		'aria-label',
		isPinned ? 'Unpin layer map back to world space' : 'Pin layer map to top of screen'
	);
}

/**
 * Update the Pin/Unpin toggle button state inside `container` without rebuilding the strip.
 *
 * @param {HTMLElement|null} container
 * @param {boolean} pinned
 */
export function setLayerMapPinnedState(container, pinned) {
	if (!container) return;
	const btn = container.querySelector('.llm-lm-pin-btn');
	applyPinButtonState(btn, pinned);
}

/**
 * Render the interactive Layer Forward-Order Strip inside `container`.
 * Hides `container` if `skeleton.model.layer_schedule` is absent or empty.
 *
 * @param {HTMLElement|null} container
 * @param {object|null} skeleton
 * @param {{ onSelectLayer?: (entry: object) => void, onHide?: () => void, pinned?: boolean, onTogglePin?: () => void }} [options]
 */
export function renderLayerMap(container, skeleton, options = {}) {
	clearLayerMapHighlight();
	tileByLayer.clear();
	selectedTile = null;

	if (!container) return;

	const model = (skeleton && skeleton.model) || {};
	const schedule = Array.isArray(model.layer_schedule) ? model.layer_schedule : null;
	if (!schedule || !schedule.length) {
		container.replaceChildren();
		container.hidden = true;
		return;
	}

	container.classList.add('llm-layer-map');
	container.hidden = false;
	container.replaceChildren();

	const nodes = (skeleton && skeleton.graph && Array.isArray(skeleton.graph.nodes))
		? skeleton.graph.nodes
		: [];
	const hasVision = nodes.some((n) => n && n.section === 'vision');
	const hasAudio = nodes.some((n) => n && n.section === 'audio');

	const hasSharedKv = schedule.some((e) => e && e.kv === 'shared');
	const hasProducerKv = schedule.some((e) => e && e.kv === 'producer');
	const hasEngram = schedule.some((e) => Boolean(e && e.engram));
	const hasIndexSource = schedule.some((e) => Boolean(e && e.index_source));
	const hasLooped = schedule.some((e) => Boolean(e && e.loop));

	container.classList.toggle('has-shared-kv', hasSharedKv);
	container.classList.toggle('is-dense', schedule.length > 48);

	// Collect unique attention types in canonical display order
	const seenAttention = new Map();
	for (const entry of schedule) {
		const meta = resolveAttentionMeta(entry && entry.attention);
		const key = `${meta.tone}:${meta.letter}`;
		if (!seenAttention.has(key)) seenAttention.set(key, meta);
	}
	const attentionLegend = [...seenAttention.values()].sort((a, b) => a.order - b.order);

	// --- Header Row ---------------------------------------------------
	const header = document.createElement('div');
	header.className = 'llm-lm-header';

	const titleGroup = document.createElement('div');
	titleGroup.className = 'llm-lm-title-group';

	const title = document.createElement('div');
	title.className = 'llm-lm-title';
	title.textContent = model.layer_map_title || `${schedule.length}-layer forward order`;
	titleGroup.append(title);

	const legend = document.createElement('div');
	legend.className = 'llm-lm-legend';
	legend.setAttribute('aria-label', 'Layer type legend');

	for (const meta of attentionLegend) {
		legend.append(buildLegendItemChip(meta));
	}
	if (hasSharedKv) {
		if (hasProducerKv) legend.append(buildLegendSwatch('producer', 'KV source'));
		legend.append(buildLegendSwatch('shared', 'Shared KV'));
	}
	if (hasIndexSource) {
		legend.append(buildLegendSwatch('index', 'Index src'));
	}
	if (hasEngram) {
		legend.append(buildLegendSwatch('engram', 'Engram'));
	}
	if (hasLooped) {
		legend.append(buildLegendSwatch('loop', 'Looped ×3'));
	}

	const headerRight = document.createElement('div');
	headerRight.className = 'llm-lm-header-right';
	headerRight.append(legend);
	if (typeof options.onTogglePin === 'function') {
		const pinBtn = document.createElement('button');
		pinBtn.type = 'button';
		pinBtn.className = 'llm-lm-pin-btn';
		applyPinButtonState(pinBtn, Boolean(options.pinned));
		pinBtn.addEventListener('click', (e) => {
			e.stopPropagation();
			options.onTogglePin();
		});
		headerRight.append(pinBtn);
	}
	if (typeof options.onHide === 'function') {
		const hideBtn = document.createElement('button');
		hideBtn.type = 'button';
		hideBtn.className = 'llm-lm-hide-btn';
		hideBtn.title = 'Hide layer forward-order map';
		hideBtn.setAttribute('aria-label', 'Hide layer forward-order map');
		hideBtn.textContent = '×';
		hideBtn.addEventListener('click', (e) => {
			e.stopPropagation();
			options.onHide();
		});
		headerRight.append(hideBtn);
	}

	header.append(titleGroup, headerRight);

	// --- Pipeline Track -----------------------------------------------
	const track = document.createElement('div');
	track.className = 'llm-lm-track';

	// Start endpoints: optional Vision/Audio badges + Embed pill + arrow
	const startWrap = document.createElement('div');
	startWrap.className = 'llm-lm-start';

	if (hasVision || hasAudio) {
		const modWrap = document.createElement('div');
		modWrap.className = 'llm-lm-modalities';
		if (hasVision && hasAudio) modWrap.classList.add('llm-lm-modalities--stacked');
		if (hasVision) modWrap.append(createModalityBadge('vision'));
		if (hasAudio) modWrap.append(createModalityBadge('audio'));
		startWrap.append(modWrap, createArrowSvg(true));
	}

	const embedPill = document.createElement('span');
	embedPill.className = 'llm-lm-endpoint llm-lm-endpoint--embed';
	embedPill.textContent = 'Embed';
	embedPill.title = 'Token embedding input';
	startWrap.append(embedPill, createArrowSvg(false));

	// Grouped Layer Chips
	const groupsWrap = document.createElement('div');
	groupsWrap.className = 'llm-lm-groups';
	groupsWrap.setAttribute('role', 'list');
	groupsWrap.setAttribute('aria-label', `${schedule.length} layers in forward execution order`);

	const groupSize = schedule.length <= 12
		? schedule.length
		: schedule.length > 48
			? 8
			: 6;

	const onSelectLayer = typeof options.onSelectLayer === 'function' ? options.onSelectLayer : null;

	// Reusable floating mini popover
	const popover = document.createElement('div');
	popover.className = 'llm-lm-popover';
	popover.setAttribute('role', 'tooltip');

	const showPopover = (tile, entry, meta, stepPos) => {
		populatePopover(popover, entry, schedule.length, meta, Boolean(onSelectLayer), stepPos);
		popover.classList.add('is-visible');
		positionPopover(container, popover, tile);
	};

	const hidePopover = () => {
		popover.classList.remove('is-visible');
	};

	for (let start = 0; start < schedule.length; start += groupSize) {
		const slice = schedule.slice(start, start + groupSize);
		const groupEl = document.createElement('div');
		groupEl.className = 'llm-lm-group';
		groupEl.setAttribute('role', 'group');
		const firstIdx = Number.isFinite(slice[0]?.layer) ? slice[0].layer + 1 : start + 1;
		const lastIdx = Number.isFinite(slice[slice.length - 1]?.layer)
			? slice[slice.length - 1].layer + 1
			: start + slice.length;
		groupEl.setAttribute('aria-label', `Layers ${firstIdx} to ${lastIdx}`);

		for (let i = 0; i < slice.length; i++) {
			const entry = slice[i];
			const layerIndex = Number.isFinite(entry.layer) ? Number(entry.layer) : start + i;
			const normalizedEntry = Number.isFinite(entry.layer) ? entry : { ...entry, layer: layerIndex };
			const meta = resolveAttentionMeta(normalizedEntry.attention);

			const tile = document.createElement('button');
			tile.type = 'button';
			tile.className = `llm-lm-tile llm-lm-tone--${meta.tone}`;
			tile.dataset.layerIndex = String(layerIndex);
			tile.setAttribute('role', 'listitem');
			tile.setAttribute('aria-label', formatLayerAccessibleText(normalizedEntry, schedule.length, meta));

			if (normalizedEntry.kv === 'shared') tile.classList.add('is-kv-shared');
			else if (normalizedEntry.kv === 'producer') tile.classList.add('is-kv-producer');
			if (normalizedEntry.engram) tile.classList.add('is-engram');
			if (normalizedEntry.index_source) tile.classList.add('is-index-source');
			if (normalizedEntry.loop) tile.classList.add('is-looped');

			const letterEl = document.createElement('span');
			letterEl.className = 'llm-lm-tile-letter';
			letterEl.textContent = meta.letter;
			tile.append(letterEl);

			const stepPos = start + i;
			tile.addEventListener('pointerenter', () => showPopover(tile, normalizedEntry, meta, stepPos));
			tile.addEventListener('pointerleave', hidePopover);
			tile.addEventListener('focus', () => showPopover(tile, normalizedEntry, meta, stepPos));
			tile.addEventListener('blur', hidePopover);

			tile.addEventListener('click', (event) => {
				event.stopPropagation();
				if (selectedTile && selectedTile !== tile) {
					selectedTile.classList.remove('is-selected');
				}
				selectedTile = tile;
				tile.classList.add('is-selected');
				if (onSelectLayer) {
					onSelectLayer(normalizedEntry);
				}
			});

			tileByLayer.set(layerIndex, tile);
			groupEl.append(tile);
		}
		groupsWrap.append(groupEl);
	}

	// End endpoint: arrow + Output pill
	const endWrap = document.createElement('div');
	endWrap.className = 'llm-lm-end';

	const outputPill = document.createElement('span');
	outputPill.className = 'llm-lm-endpoint llm-lm-endpoint--output';
	outputPill.textContent = 'Output';
	outputPill.title = 'Final normalization and output logits head';
	endWrap.append(createArrowSvg(false), outputPill);

	track.append(startWrap, groupsWrap, endWrap);
	container.append(header, track, popover);
}

/**
 * Highlight the active layer tile during data-flow playback.
 * Automatically clears any previous flow highlight.
 *
 * @param {number} layerIndex 0-based layer index matching `entry.layer`
 */
export function highlightLayerMapTile(layerIndex) {
	clearLayerMapHighlight();
	const key = Number(layerIndex);
	if (!Number.isFinite(key)) return;
	const tile = tileByLayer.get(key);
	if (!tile) return;

	tile.classList.add('is-flow-active');
	tile.setAttribute('aria-current', 'step');
	activeFlowTile = tile;

	const group = tile.closest('.llm-lm-group');
	if (group) {
		group.classList.add('is-group-active');
		activeFlowGroup = group;
	}
}

/**
 * Clear any active data-flow playback highlight on the layer map.
 */
export function clearLayerMapHighlight() {
	if (activeFlowTile) {
		activeFlowTile.classList.remove('is-flow-active');
		activeFlowTile.removeAttribute('aria-current');
		activeFlowTile = null;
	}
	if (activeFlowGroup) {
		activeFlowGroup.classList.remove('is-group-active');
		activeFlowGroup = null;
	}
}

/**
 * Visually dim skipped modality badges (Vision / Audio) when toggled off.
 */
export function setLayerMapModalities(container, { vision = true, audio = true } = {}) {
	if (!container) return;
	const visBadge = container.querySelector('.llm-lm-badge--vision');
	if (visBadge) {
		visBadge.classList.toggle('is-skipped', !vision);
		visBadge.title = vision
			? 'Vision encoder branch runs concurrently with text embedding'
			: 'Vision encoder skipped (no image/video input in prompt)';
	}
	const audBadge = container.querySelector('.llm-lm-badge--audio');
	if (audBadge) {
		audBadge.classList.toggle('is-skipped', !audio);
		audBadge.title = audio
			? 'Audio encoder branch runs concurrently with text embedding'
			: 'Audio encoder skipped (no audio input in prompt)';
	}
}
