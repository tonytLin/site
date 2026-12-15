/**
 * Browser ES module client for live `llama.cpp` inference servers:
 *   1. Standard `llama-server` (default http://127.0.0.1:8080):
 *        GET  /health, /props, /v1/models
 *        POST /tokenize
 *        POST /completion (SSE stream with n_probs: 20, post_sampling_probs: true)
 *   2. Full `llama-viz-bridge` / `mock_bridge.py` (default http://127.0.0.1:8081):
 *        GET  /health
 *        GET  /graph
 *        POST /infer   (SSE: tokens, layer, generated, done)
 *        GET  /tensor?node=<nodeId>&token=<pos>
 */

const DEFAULT_BRIDGE_URL = 'http://127.0.0.1:8080';
const DEFAULT_TIMEOUT_MS = 10000;

/** @type {Map<string, object>} */
const serverCapabilitiesCache = new Map();

/**
 * Normalize and validate a user-entered llama.cpp server base URL.
 * Strips trailing slashes, query strings, and fragments.
 * Defaults blank input to http://127.0.0.1:8080 (standard llama-server port).
 *
 * @param {string} rawUrl
 * @returns {string}
 */
export function normalizeBridgeUrl(rawUrl) {
	const trimmed = String(rawUrl ?? '').trim();
	if (!trimmed) {
		return DEFAULT_BRIDGE_URL;
	}

	let candidate = trimmed;
	if (!/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(candidate)) {
		const isLocal = /^(localhost|127\.0\.0\.1|\[::1\]|0\.0\.0\.0)(:|\/|$)/i.test(candidate);
		candidate = `${isLocal ? 'http' : 'https'}://${candidate}`;
	}

	let parsed;
	try {
		parsed = new URL(candidate);
	} catch {
		throw new Error(`Invalid llama.cpp server URL: "${trimmed}". Example: ${DEFAULT_BRIDGE_URL}`);
	}

	if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
		throw new Error(`Unsupported protocol "${parsed.protocol}". Use http:// or https://.`);
	}

	const cleanPath = parsed.pathname.replace(/\/+$/, '');
	return `${parsed.origin}${cleanPath}`;
}

function createLinkedSignal(externalSignal, timeoutMs) {
	const controller = new AbortController();
	let timerId = null;

	const onExternalAbort = () => {
		controller.abort(externalSignal.reason ?? new DOMException('Aborted', 'AbortError'));
	};

	if (externalSignal) {
		if (externalSignal.aborted) {
			controller.abort(externalSignal.reason ?? new DOMException('Aborted', 'AbortError'));
		} else {
			externalSignal.addEventListener('abort', onExternalAbort, { once: true });
		}
	}

	if (typeof timeoutMs === 'number' && timeoutMs > 0) {
		timerId = setTimeout(() => {
			controller.abort(new DOMException(`Request timed out after ${timeoutMs}ms`, 'TimeoutError'));
		}, timeoutMs);
	}

	const cleanup = () => {
		if (timerId !== null) {
			clearTimeout(timerId);
			timerId = null;
		}
		if (externalSignal) {
			externalSignal.removeEventListener('abort', onExternalAbort);
		}
	};

	return { controller, signal: controller.signal, cleanup };
}

function formatBridgeFetchError(err, url, endpoint) {
	if (err && err.name === 'AbortError') {
		return err;
	}
	if (err && err.name === 'TimeoutError') {
		return new Error(`Timed out connecting to llama.cpp at ${url}${endpoint}. Is llama-server running?`);
	}
	const msg = err?.message || String(err);
	if (/failed to fetch|networkerror|load failed|fetch failed/i.test(msg)) {
		return new Error(
			`Could not reach llama.cpp at ${url}${endpoint}. ` +
			`Verify llama-server (or llama-viz-bridge) is running locally on that port.`
		);
	}
	return err instanceof Error ? err : new Error(msg);
}

async function fetchJsonRaw(baseUrl, endpoint, options = {}) {
	const normalized = normalizeBridgeUrl(baseUrl);
	const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
	const { signal, cleanup } = createLinkedSignal(options.signal, timeoutMs);

	try {
		const res = await fetch(`${normalized}${endpoint}`, {
			method: options.method || 'GET',
			mode: 'cors',
			cache: 'no-store',
			headers: {
				Accept: 'application/json',
				...(options.body !== undefined ? { 'Content-Type': 'application/json' } : {}),
			},
			body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
			signal,
		});

		const text = await res.text();
		let data = null;
		if (text) {
			try {
				data = JSON.parse(text);
			} catch {
				data = null;
			}
		}

		return { res, data, text, normalized };
	} catch (err) {
		throw formatBridgeFetchError(err, normalized, endpoint);
	} finally {
		cleanup();
	}
}

async function fetchOptionalJson(baseUrl, endpoint, options = {}) {
	try {
		const { res, data } = await fetchJsonRaw(baseUrl, endpoint, {
			timeoutMs: options.timeoutMs ?? 4000,
			signal: options.signal,
		});
		if (!res.ok || !data) return null;
		return data;
	} catch {
		return null;
	}
}

function extractBasename(pathStr) {
	const clean = String(pathStr || '').trim().replace(/\\/g, '/');
	if (!clean) return '';
	const parts = clean.split('/');
	return parts[parts.length - 1].replace(/\.gguf$/i, '');
}

function inferArchitectureName(rawName, fallbackFamily) {
	const haystack = `${rawName || ''} ${fallbackFamily || ''}`.toLowerCase();
	if (/gemma[-_\s]?4/.test(haystack)) return 'gemma4';
	if (/tinygemma3|gemma[-_\s]?3/.test(haystack)) return 'gemma3';
	if (/gemma/.test(haystack)) return 'gemma';
	if (/llama[-_\s]?4/.test(haystack)) return 'llama4';
	if (/llama/.test(haystack)) return 'llama';
	if (/qwen[-_\s]?3\.5|qwen3\.5/.test(haystack)) return 'qwen3_5';
	if (/qwen[-_\s]?3|qwen3/.test(haystack)) return 'qwen3';
	if (/qwen/.test(haystack)) return 'qwen2';
	if (/deepseek/.test(haystack)) return 'deepseek';
	if (/mamba[-_\s]?2|mamba2/.test(haystack)) return 'mamba2';
	if (/mamba/.test(haystack)) return 'mamba';
	if (/kimi/.test(haystack)) return 'kimi';
	if (/ergo/.test(haystack)) return 'ergo';
	if (/minimax/.test(haystack)) return 'minimax';
	if (/inkling/.test(haystack)) return 'inkling';
	if (/nano[-_\s]?gpt|gpt[-_\s]?2/.test(haystack)) return 'gpt2';
	if (/mistral|mixtral/.test(haystack)) return 'mistral';
	if (/phi/.test(haystack)) return 'phi';
	return fallbackFamily ? String(fallbackFamily) : 'transformer';
}

/**
 * Inspect health/props metadata from a connected server and return best-effort
 * hints for matching a built-in architecture preset or Hugging Face repository.
 *
 * @param {object} health
 * @returns {{
 *   hfRepo: string | null,
 *   presetUrl: string | null,
 *   modelName: string,
 *   architecture: string,
 *   meta: object
 * }}
 */
export function detectModelHintFromServer(health) {
	const modelName = String(
		health?.model_alias ||
		health?.model_name ||
		extractBasename(health?.model_path) ||
		''
	).trim();
	const modelPath = String(health?.model_path || '').trim();
	const archRaw = String(health?.architecture || '').trim();
	const haystack = `${modelName} ${modelPath} ${archRaw}`.toLowerCase();
	const architecture = inferArchitectureName(`${modelName} ${modelPath}`, archRaw);

	let presetUrl = null;
	if (/gemma[-_\s]?4|gemma4|tinygemma3|gemma[-_\s]?3|gemma3|gemma/.test(haystack)) {
		presetUrl = '/tools/llm/assets/skeletons/gemma-4-e4b.json';
	} else if (/llama[-_\s]?4|llama4|llama[-_\s]?3|llama3|llama/.test(haystack)) {
		presetUrl = '/tools/llm/assets/skeletons/llama-4-scout.json';
	} else if (/qwen/.test(haystack)) {
		presetUrl = '/tools/llm/assets/skeletons/qwen-3.5.json';
	} else if (/deepseek/.test(haystack)) {
		presetUrl = '/tools/llm/assets/skeletons/deepseek-v41-flash-1017.json';
	} else if (/mamba/.test(haystack)) {
		presetUrl = '/tools/llm/assets/skeletons/mamba-2.json';
	} else if (/kimi/.test(haystack)) {
		presetUrl = '/tools/llm/assets/skeletons/kimi-k3.json';
	} else if (/ergo/.test(haystack)) {
		presetUrl = '/tools/llm/assets/skeletons/amazon-ergo.json';
	} else if (/minimax/.test(haystack)) {
		presetUrl = '/tools/llm/assets/skeletons/minimax-m4.json';
	} else if (/inkling/.test(haystack)) {
		presetUrl = '/tools/llm/assets/skeletons/inkling-2-mini.json';
	} else if (/nano[-_\s]?gpt|nanogpt|gpt[-_\s]?2|gpt2/.test(haystack)) {
		presetUrl = '/tools/llm/assets/skeletons/nano-gpt.json';
	}

	// Extract a clean HF repo ID when alias looks like `org/repo` (with ggufHfRepo preserved for GGUF-only repos)
	let hfRepo = null;
	let ggufHfRepo = null;
	const rawAlias = String(health?.model_alias || health?.model_name || '').trim();
	const quantMatch = /:([A-Za-z0-9._-]+)$/.exec(rawAlias);
	const quantTag = quantMatch ? quantMatch[1] : (health?.model_ftype ? String(health.model_ftype) : null);
	const aliasClean = rawAlias.replace(/:[^/\s]+$/, '');
	if (/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(aliasClean)) {
		ggufHfRepo = aliasClean;
		if (!/gguf/i.test(aliasClean)) {
			hfRepo = aliasClean;
		}
	}
	const ggufFilename = modelPath ? `${extractBasename(modelPath)}.gguf` : '';

	const rawMeta = (health?.meta && typeof health.meta === 'object') ? health.meta : {};
	const meta = {
		...rawMeta,
		n_ctx: health?.n_ctx ?? rawMeta.n_ctx ?? rawMeta.n_ctx_train ?? null,
		n_layers: health?.n_layers ?? rawMeta.n_layer ?? null,
		ftype: health?.model_ftype ?? rawMeta.ftype ?? null,
		modalities: health?.modalities ?? null,
	};

	return {
		hfRepo,
		ggufHfRepo,
		ggufFilename,
		quantTag,
		presetUrl,
		modelName: modelName || 'llama-server',
		architecture,
		meta,
	};
}

/**
 * Query GET /health and auto-detect whether the target is:
 *   - 'bridge'       (native llama-viz-bridge with ggml_cgraph + cb_eval)
 *   - 'mock'         (mock_bridge.py replay server)
 *   - 'llama-server' (standard llama.cpp llama-server, enriched via /props & /v1/models)
 *
 * @param {string} baseUrl
 * @param {{ signal?: AbortSignal, timeoutMs?: number }} [options]
 * @returns {Promise<object>}
 */
export async function checkBridgeHealth(baseUrl, options = {}) {
	const { res, data, normalized } = await fetchJsonRaw(baseUrl, '/health', options);

	if (res.status === 503 && data?.error?.message) {
		throw new Error(`llama.cpp server is busy/loading: ${data.error.message}`);
	}
	if (!res.ok) {
		const detail = data?.error?.message || data?.error || data?.message || res.statusText || `HTTP ${res.status}`;
		throw new Error(`Server /health failed (${res.status}): ${detail}`);
	}
	if (!data || typeof data !== 'object') {
		throw new Error(`Unexpected response from ${normalized}/health.`);
	}
	if (data.ok === false || data.status === 'error') {
		throw new Error(data.error?.message || data.error || 'llama.cpp server reported unhealthy status.');
	}
	if (data.status === 'loading model') {
		throw new Error('llama-server is still loading the model. Wait a moment and click Connect again.');
	}

	// Case 1: Native llama-viz-bridge
	if (data.source === 'ggml_cgraph' || data.mode === 'llama.cpp' || data.mode === 'bridge') {
		const health = {
			...data,
			ok: true,
			mode: 'bridge',
			raw_mode: data.mode || 'llama.cpp',
			source: data.source || 'ggml_cgraph',
			supportsGraph: true,
			supportsTensor: true,
			supportsLogitLens: true,
			shouldReplaceGraph: true,
		};
		serverCapabilitiesCache.set(normalized, health);
		return health;
	}

	// Case 2: Local mock_bridge.py replay server
	if (data.source === 'mock_replay' || data.mode === 'mock') {
		const health = {
			...data,
			ok: true,
			mode: 'mock',
			raw_mode: 'mock',
			source: 'mock_replay',
			supportsGraph: true,
			supportsTensor: true,
			supportsLogitLens: true,
			shouldReplaceGraph: true,
		};
		serverCapabilitiesCache.set(normalized, health);
		return health;
	}

	// Case 3: Standard llama.cpp `llama-server` (returns {"status":"ok"})
	const [props, modelsData] = await Promise.all([
		fetchOptionalJson(normalized, '/props', options),
		fetchOptionalJson(normalized, '/v1/models', options),
	]);

	const firstModelObj = Array.isArray(modelsData?.data) ? modelsData.data[0] : null;
	const firstOllamaModel = Array.isArray(modelsData?.models) ? modelsData.models[0] : null;
	const meta = (firstModelObj?.meta && typeof firstModelObj.meta === 'object') ? firstModelObj.meta : {};

	const modelAlias = props?.model_alias || firstModelObj?.id || firstOllamaModel?.name || null;
	const modelPath = props?.model_path || null;
	const modelName = String(modelAlias || extractBasename(modelPath) || 'llama-server').trim();
	const family = firstOllamaModel?.details?.family || '';
	const architecture = inferArchitectureName(`${modelName} ${modelPath || ''}`, family);
	const nCtx = props?.default_generation_settings?.n_ctx ?? meta.n_ctx ?? meta.n_ctx_train ?? null;
	const nLayers = meta.n_layer ?? props?.n_layers ?? null;
	const modalities = props?.modalities || firstModelObj?.architecture || null;

	const health = {
		ok: true,
		mode: 'llama-server',
		raw_mode: 'llama-server',
		source: 'llama-server',
		model_name: modelName,
		model_alias: modelAlias,
		model_path: modelPath,
		model_ftype: props?.model_ftype || meta.ftype || null,
		architecture,
		n_layers: nLayers,
		n_ctx: nCtx,
		flash_attn: true,
		modalities,
		meta,
		props,
		models: modelsData,
		supportsGraph: false,
		supportsTensor: false,
		supportsLogitLens: false,
		shouldReplaceGraph: false,
	};
	serverCapabilitiesCache.set(normalized, health);
	return health;
}

/**
 * Fetch GET /graph — returns a full llm-dataflow-skeleton JSON when connected
 * to `llama-viz-bridge` / `mock_bridge.py`, or `null` cleanly for standard
 * `llama-server` (instead of throwing 404).
 *
 * @param {string} baseUrl
 * @param {{ signal?: AbortSignal, timeoutMs?: number }} [options]
 * @returns {Promise<object | null>}
 */
export async function fetchBridgeGraph(baseUrl, options = {}) {
	const normalized = normalizeBridgeUrl(baseUrl);
	const cached = serverCapabilitiesCache.get(normalized);
	if (cached && cached.mode === 'llama-server') {
		return null;
	}

	const { res, data } = await fetchJsonRaw(normalized, '/graph', {
		timeoutMs: options.timeoutMs ?? 20000,
		signal: options.signal,
	});

	if (res.status === 404) {
		return null;
	}

	if (!res.ok) {
		const detail = data?.error?.message || data?.error || data?.message || res.statusText || `HTTP ${res.status}`;
		throw new Error(`Bridge /graph failed (${res.status}): ${detail}`);
	}

	if (!data || !data.graph || !Array.isArray(data.graph.nodes) || !data.tensors) {
		throw new Error('Bridge /graph response is not a valid llm-dataflow-skeleton JSON.');
	}
	return data;
}

/**
 * Parse a single SSE event block from `llama-viz-bridge` / `mock_bridge.py`.
 */
function dispatchBridgeSseBlock(block, callbacks, state) {
	if (!block.trim()) return;

	let eventName = 'message';
	const dataLines = [];

	const lines = block.split(/\r?\n/);
	for (const line of lines) {
		if (!line || line.startsWith(':')) continue;
		const colonIdx = line.indexOf(':');
		let field;
		let value;
		if (colonIdx === -1) {
			field = line;
			value = '';
		} else {
			field = line.slice(0, colonIdx);
			value = line.slice(colonIdx + 1);
			if (value.startsWith(' ')) value = value.slice(1);
		}

		if (field === 'event') {
			eventName = value.trim() || 'message';
		} else if (field === 'data') {
			dataLines.push(value);
		}
	}

	if (dataLines.length === 0) return;

	const rawData = dataLines.join('\n');
	let payload;
	try {
		payload = JSON.parse(rawData);
	} catch {
		payload = { raw: rawData };
	}

	switch (eventName) {
		case 'tokens':
			state.tokens = payload?.tokens ?? [];
			callbacks.onTokens?.(payload);
			break;
		case 'layer':
			state.layers.push(payload);
			callbacks.onLayer?.(payload);
			break;
		case 'generated':
			state.generated.push(payload);
			callbacks.onGenerated?.(payload);
			break;
		case 'done':
			state.done = payload;
			callbacks.onDone?.(payload);
			break;
		case 'error': {
			const err = new Error(payload?.error || payload?.message || 'Bridge inference error');
			state.error = err;
			callbacks.onError?.(err);
			break;
		}
		default:
			break;
	}
}

/**
 * Normalize `completion_probabilities` from llama-server into
 * `Array<{ token: string, prob: number, id?: number }>` (top 20, descending).
 */
function extractLlamaServerTopProbs(chunk) {
	const probEntries = Array.isArray(chunk?.completion_probabilities) ? chunk.completion_probabilities : [];
	if (!probEntries.length) return [];

	const entry = probEntries[probEntries.length - 1];
	let list = [];
	if (Array.isArray(entry?.top_probs) && entry.top_probs.length) {
		list = entry.top_probs.map((p) => ({
			id: p.id,
			token: String(p.token ?? p.tok_str ?? ''),
			prob: Number.isFinite(p.prob) ? p.prob : (Number.isFinite(p.logprob) ? Math.exp(p.logprob) : 0),
		}));
	} else if (Array.isArray(entry?.top_logprobs) && entry.top_logprobs.length) {
		list = entry.top_logprobs.map((p) => ({
			id: p.id,
			token: String(p.token ?? p.tok_str ?? ''),
			prob: Number.isFinite(p.prob) ? p.prob : (Number.isFinite(p.logprob) ? Math.exp(p.logprob) : 0),
		}));
	} else if (Array.isArray(entry?.probs) && entry.probs.length) {
		list = entry.probs.map((p) => ({
			id: p.id,
			token: String(p.tok_str ?? p.token ?? ''),
			prob: Number.isFinite(p.prob) ? p.prob : 0,
		}));
	}

	list.sort((a, b) => b.prob - a.prob);
	return list.slice(0, 20);
}

/**
 * Tokenize a prompt via standard llama-server `POST /tokenize`.
 */
async function tokenizeViaLlamaServer(normalized, prompt, signal) {
	const { res, data } = await fetchJsonRaw(normalized, '/tokenize', {
		method: 'POST',
		body: {
			content: prompt,
			add_special: true,
			with_pieces: true,
		},
		timeoutMs: 10000,
		signal,
	});

	if (!res.ok || !data || !Array.isArray(data.tokens)) {
		// Fallback to whitespace/punctuation pieces if /tokenize is disabled
		const pieces = prompt.match(/\s*[A-Za-z0-9_]+|\s*[^\sA-Za-z0-9_]/g) || [prompt];
		return pieces.map((text, pos) => ({ id: pos, text, pos }));
	}

	const decoder = new TextDecoder('utf-8');
	return data.tokens.map((item, pos) => {
		if (item && typeof item === 'object') {
			let text = '';
			if (typeof item.piece === 'string') {
				text = item.piece;
			} else if (Array.isArray(item.piece)) {
				text = decoder.decode(new Uint8Array(item.piece));
			} else if (typeof item.text === 'string') {
				text = item.text;
			} else {
				text = `#${item.id ?? pos}`;
			}
			return {
				id: Number.isFinite(item.id) ? item.id : pos,
				text,
				pos,
			};
		}
		return {
			id: Number.isFinite(item) ? item : pos,
			text: `#${item}`,
			pos,
		};
	});
}

/**
 * Stream live inference against standard `llama-server` (`POST /tokenize` +
 * `POST /completion` with `stream: true, n_probs: 20, post_sampling_probs: true`).
 */
async function runLlamaServerInference(normalized, { prompt, maxTokens, nProbs, signal }, callbacks, state) {
	const tokens = await tokenizeViaLlamaServer(normalized, prompt, signal);
	state.tokens = tokens;
	callbacks.onTokens?.({ tokens });

	const res = await fetch(`${normalized}/completion`, {
		method: 'POST',
		mode: 'cors',
		cache: 'no-store',
		headers: {
			'Content-Type': 'application/json',
			Accept: 'text/event-stream',
		},
		body: JSON.stringify({
			prompt,
			n_predict: maxTokens,
			stream: true,
			n_probs: nProbs,
			post_sampling_probs: true,
			cache_prompt: true,
		}),
		signal,
	});

	if (!res.ok) {
		let detail = res.statusText || `HTTP ${res.status}`;
		try {
			const errBody = await res.json();
			detail = errBody?.error?.message || errBody?.error || errBody?.message || detail;
		} catch {
			// ignore non-JSON error body
		}
		throw new Error(`llama-server /completion failed (${res.status}): ${detail}`);
	}

	let runningPos = tokens.length;
	let generatedText = '';

	const handleChunkBlock = (block) => {
		if (!block.trim()) return;
		const dataLines = [];
		for (const line of block.split(/\r?\n/)) {
			if (!line || line.startsWith(':')) continue;
			if (line.startsWith('data:')) {
				let v = line.slice(5);
				if (v.startsWith(' ')) v = v.slice(1);
				dataLines.push(v);
			}
		}
		if (!dataLines.length) return;
		const raw = dataLines.join('\n').trim();
		if (!raw || raw === '[DONE]') return;

		let chunk;
		try {
			chunk = JSON.parse(raw);
		} catch {
			return;
		}

		if (chunk.error) {
			const err = new Error(chunk.error?.message || String(chunk.error));
			state.error = err;
			callbacks.onError?.(err);
			return;
		}

		const topProbs = extractLlamaServerTopProbs(chunk);
		const hasToken =
			(typeof chunk.content === 'string' && chunk.content.length > 0) ||
			(Array.isArray(chunk.tokens) && chunk.tokens.length > 0) ||
			topProbs.length > 0;

		if (hasToken) {
			const tokId = Array.isArray(chunk.tokens) && chunk.tokens.length
				? chunk.tokens[0]
				: (topProbs[0]?.id ?? -1);
			const tokText = typeof chunk.content === 'string' && chunk.content.length > 0
				? chunk.content
				: (topProbs[0]?.token ?? '');
			const genPayload = {
				token: {
					id: tokId,
					text: tokText,
					pos: runningPos,
				},
				top_probs: topProbs,
			};
			runningPos += 1;
			generatedText += tokText;
			state.generated.push(genPayload);
			callbacks.onGenerated?.(genPayload);
		}
	};

	if (!res.body) {
		const fullText = await res.text();
		for (const block of fullText.split(/\r?\n\r?\n/)) {
			handleChunkBlock(block);
		}
	} else {
		const reader = res.body.getReader();
		const decoder = new TextDecoder('utf-8');
		let buffer = '';

		try {
			while (true) {
				const { value, done } = await reader.read();
				if (done) break;
				buffer += decoder.decode(value, { stream: true });

				let match;
				while ((match = /\r?\n\r?\n/.exec(buffer)) !== null) {
					const block = buffer.slice(0, match.index);
					buffer = buffer.slice(match.index + match[0].length);
					handleChunkBlock(block);
				}
			}
			buffer += decoder.decode();
			if (buffer.trim()) {
				handleChunkBlock(buffer);
			}
		} finally {
			reader.releaseLock();
		}
	}

	const donePayload = {
		ok: !state.error,
		total_tokens: runningPos,
		generated_text: generatedText,
		mode: 'llama-server',
	};
	state.done = donePayload;
	callbacks.onDone?.(donePayload);
}

/**
 * Stream live inference against either:
 *   - `llama-viz-bridge` / `mock_bridge.py` (`POST /infer` SSE)
 *   - standard `llama-server` (`POST /tokenize` + `POST /completion` SSE with top-20 probs)
 *
 * Returns a Promise resolving to `{ ok, aborted, mode, tokens, layers, generated, done }`,
 * with `.abort()` attached for cancellation alongside `AbortSignal`.
 *
 * @param {string} baseUrl
 * @param {{
 *   prompt?: string,
 *   maxTokens?: number,
 *   max_tokens?: number,
 *   logitLens?: boolean,
 *   logit_lens?: boolean,
 *   nProbs?: number,
 *   signal?: AbortSignal
 * }} [params]
 * @param {{
 *   onTokens?: (data: { tokens: Array<{ id: number, text: string, pos: number }> }) => void,
 *   onLayer?: (data: { layer: number, token_pos: number, node_stats: Record<string, object>, logit_lens?: Array<{ token: string, prob: number }> }) => void,
 *   onGenerated?: (data: { token: { id: number, text: string, pos: number }, top_probs: Array<{ token: string, prob: number, id?: number }> }) => void,
 *   onDone?: (data: { ok: boolean, total_tokens: number, generated_text: string }) => void,
 *   onError?: (err: Error) => void,
 *   signal?: AbortSignal
 * }} [callbacks]
 * @param {{ signal?: AbortSignal }} [options]
 */
export function streamBridgeInference(baseUrl, params = {}, callbacks = {}, options = {}) {
	const externalSignal = options?.signal || callbacks?.signal || params?.signal || null;
	const { controller, signal, cleanup } = createLinkedSignal(externalSignal, 0);

	const run = async () => {
		const normalized = normalizeBridgeUrl(baseUrl);
		const prompt = String(params?.prompt ?? '');
		const maxTokens = Number.isFinite(params?.maxTokens)
			? params.maxTokens
			: (Number.isFinite(params?.max_tokens) ? params.max_tokens : 1);
		const logitLens = params?.logitLens ?? params?.logit_lens ?? true;
		const nProbs = Number.isFinite(params?.nProbs) ? params.nProbs : 20;

		const state = {
			tokens: [],
			layers: [],
			generated: [],
			done: null,
			error: null,
		};

		let health = serverCapabilitiesCache.get(normalized) || null;
		try {
			if (!health) {
				health = await checkBridgeHealth(normalized, { signal });
			}

			if (health.mode === 'llama-server') {
				await runLlamaServerInference(
					normalized,
					{ prompt, maxTokens, nProbs, signal },
					callbacks,
					state
				);
				return {
					ok: !state.error,
					aborted: false,
					mode: 'llama-server',
					tokens: state.tokens,
					layers: state.layers,
					generated: state.generated,
					done: state.done,
				};
			}

			const res = await fetch(`${normalized}/infer`, {
				method: 'POST',
				mode: 'cors',
				cache: 'no-store',
				headers: {
					'Content-Type': 'application/json',
					Accept: 'text/event-stream',
				},
				body: JSON.stringify({
					prompt,
					max_tokens: maxTokens,
					logit_lens: Boolean(logitLens),
				}),
				signal,
			});

			// Graceful fallback if /infer returns 404 (plain llama-server without prior cache)
			if (res.status === 404) {
				serverCapabilitiesCache.set(normalized, {
					...(health || {}),
					ok: true,
					mode: 'llama-server',
					supportsGraph: false,
					supportsTensor: false,
					shouldReplaceGraph: false,
				});
				await runLlamaServerInference(
					normalized,
					{ prompt, maxTokens, nProbs, signal },
					callbacks,
					state
				);
				return {
					ok: !state.error,
					aborted: false,
					mode: 'llama-server',
					tokens: state.tokens,
					layers: state.layers,
					generated: state.generated,
					done: state.done,
				};
			}

			if (!res.ok) {
				let detail = res.statusText || `HTTP ${res.status}`;
				try {
					const errBody = await res.json();
					detail = errBody?.error || errBody?.message || detail;
				} catch {
					// ignore non-JSON error body
				}
				throw new Error(`Bridge /infer failed (${res.status}): ${detail}`);
			}

			if (!res.body) {
				const fullText = await res.text();
				for (const block of fullText.split(/\r?\n\r?\n/)) {
					dispatchBridgeSseBlock(block, callbacks, state);
				}
			} else {
				const reader = res.body.getReader();
				const decoder = new TextDecoder('utf-8');
				let buffer = '';

				try {
					while (true) {
						const { value, done } = await reader.read();
						if (done) break;
						buffer += decoder.decode(value, { stream: true });

						let match;
						while ((match = /\r?\n\r?\n/.exec(buffer)) !== null) {
							const block = buffer.slice(0, match.index);
							buffer = buffer.slice(match.index + match[0].length);
							dispatchBridgeSseBlock(block, callbacks, state);
						}
					}
					buffer += decoder.decode();
					if (buffer.trim()) {
						dispatchBridgeSseBlock(buffer, callbacks, state);
					}
				} finally {
					reader.releaseLock();
				}
			}

			return {
				ok: !state.error,
				aborted: false,
				mode: health.mode,
				tokens: state.tokens,
				layers: state.layers,
				generated: state.generated,
				done: state.done,
			};
		} catch (err) {
			if (err && err.name === 'AbortError') {
				return {
					ok: false,
					aborted: true,
					mode: health?.mode || 'unknown',
					tokens: state.tokens,
					layers: state.layers,
					generated: state.generated,
					done: state.done,
				};
			}
			const endpoint = health?.mode === 'llama-server' ? '/completion' : '/infer';
			const formatted = formatBridgeFetchError(err, normalized, endpoint);
			if (typeof callbacks.onError === 'function') {
				callbacks.onError(formatted);
				return {
					ok: false,
					aborted: false,
					mode: health?.mode || 'unknown',
					error: formatted,
					tokens: state.tokens,
					layers: state.layers,
					generated: state.generated,
					done: state.done,
				};
			}
			throw formatted;
		} finally {
			cleanup();
		}
	};

	const promise = run();
	promise.abort = () => controller.abort(new DOMException('Inference stream aborted', 'AbortError'));
	return promise;
}

/**
 * Query GET /tensor?node=<nodeId>&token=<pos> for detailed live tensor stats,
 * sparkline sample values, active MoE experts, and attention weights.
 *
 * Returns `null` cleanly when connected to plain `llama-server` (which does not
 * expose per-layer intermediate tensors).
 *
 * @param {string} baseUrl
 * @param {string} nodeId
 * @param {number} [tokenPos=0]
 * @param {{ signal?: AbortSignal, timeoutMs?: number }} [options]
 * @returns {Promise<object | null>}
 */
export async function fetchBridgeTensor(baseUrl, nodeId, tokenPos = 0, options = {}) {
	if (!nodeId) {
		throw new Error('fetchBridgeTensor requires a non-empty nodeId.');
	}
	const normalized = normalizeBridgeUrl(baseUrl);
	const cached = serverCapabilitiesCache.get(normalized);
	if (cached && cached.mode === 'llama-server') {
		return null;
	}

	const pos = Number.isFinite(Number(tokenPos)) ? Math.max(0, Math.trunc(Number(tokenPos))) : 0;
	const query = `?node=${encodeURIComponent(String(nodeId))}&token=${encodeURIComponent(String(pos))}`;
	const { res, data } = await fetchJsonRaw(normalized, `/tensor${query}`, options);

	if (res.status === 404 && cached?.mode === 'llama-server') {
		return null;
	}
	if (!res.ok) {
		const detail = data?.error?.message || data?.error || data?.message || res.statusText || `HTTP ${res.status}`;
		throw new Error(`Bridge /tensor failed (${res.status}): ${detail}`);
	}
	if (!data || data.ok === false) {
		throw new Error(data?.error || `Failed to fetch tensor stats for "${nodeId}".`);
	}
	return data;
}
