/**
 * Browser ES module client for `llama-viz-bridge` (both the native C++
 * llama.cpp ggml_cgraph server and the local Python mock/replay server).
 *
 * Shared HTTP + SSE contract:
 *   GET  /health
 *   GET  /graph
 *   POST /infer   (text/event-stream: tokens, layer, generated, done)
 *   GET  /tensor?node=<nodeId>&token=<pos>
 */

const DEFAULT_BRIDGE_URL = 'http://127.0.0.1:8081';
const DEFAULT_TIMEOUT_MS = 10000;

/**
 * Normalize and validate a user-entered bridge base URL.
 * Strips trailing slashes, query strings, and fragments.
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
		throw new Error(`Invalid llama-viz-bridge URL: "${trimmed}". Example: ${DEFAULT_BRIDGE_URL}`);
	}

	if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
		throw new Error(`Unsupported bridge protocol "${parsed.protocol}". Use http:// or https://.`);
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
			controller.abort(new DOMException(`Bridge request timed out after ${timeoutMs}ms`, 'TimeoutError'));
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
		return new Error(`Timed out connecting to llama-viz-bridge at ${url}${endpoint}. Is the server running?`);
	}
	const msg = err?.message || String(err);
	if (/failed to fetch|networkerror|load failed|fetch failed/i.test(msg)) {
		return new Error(
			`Could not reach llama-viz-bridge at ${url}${endpoint}. ` +
			`Verify the bridge is running and allows CORS / Private Network access.`
		);
	}
	return err instanceof Error ? err : new Error(msg);
}

async function fetchBridgeJson(baseUrl, endpoint, options = {}) {
	const normalized = normalizeBridgeUrl(baseUrl);
	const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
	const { signal, cleanup } = createLinkedSignal(options.signal, timeoutMs);

	try {
		const res = await fetch(`${normalized}${endpoint}`, {
			method: 'GET',
			mode: 'cors',
			cache: 'no-store',
			headers: {
				Accept: 'application/json',
			},
			signal,
		});

		const text = await res.text();
		let data = null;
		if (text) {
			try {
				data = JSON.parse(text);
			} catch {
				throw new Error(`Invalid JSON from ${normalized}${endpoint} (HTTP ${res.status}).`);
			}
		}

		if (!res.ok) {
			const detail = data?.error || data?.message || res.statusText || `HTTP ${res.status}`;
			throw new Error(`Bridge ${endpoint} failed (${res.status}): ${detail}`);
		}

		return data;
	} catch (err) {
		throw formatBridgeFetchError(err, normalized, endpoint);
	} finally {
		cleanup();
	}
}

/**
 * Query GET /health on the bridge server.
 *
 * @param {string} baseUrl
 * @param {{ signal?: AbortSignal, timeoutMs?: number }} [options]
 * @returns {Promise<{
 *   ok: boolean,
 *   mode: 'llama.cpp' | 'mock',
 *   model_name: string,
 *   architecture: string,
 *   n_layers: number,
 *   n_ctx: number,
 *   flash_attn: boolean,
 *   source: 'ggml_cgraph' | 'mock_replay'
 * }>}
 */
export async function checkBridgeHealth(baseUrl, options = {}) {
	const data = await fetchBridgeJson(baseUrl, '/health', options);
	if (!data || data.ok === false) {
		throw new Error(data?.error || 'llama-viz-bridge reported unhealthy status.');
	}
	return data;
}

/**
 * Fetch GET /graph — a full llm-dataflow-skeleton JSON graph.
 *
 * @param {string} baseUrl
 * @param {{ signal?: AbortSignal, timeoutMs?: number }} [options]
 * @returns {Promise<object>}
 */
export async function fetchBridgeGraph(baseUrl, options = {}) {
	const data = await fetchBridgeJson(baseUrl, '/graph', {
		timeoutMs: options.timeoutMs ?? 20000,
		signal: options.signal,
	});
	if (!data || !data.graph || !Array.isArray(data.graph.nodes) || !data.tensors) {
		throw new Error('Bridge /graph response is not a valid llm-dataflow-skeleton JSON.');
	}
	return data;
}

/**
 * Parse a single SSE event block and dispatch to the matching callback.
 */
function dispatchSseBlock(block, callbacks, state) {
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
 * Stream live inference via POST /infer (Server-Sent Events over fetch ReadableStream).
 *
 * Returns a Promise resolving to a summary object `{ ok, tokens, layers, generated, done, aborted }`,
 * with an `.abort()` method attached for convenient cancellation alongside `AbortSignal`.
 *
 * @param {string} baseUrl
 * @param {{ prompt?: string, maxTokens?: number, max_tokens?: number, logitLens?: boolean, logit_lens?: boolean, signal?: AbortSignal }} [params]
 * @param {{
 *   onTokens?: (data: { tokens: Array<{ id: number, text: string, pos: number }> }) => void,
 *   onLayer?: (data: { layer: number, token_pos: number, node_stats: Record<string, object>, logit_lens?: Array<{ token: string, prob: number }> }) => void,
 *   onGenerated?: (data: { token: { id: number, text: string, pos: number }, top_probs: Array<{ token: string, prob: number }> }) => void,
 *   onDone?: (data: { ok: boolean, total_tokens: number, generated_text: string }) => void,
 *   onError?: (err: Error) => void,
 *   signal?: AbortSignal
 * }} [callbacks]
 * @param {{ signal?: AbortSignal }} [options]
 * @returns {Promise<{ ok: boolean, aborted?: boolean, tokens: Array, layers: Array, generated: Array, done: object|null }> & { abort: () => void }}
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

		const state = {
			tokens: [],
			layers: [],
			generated: [],
			done: null,
			error: null,
		};

		try {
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
				// Fallback for environments where ReadableStream is unavailable
				const fullText = await res.text();
				const blocks = fullText.split(/\r?\n\r?\n/);
				for (const block of blocks) {
					dispatchSseBlock(block, callbacks, state);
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

						// Split on blank lines (\n\n or \r\n\r\n)
						let match;
						while ((match = /\r?\n\r?\n/.exec(buffer)) !== null) {
							const block = buffer.slice(0, match.index);
							buffer = buffer.slice(match.index + match[0].length);
							dispatchSseBlock(block, callbacks, state);
						}
					}
					buffer += decoder.decode();
					if (buffer.trim()) {
						dispatchSseBlock(buffer, callbacks, state);
					}
				} finally {
					reader.releaseLock();
				}
			}

			return {
				ok: !state.error,
				aborted: false,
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
					tokens: state.tokens,
					layers: state.layers,
					generated: state.generated,
					done: state.done,
				};
			}
			const formatted = formatBridgeFetchError(err, normalized, '/infer');
			if (typeof callbacks.onError === 'function') {
				callbacks.onError(formatted);
				return {
					ok: false,
					aborted: false,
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
 * @param {string} baseUrl
 * @param {string} nodeId
 * @param {number} [tokenPos=0]
 * @param {{ signal?: AbortSignal, timeoutMs?: number }} [options]
 * @returns {Promise<{
 *   ok: boolean,
 *   node_id: string,
 *   token_pos: number,
 *   shape: number[],
 *   dtype: string,
 *   rms: number,
 *   min: number,
 *   max: number,
 *   mean: number,
 *   sparsity: number,
 *   sample_values: number[],
 *   active_experts?: Array<{ id: number, weight: number }>,
 *   attn_weights?: { tokens: string[], scores: number[] }
 * }>}
 */
export async function fetchBridgeTensor(baseUrl, nodeId, tokenPos = 0, options = {}) {
	if (!nodeId) {
		throw new Error('fetchBridgeTensor requires a non-empty nodeId.');
	}
	const pos = Number.isFinite(Number(tokenPos)) ? Math.max(0, Math.trunc(Number(tokenPos))) : 0;
	const query = `?node=${encodeURIComponent(String(nodeId))}&token=${encodeURIComponent(String(pos))}`;
	const data = await fetchBridgeJson(baseUrl, `/tensor${query}`, options);
	if (!data || data.ok === false) {
		throw new Error(data?.error || `Failed to fetch tensor stats for "${nodeId}".`);
	}
	return data;
}
