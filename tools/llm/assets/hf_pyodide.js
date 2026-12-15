/**
 * Hugging Face URL -> Skeleton generator powered by the shared Python scripts
 * (`validate_skeleton.py` + `generate_from_hf.py`) running in-browser via Pyodide.
 *
 * Also manages local browser caching of generated skeletons.
 */

import { fetchGgufHeaderFromHuggingFace, ggufToHfConfig } from './gguf_parser.js';

const PYODIDE_INDEX_URL = 'https://cdn.jsdelivr.net/pyodide/v0.27.5/full/';
const PYODIDE_MODULE_URL = `${PYODIDE_INDEX_URL}pyodide.mjs`;
const CACHE_KEY = 'llm-viz-hf-skeleton-cache-v1';
const MAX_CACHE_ENTRIES = 10;

let pyodidePromise = null;

export function parseHfUrl(raw) {
	const text = String(raw || '').trim().replace(/[?#].*$/, '').replace(/\/+$/, '');
	if (!text) {
		throw new Error('Enter a Hugging Face model URL or repo ID (e.g. meta-llama/Llama-3.1-8B).');
	}
	let revision = 'main';
	const fullMatch = /^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/([^/]+\/[^/]+)(?:\/(?:tree|blob|resolve|raw)\/([^/]+))?/i.exec(text);
	if (fullMatch) {
		if (fullMatch[2]) revision = fullMatch[2];
		return { repoId: fullMatch[1], revision };
	}
	const repoMatch = /^([A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)?)$/.exec(text);
	if (repoMatch) {
		return { repoId: repoMatch[1], revision };
	}
	throw new Error('Unrecognized Hugging Face URL. Use https://huggingface.co/<org>/<model> or <org>/<model>.');
}

function formatPyodideError(err) {
	const raw = String((err && err.message) || err || 'Python generator error');
	const lines = raw.split('\n').map((l) => l.trim()).filter(Boolean);
	for (let i = lines.length - 1; i >= 0; i--) {
		const m = /^(?:ValueError|KeyError|TypeError|RuntimeError):\s*(.+)$/.exec(lines[i]);
		if (m) return m[1];
	}
	return lines[lines.length - 1] || raw;
}

async function ensurePyodide(onProgress) {
	if (pyodidePromise) return pyodidePromise;
	pyodidePromise = (async () => {
		onProgress?.({
			step: 'Python',
			status: 'running',
			title: 'Loading Pyodide (WebAssembly Python)',
			detail: 'Initializing in-browser Python runtime (cached by your browser after first load)…',
		});
		const mod = await import(PYODIDE_MODULE_URL);
		const pyodide = await mod.loadPyodide({ indexURL: PYODIDE_INDEX_URL });

		onProgress?.({
			step: 'Python',
			status: 'running',
			title: 'Loading shared Python scripts',
			detail: 'Fetching /tools/llm/scripts/validate_skeleton.py and /tools/llm/scripts/generate_from_hf.py',
		});

		const [validatorSrc, generatorSrc] = await Promise.all([
			fetch('/tools/llm/scripts/validate_skeleton.py', { cache: 'no-cache' }).then((r) => {
				if (!r.ok) throw new Error(`Could not load validate_skeleton.py (${r.status})`);
				return r.text();
			}),
			fetch('/tools/llm/scripts/generate_from_hf.py', { cache: 'no-cache' }).then((r) => {
				if (!r.ok) throw new Error(`Could not load generate_from_hf.py (${r.status})`);
				return r.text();
			}),
		]);

		pyodide.FS.writeFile('/validate_skeleton.py', validatorSrc);
		pyodide.FS.writeFile('/generate_from_hf.py', generatorSrc);
		await pyodide.runPythonAsync(`
import sys
if '/' not in sys.path:
    sys.path.insert(0, '/')
import validate_skeleton
import generate_from_hf
`);
		onProgress?.({
			step: 'Python',
			status: 'done',
			title: 'Python runtime ready',
			detail: 'Loaded validate_skeleton.py & generate_from_hf.py in Pyodide.',
		});
		return pyodide;
	})().catch((err) => {
		pyodidePromise = null;
		throw err;
	});
	return pyodidePromise;
}

async function fetchOptionalJson(url) {
	try {
		const res = await fetch(url);
		if (!res.ok) return null;
		return await res.json();
	} catch {
		return null;
	}
}

export async function generateFromHuggingFace(rawInput, onProgress, options = {}) {
	const { repoId, revision } = parseHfUrl(rawInput);
	const filesRead = [];

	onProgress?.({
		step: 'Fetch',
		status: 'running',
		title: `Fetching config.json from ${repoId}`,
		detail: `GET https://huggingface.co/${repoId}/resolve/${revision}/config.json`,
	});

	const configUrl = `https://huggingface.co/${repoId}/resolve/${revision}/config.json`;
	const configRes = await fetch(configUrl);
	let rawConfig = null;
	if (!configRes.ok) {
		if (configRes.status === 401 || configRes.status === 403) {
			throw new Error(`Model "${repoId}" is gated or private on Hugging Face (HTTP ${configRes.status}). Try a public model or download its config.json.`);
		}
		if (configRes.status === 404) {
			onProgress?.({
				step: 'Fetch',
				status: 'running',
				title: `No config.json in ${repoId} — checking .gguf header`,
				detail: 'Scanning repo for GGUF header metadata via HTTP Range…',
			});
			try {
				const ggufInfo = await fetchGgufHeaderFromHuggingFace(repoId);
				rawConfig = ggufToHfConfig(ggufInfo.parsed);
				filesRead.push(ggufInfo.filename || 'model.gguf (header)');
				onProgress?.({
					step: 'Fetch',
					status: 'done',
					title: `Read GGUF header (${ggufInfo.filename})`,
					detail: `Parsed ${ggufInfo.parsed?.kvParsed || 0} metadata keys from ${ggufInfo.filename} via HTTP Range.`,
				});
			} catch {
				throw new Error(`Could not find config.json or readable GGUF metadata in "${repoId}" (revision "${revision}").`);
			}
		} else {
			throw new Error(`Failed to fetch config.json from Hugging Face (HTTP ${configRes.status}).`);
		}
	} else {
		try {
			rawConfig = await configRes.json();
		} catch {
			throw new Error(`Received invalid JSON for ${repoId}/config.json.`);
		}
		if (!rawConfig || typeof rawConfig !== 'object' || Array.isArray(rawConfig)) {
			throw new Error(`Expected a JSON object in ${repoId}/config.json.`);
		}
		filesRead.push('config.json');

		onProgress?.({
			step: 'Fetch',
			status: 'done',
			title: 'Read config.json',
			detail: `Parsed ${Object.keys(rawConfig).length} top-level fields from ${repoId}/config.json`,
		});
	}

	// Optional: fetch model.safetensors.index.json to cross-check real checkpoint tensor names
	onProgress?.({
		step: 'Metadata',
		status: 'running',
		title: 'Checking optional checkpoint weight map',
		detail: `GET https://huggingface.co/${repoId}/resolve/${revision}/model.safetensors.index.json (optional)`,
	});
	const indexJson = await fetchOptionalJson(
		`https://huggingface.co/${repoId}/resolve/${revision}/model.safetensors.index.json`
	);
	let weightKeys = Array.isArray(options?.weightKeys) ? options.weightKeys : null;
	let weightShapes =
		options?.weightShapes && typeof options.weightShapes === 'object' ? options.weightShapes : null;
	if (indexJson && indexJson.weight_map && typeof indexJson.weight_map === 'object') {
		weightKeys = Object.keys(indexJson.weight_map);
		filesRead.push('model.safetensors.index.json');
		if (!weightShapes && indexJson.weight_shapes && typeof indexJson.weight_shapes === 'object') {
			weightShapes = indexJson.weight_shapes;
		}
		onProgress?.({
			step: 'Metadata',
			status: 'done',
			title: 'Read model.safetensors.index.json',
			detail: `Found ${weightKeys.length.toLocaleString()} checkpoint weight tensor names for architecture inference & cross-verification.`,
		});
	} else {
		onProgress?.({
			step: 'Metadata',
			status: 'info',
			title: 'No sharded safetensors index',
			detail: 'Proceeding with config.json (single-file or unsharded checkpoint).',
		});
	}

	const pyodide = await ensurePyodide(onProgress);

	onProgress?.({
		step: 'Generate',
		status: 'running',
		title: 'Running generate_from_hf.py in Python',
		detail: 'Building static data-flow graph, parameter shapes, and running validate_skeleton.py…',
	});

	pyodide.globals.set('_hf_repo_id', repoId);
	pyodide.globals.set('_hf_revision', revision);
	pyodide.globals.set('_hf_config_json', JSON.stringify(rawConfig));
	pyodide.globals.set('_hf_files_json', JSON.stringify(filesRead));
	pyodide.globals.set('_hf_weight_keys_json', weightKeys ? JSON.stringify(weightKeys) : '');
	pyodide.globals.set('_hf_weight_shapes_json', weightShapes ? JSON.stringify(weightShapes) : '');

	let resultJson;
	try {
		resultJson = await pyodide.runPythonAsync(`
import json
import generate_from_hf

_cfg = json.loads(_hf_config_json)
_files = json.loads(_hf_files_json)
_wkeys = json.loads(_hf_weight_keys_json) if _hf_weight_keys_json else None
_wshapes = json.loads(_hf_weight_shapes_json) if _hf_weight_shapes_json else None
_out = generate_from_hf.build_skeleton_from_hf_data(
    repo_id=_hf_repo_id,
    raw_config=_cfg,
    revision=_hf_revision,
    hf_weight_shapes=_wshapes,
    hf_weight_keys=_wkeys,
    files_read=_files,
)
json.dumps(_out)
`);
	} catch (err) {
		throw new Error(formatPyodideError(err));
	}

	const result = JSON.parse(resultJson);
	return {
		repoId,
		revision,
		filesRead,
		rawConfig,
		skeleton: result.skeleton,
		trace: result.trace,
		verification: result.verification,
		autoMapWarning: result.auto_map_warning || null,
		text: JSON.stringify(result.skeleton, null, 2),
	};
}

/* --- Local browser cache for generated skeletons ------------------ */

export function listCachedSkeletons() {
	try {
		const raw = localStorage.getItem(CACHE_KEY);
		if (!raw) return [];
		const parsed = JSON.parse(raw);
		return Array.isArray(parsed) ? parsed : [];
	} catch {
		return [];
	}
}

export function saveCachedSkeleton(entry) {
	try {
		const list = listCachedSkeletons().filter((item) => item.repoId !== entry.repoId);
		list.unshift({
			repoId: entry.repoId,
			revision: entry.revision || 'main',
			name: entry.skeleton?.model?.name || entry.repoId,
			savedAt: Date.now(),
			nodes: entry.skeleton?.graph?.nodes?.length || 0,
			edges: entry.skeleton?.graph?.edges?.length || 0,
			skeleton: entry.skeleton,
			trace: entry.trace || [],
			verification: entry.verification || null,
			autoMapWarning: entry.autoMapWarning || null,
		});
		while (list.length > MAX_CACHE_ENTRIES) list.pop();
		localStorage.setItem(CACHE_KEY, JSON.stringify(list));
		return true;
	} catch {
		// localStorage quota exceeded — try trimming older entries
		try {
			const trimmed = [entry].map((e) => ({
				repoId: e.repoId,
				revision: e.revision || 'main',
				name: e.skeleton?.model?.name || e.repoId,
				savedAt: Date.now(),
				nodes: e.skeleton?.graph?.nodes?.length || 0,
				edges: e.skeleton?.graph?.edges?.length || 0,
				skeleton: e.skeleton,
				trace: e.trace || [],
				verification: e.verification || null,
				autoMapWarning: e.autoMapWarning || null,
			}));
			localStorage.setItem(CACHE_KEY, JSON.stringify(trimmed));
			return true;
		} catch {
			return false;
		}
	}
}

export function getCachedSkeleton(repoId) {
	return listCachedSkeletons().find((item) => item.repoId === repoId) || null;
}

export function deleteCachedSkeleton(repoId) {
	try {
		const list = listCachedSkeletons().filter((item) => item.repoId !== repoId);
		localStorage.setItem(CACHE_KEY, JSON.stringify(list));
	} catch {
		// ignore
	}
}

export function clearCachedSkeletons() {
	try {
		localStorage.removeItem(CACHE_KEY);
	} catch {
		// ignore
	}
}
