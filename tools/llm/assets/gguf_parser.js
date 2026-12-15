/**
 * Zero-dependency GGUF header parser & instant JS architecture skeleton builder.
 *
 * Reads ONLY the GGUF metadata + tensor table header (via File.slice() locally
 * or HTTP Range from Hugging Face — never loading weight tensors) and builds a
 * verified `llm-dataflow-skeleton` JSON matching the live model's architecture.
 */

const textDecoder = new TextDecoder('utf-8', { fatal: false });

const GGUF_VALUE_TYPE = {
	UINT8: 0,
	INT8: 1,
	UINT16: 2,
	INT16: 3,
	UINT32: 4,
	INT32: 5,
	FLOAT32: 6,
	BOOL: 7,
	STRING: 8,
	ARRAY: 9,
	UINT64: 10,
	INT64: 11,
	FLOAT64: 12,
};

const GGML_TYPE_NAMES = {
	0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1',
	8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K',
	14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS',
	19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS',
	24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64', 29: 'IQ1_M',
	30: 'BF16',
};

const SCALAR_BYTE_SIZE = {
	0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
};

class GgufReader {
	constructor(buffer) {
		this.view = new DataView(buffer);
		this.bytes = new Uint8Array(buffer);
		this.offset = 0;
		this.length = buffer.byteLength;
	}

	remaining() {
		return this.length - this.offset;
	}

	ensure(n) {
		if (this.offset + n > this.length) {
			throw new RangeError('GGUF_TRUNCATED');
		}
	}

	readU8() { this.ensure(1); const v = this.view.getUint8(this.offset); this.offset += 1; return v; }
	readI8() { this.ensure(1); const v = this.view.getInt8(this.offset); this.offset += 1; return v; }
	readU16() { this.ensure(2); const v = this.view.getUint16(this.offset, true); this.offset += 2; return v; }
	readI16() { this.ensure(2); const v = this.view.getInt16(this.offset, true); this.offset += 2; return v; }
	readU32() { this.ensure(4); const v = this.view.getUint32(this.offset, true); this.offset += 4; return v; }
	readI32() { this.ensure(4); const v = this.view.getInt32(this.offset, true); this.offset += 4; return v; }
	readF32() { this.ensure(4); const v = this.view.getFloat32(this.offset, true); this.offset += 4; return v; }
	readF64() { this.ensure(8); const v = this.view.getFloat64(this.offset, true); this.offset += 8; return v; }
	readU64() { this.ensure(8); const v = Number(this.view.getBigUint64(this.offset, true)); this.offset += 8; return v; }
	readI64() { this.ensure(8); const v = Number(this.view.getBigInt64(this.offset, true)); this.offset += 8; return v; }

	readString() {
		const len = this.readU64();
		if (len < 0 || len > 32 * 1024 * 1024) {
			throw new Error(`Invalid GGUF string length: ${len}`);
		}
		this.ensure(len);
		const slice = this.bytes.subarray(this.offset, this.offset + len);
		this.offset += len;
		return textDecoder.decode(slice);
	}

	readScalar(vtype) {
		switch (vtype) {
			case GGUF_VALUE_TYPE.UINT8: return this.readU8();
			case GGUF_VALUE_TYPE.INT8: return this.readI8();
			case GGUF_VALUE_TYPE.UINT16: return this.readU16();
			case GGUF_VALUE_TYPE.INT16: return this.readI16();
			case GGUF_VALUE_TYPE.UINT32: return this.readU32();
			case GGUF_VALUE_TYPE.INT32: return this.readI32();
			case GGUF_VALUE_TYPE.FLOAT32: return this.readF32();
			case GGUF_VALUE_TYPE.BOOL: return this.readU8() !== 0;
			case GGUF_VALUE_TYPE.STRING: return this.readString();
			case GGUF_VALUE_TYPE.UINT64: return this.readU64();
			case GGUF_VALUE_TYPE.INT64: return this.readI64();
			case GGUF_VALUE_TYPE.FLOAT64: return this.readF64();
			default:
				throw new Error(`Unsupported GGUF value type: ${vtype}`);
		}
	}

	readValue(vtype, key) {
		if (vtype !== GGUF_VALUE_TYPE.ARRAY) {
			return this.readScalar(vtype);
		}
		const elemType = this.readU32();
		const len = this.readU64();
		if (len < 0 || len > 50_000_000) {
			throw new Error(`Invalid GGUF array length (${len}) for ${key}`);
		}
		const isHuge = len > 128;
		if (isHuge) {
			if (elemType === GGUF_VALUE_TYPE.STRING) {
				for (let i = 0; i < len; i++) {
					const sl = this.readU64();
					this.ensure(sl);
					this.offset += sl;
				}
			} else if (elemType === GGUF_VALUE_TYPE.ARRAY) {
				for (let i = 0; i < len; i++) this.readValue(GGUF_VALUE_TYPE.ARRAY, key);
			} else {
				const sz = SCALAR_BYTE_SIZE[elemType];
				if (!sz) throw new Error(`Unsupported GGUF array element type: ${elemType}`);
				this.ensure(sz * len);
				this.offset += sz * len;
			}
			return { __arrayLength: len, elemType };
		}
		const arr = [];
		for (let i = 0; i < len; i++) {
			arr.push(this.readValue(elemType, key));
		}
		return arr;
	}
}

/**
 * Parse a GGUF header (v2/v3) from an ArrayBuffer.
 * Truncated buffers (e.g. partial HTTP Range fetches) return all parsed KV
 * metadata cleanly with `truncated: true` rather than throwing.
 *
 * @param {ArrayBuffer} arrayBuffer
 * @returns {{
 *   version: number,
 *   tensorCount: number,
 *   kvCount: number,
 *   kvParsed: number,
 *   metadata: Record<string, any>,
 *   tensors: Array<{ name: string, dims: number[], type: number, typeName: string }>,
 *   truncated: boolean,
 *   headerEndOffset: number | null
 * }}
 */
export function parseGgufHeader(arrayBuffer) {
	if (!(arrayBuffer instanceof ArrayBuffer) || arrayBuffer.byteLength < 24) {
		throw new Error('Buffer is too small to be a valid GGUF header.');
	}
	const r = new GgufReader(arrayBuffer);
	const magic = textDecoder.decode(r.bytes.subarray(0, 4));
	r.offset = 4;
	if (magic !== 'GGUF') {
		throw new Error(`Not a GGUF file (magic="${magic}").`);
	}

	const version = r.readU32();
	if (version < 2 || version > 3) {
		throw new Error(`Unsupported GGUF version: ${version}. Expected v2 or v3.`);
	}
	const tensorCount = r.readU64();
	const kvCount = r.readU64();

	const metadata = {};
	const tensors = [];
	let kvParsed = 0;
	let truncated = false;
	let headerEndOffset = null;

	try {
		for (let i = 0; i < kvCount; i++) {
			const key = r.readString();
			const vtype = r.readU32();
			const val = r.readValue(vtype, key);
			if (val && typeof val === 'object' && !Array.isArray(val) && Number.isFinite(val.__arrayLength)) {
				metadata[`${key}_count`] = val.__arrayLength;
			} else {
				metadata[key] = val;
			}
			kvParsed += 1;
		}
		for (let t = 0; t < tensorCount; t++) {
			const name = r.readString();
			const nd = r.readU32();
			const dims = [];
			for (let d = 0; d < nd; d++) {
				dims.push(r.readU64());
			}
			const ttype = r.readU32();
			r.readU64(); // byte offset in data section
			tensors.push({
				name,
				dims,
				type: ttype,
				typeName: GGML_TYPE_NAMES[ttype] || `T${ttype}`,
			});
		}
		headerEndOffset = r.offset;
	} catch (err) {
		if (err instanceof RangeError && err.message === 'GGUF_TRUNCATED') {
			truncated = true;
		} else {
			throw err;
		}
	}

	return {
		version,
		tensorCount,
		kvCount,
		kvParsed,
		metadata,
		tensors,
		truncated,
		headerEndOffset,
	};
}

/**
 * Read only the header bytes of a local `.gguf` File object via `file.slice()`.
 * Escalates slice size only up to 32 MB if large tokenizer arrays push tensor
 * descriptors past 512 KB, never reading weight tensor bytes.
 *
 * @param {File} file
 * @returns {Promise<ReturnType<typeof parseGgufHeader>>}
 */
export async function readGgufHeaderFromFile(file) {
	if (!file || typeof file.slice !== 'function') {
		throw new Error('Expected a valid local .gguf File object.');
	}
	const sliceSizes = [
		512 * 1024,
		4 * 1024 * 1024,
		16 * 1024 * 1024,
		32 * 1024 * 1024,
	];
	let lastParsed = null;
	for (const maxBytes of sliceSizes) {
		const end = Math.min(file.size, maxBytes);
		const buf = await file.slice(0, end).arrayBuffer();
		const parsed = parseGgufHeader(buf);
		lastParsed = parsed;
		if (!parsed.truncated || end >= file.size) {
			return parsed;
		}
	}
	return lastParsed;
}

/**
 * Fetch only the `.gguf` header prefix (first ~256 KB via Range) plus Hugging Face
 * API model GGUF metadata for a GGUF repo (`org/model-GGUF`), avoiding downloading weights.
 *
 * @param {string} repoId
 * @param {string} [filenameHint]
 * @param {{ signal?: AbortSignal, timeoutMs?: number }} [options]
 */
export async function fetchGgufHeaderFromHuggingFace(repoId, filenameHint = '', options = {}) {
	const cleanRepo = String(repoId || '').trim().replace(/:[^/\s]+$/, '');
	if (!cleanRepo || !cleanRepo.includes('/')) {
		throw new Error(`Invalid GGUF Hugging Face repo ID: "${repoId}"`);
	}
	const timeoutMs = options.timeoutMs ?? 6000;
	const ctrl = new AbortController();
	const timer = setTimeout(() => ctrl.abort(new DOMException('Timeout', 'TimeoutError')), timeoutMs);
	const onExtAbort = () => ctrl.abort(options.signal.reason);
	if (options.signal) {
		if (options.signal.aborted) ctrl.abort(options.signal.reason);
		else options.signal.addEventListener('abort', onExtAbort, { once: true });
	}

	try {
		const apiRes = await fetch(`https://huggingface.co/api/models/${cleanRepo}`, {
			signal: ctrl.signal,
			cache: 'no-store',
		});
		if (!apiRes.ok) {
			throw new Error(`HF model API returned HTTP ${apiRes.status} for ${cleanRepo}`);
		}
		const apiData = await apiRes.json();
		const siblings = Array.isArray(apiData?.siblings) ? apiData.siblings : [];
		const ggufFiles = siblings
			.map((s) => String(s?.rfilename || ''))
			.filter((name) => /\.gguf$/i.test(name));

		let chosenFile = '';
		const hintBase = String(filenameHint || '').trim().split(/[\\/]/).pop().toLowerCase();
		if (hintBase && ggufFiles.some((f) => f.toLowerCase() === hintBase || f.split('/').pop().toLowerCase() === hintBase)) {
			chosenFile = ggufFiles.find((f) => f.toLowerCase() === hintBase || f.split('/').pop().toLowerCase() === hintBase) || '';
		}
		if (!chosenFile && ggufFiles.length > 0) {
			chosenFile = ggufFiles.find((f) => /q8_0|q4_k_m|f16/i.test(f)) || ggufFiles[0];
		}

		let parsed = {
			version: 3,
			tensorCount: Number(apiData?.gguf?.total || 0),
			kvCount: 0,
			kvParsed: 0,
			metadata: {},
			tensors: [],
			truncated: true,
			headerEndOffset: null,
		};

		if (chosenFile) {
			try {
				const rangeRes = await fetch(`https://huggingface.co/${cleanRepo}/resolve/main/${chosenFile}`, {
					headers: { Range: 'bytes=0-262143' },
					signal: ctrl.signal,
				});
				if (rangeRes.ok) {
					const buf = await rangeRes.arrayBuffer();
					parsed = parseGgufHeader(buf);
				}
			} catch {
				// Fall back to apiData.gguf metadata below if Range request is blocked
			}
		}

		// Merge HF API `gguf` metadata summary cleanly if header KV was truncated before all keys
		const hfGguf = (apiData?.gguf && typeof apiData.gguf === 'object') ? apiData.gguf : {};
		if (hfGguf.architecture && !parsed.metadata['general.architecture']) {
			parsed.metadata['general.architecture'] = hfGguf.architecture;
		}
		if (Number.isFinite(Number(hfGguf.context_length))) {
			const arch = parsed.metadata['general.architecture'] || hfGguf.architecture || 'llama';
			if (parsed.metadata[`${arch}.context_length`] == null) {
				parsed.metadata[`${arch}.context_length`] = Number(hfGguf.context_length);
			}
		}
		if (Number.isFinite(Number(hfGguf.total)) && !parsed.tensorCount) {
			parsed.tensorCount = Number(hfGguf.total);
		}

		if (!parsed.metadata['general.architecture'] && parsed.kvParsed === 0) {
			throw new Error(`Could not extract GGUF header metadata from ${cleanRepo}`);
		}

		return {
			repoId: cleanRepo,
			filename: chosenFile || `${cleanRepo.split('/').pop()}.gguf`,
			url: chosenFile ? `https://huggingface.co/${cleanRepo}/resolve/main/${chosenFile}` : `https://huggingface.co/${cleanRepo}`,
			parsed,
		};
	} finally {
		clearTimeout(timer);
		if (options.signal) options.signal.removeEventListener('abort', onExtAbort);
	}
}

function getArchValue(metadata, arch, suffix, fallback = undefined) {
	const prefixes = [arch, 'llama', 'gemma4', 'gemma3', 'gemma2', 'gemma', 'qwen3', 'qwen2', 'deepseek2', 'mamba2', 'mamba'];
	for (const pfx of prefixes) {
		if (!pfx) continue;
		const key = `${pfx}.${suffix}`;
		if (metadata[key] !== undefined) return metadata[key];
	}
	return fallback;
}

/**
 * Convert parsed GGUF header metadata (+ tensor names) and optional live server
 * health metadata into a normalized config object for skeleton generation.
 *
 * @param {ReturnType<typeof parseGgufHeader>} parsed
 * @param {object | null} [serverHealth]
 */
export function ggufToHfConfig(parsed, serverHealth = null) {
	const md = parsed?.metadata || {};
	const tensors = Array.isArray(parsed?.tensors) ? parsed.tensors : [];
	const tensorNames = new Set(tensors.map((t) => String(t.name || '')));
	const srvMeta = (serverHealth?.meta && typeof serverHealth.meta === 'object') ? serverHealth.meta : {};

	const archRaw = String(md['general.architecture'] || serverHealth?.architecture || 'llama').toLowerCase();
	const modelName = String(
		md['general.name'] ||
		serverHealth?.model_alias ||
		serverHealth?.model_name ||
		archRaw
	).trim();

	const hiddenSize = Number(getArchValue(md, archRaw, 'embedding_length', srvMeta.n_embd || 1024));
	const numLayers = Number(getArchValue(md, archRaw, 'block_count', srvMeta.n_layer || 12));
	const interSize = Number(getArchValue(md, archRaw, 'feed_forward_length', hiddenSize * 4));
	const numHeads = Number(getArchValue(md, archRaw, 'attention.head_count', Math.max(1, Math.round(hiddenSize / 64))));
	const numKvHeads = Number(getArchValue(md, archRaw, 'attention.head_count_kv', numHeads));
	const explicitHeadDim = getArchValue(md, archRaw, 'attention.key_length', getArchValue(md, archRaw, 'attention.value_length'));
	const headDim = Number(explicitHeadDim || Math.max(32, Math.floor(hiddenSize / Math.max(1, numHeads))));

	const slidingWindow = getArchValue(md, archRaw, 'attention.sliding_window');
	const maxPos = getArchValue(md, archRaw, 'context_length', serverHealth?.n_ctx ?? srvMeta.n_ctx_train ?? 2048);
	const vocabSize = Number(
		md['tokenizer.ggml.tokens_count'] ||
		(Array.isArray(md['tokenizer.ggml.tokens']) ? md['tokenizer.ggml.tokens'].length : 0) ||
		getArchValue(md, archRaw, 'vocab_size', srvMeta.n_vocab || 32000)
	);
	const ropeTheta = getArchValue(md, archRaw, 'rope.freq_base', 10000);
	const ropeDims = getArchValue(md, archRaw, 'rope.dimension_count');
	const partialRot = (ropeDims && headDim) ? Number((Number(ropeDims) / headDim).toFixed(4)) : undefined;
	const rmsEps = getArchValue(md, archRaw, 'attention.layer_norm_rms_epsilon', 1e-6);
	const softcap = getArchValue(md, archRaw, 'final_logit_softcapping');

	// Tensor-level inspection (when tensor table was parsed)
	const hasQNorm = tensors.some((t) => /attn_q_norm|q_norm/.test(t.name));
	const hasKNorm = tensors.some((t) => /attn_k_norm|k_norm/.test(t.name));
	const hasPostAttnNorm = tensors.some((t) => /post_attention_norm|post_attn_norm/.test(t.name));
	const hasPostFfnNorm = tensors.some((t) => /post_ffw_norm|post_ffn_norm/.test(t.name));
	const hasOutputWeight = tensorNames.has('output.weight');
	const hasVisionTensors = tensors.some((t) => /^(v\.|mm\.|vision\.)/.test(t.name));
	const hasAudioTensors = tensors.some((t) => /^(a\.|audio\.)/.test(t.name));

	const qkNorm = Boolean(
		hasQNorm ||
		hasKNorm ||
		/gemma3|gemma4|qwen3|ergo|llama4/.test(archRaw)
	);
	const sandwichNorm = Boolean(
		hasPostAttnNorm ||
		hasPostFfnNorm ||
		/gemma2|gemma3|gemma4/.test(archRaw)
	);
	const tieWordEmbeddings = tensors.length > 0
		? !hasOutputWeight
		: Boolean(/gemma|gpt2/.test(archRaw));

	const numExperts = Number(getArchValue(md, archRaw, 'expert_count', 0));
	const expertsPerTok = Number(getArchValue(md, archRaw, 'expert_used_count', numExperts > 0 ? 2 : 0));
	const moeInter = Number(getArchValue(md, archRaw, 'expert_feed_forward_length', interSize));
	const sharedInter = Number(getArchValue(md, archRaw, 'expert_shared_feed_forward_length', 0));
	const firstDense = Number(getArchValue(md, archRaw, 'leading_dense_block_count', 0));
	const qLoraRank = Number(getArchValue(md, archRaw, 'attention.q_lora_rank', 0));
	const kvLoraRank = Number(getArchValue(md, archRaw, 'attention.kv_lora_rank', 0));

	// Mamba / SSM keys
	const stateSize = Number(getArchValue(md, archRaw, 'ssm.state_size', 0));
	const convKernel = Number(getArchValue(md, archRaw, 'ssm.conv_kernel', 4));
	const ssmInner = Number(getArchValue(md, archRaw, 'ssm.inner_size', hiddenSize * 2));
	const ssmGroups = Number(getArchValue(md, archRaw, 'ssm.group_count', 1));

	let globalEveryN = Number(getArchValue(md, archRaw, 'attention.global_interval', 0));
	if (!globalEveryN && slidingWindow && Number(slidingWindow) > 0) {
		if (/gemma4|gemma3/.test(archRaw)) globalEveryN = 6;
		else if (/llama4|ergo/.test(archRaw)) globalEveryN = 4;
	}
	const globalNope = /ergo|llama4/.test(archRaw);

	let hiddenAct = 'silu';
	if (/gemma|gpt2|bert/.test(archRaw)) hiddenAct = 'gelu';
	else if (/ergo/.test(archRaw)) hiddenAct = 'relu2';

	const cfg = {
		name: modelName,
		model_type: archRaw,
		hidden_size: hiddenSize,
		num_hidden_layers: numLayers,
		intermediate_size: interSize,
		num_attention_heads: numHeads,
		num_key_value_heads: numKvHeads,
		head_dim: headDim,
		vocab_size: vocabSize,
		max_position_embeddings: Number(maxPos),
		rms_norm_eps: Number(rmsEps),
		hidden_act: hiddenAct,
		qk_norm: qkNorm,
		sandwich_norm: sandwichNorm,
		tie_word_embeddings: tieWordEmbeddings,
		uses_rope: archRaw !== 'gpt2' && !/mamba/.test(archRaw),
	};

	if (Number.isFinite(Number(ropeTheta)) && Number(ropeTheta) > 0 && cfg.uses_rope) {
		cfg.rope_theta = Number(ropeTheta);
	}
	if (partialRot && partialRot > 0 && partialRot < 1) {
		cfg.partial_rotary_factor = partialRot;
	}
	if (Number.isFinite(Number(slidingWindow)) && Number(slidingWindow) > 0) {
		cfg.sliding_window = Number(slidingWindow);
	}
	if (globalEveryN > 1) cfg.global_attention_every_n_layers = globalEveryN;
	if (globalNope) cfg.global_nope = true;
	if (Number.isFinite(Number(softcap)) && Number(softcap) > 0) cfg.final_logit_softcapping = Number(softcap);
	if (numExperts > 1) {
		cfg.num_local_experts = numExperts;
		cfg.num_experts_per_tok = Math.max(1, expertsPerTok);
		cfg.moe_intermediate_size = moeInter;
		if (sharedInter > 0) {
			cfg.n_shared_experts = 1;
			cfg.shared_expert_intermediate_size = sharedInter;
		}
		if (firstDense > 0) cfg.first_k_dense_replace = firstDense;
	}
	if (qLoraRank > 0) cfg.q_lora_rank = qLoraRank;
	if (kvLoraRank > 0) cfg.kv_lora_rank = kvLoraRank;
	if (stateSize > 0 || /mamba/.test(archRaw)) {
		cfg.state_size = stateSize || 128;
		cfg.conv_kernel = convKernel;
		cfg.expand = Math.max(1, Math.round(ssmInner / Math.max(1, hiddenSize)));
		cfg.n_groups = ssmGroups;
	}

	const mods = serverHealth?.modalities || {};
	if (hasVisionTensors || mods.vision) {
		const vHidden = Math.max(256, Math.min(1152, hiddenSize >= 2048 ? 1152 : 768));
		cfg.vision_config = {
			hidden_size: vHidden,
			num_hidden_layers: hiddenSize >= 2048 ? 24 : 12,
			num_attention_heads: Math.max(4, Math.floor(vHidden / 64)),
			intermediate_size: vHidden * 4,
			patch_size: 16,
		};
	}
	if (hasAudioTensors || mods.audio) {
		const aHidden = Math.max(256, Math.min(1536, hiddenSize >= 2048 ? 1536 : 512));
		cfg.audio_config = {
			hidden_size: aHidden,
			num_hidden_layers: 12,
			num_attention_heads: Math.max(4, Math.floor(aHidden / 128)),
			intermediate_size: aHidden * 4,
			num_mel_bins: 128,
		};
	}

	const ftype = md['general.file_type'];
	const firstQuant = tensors.find((t) => /weight$/.test(t.name) && t.type !== 0);
	cfg.quant_type = serverHealth?.model_ftype || firstQuant?.typeName || (ftype !== undefined ? `GGUF-${ftype}` : 'GGUF');
	if (parsed?.tensorCount) cfg.gguf_tensor_count = parsed.tensorCount;
	if (md['general.size_label']) cfg.size_label = String(md['general.size_label']);
	cfg.gguf_truncated = Boolean(parsed?.truncated);

	return cfg;
}

/**
 * Fallback config synthesized from live `llama-server` `/v1/models` + `/props`
 * metadata when HF Range fetch is unavailable (offline) and no local `.gguf`
 * file was explicitly selected yet.
 *
 * @param {object} health
 */
export function serverMetaToHfConfig(health) {
	const meta = (health?.meta && typeof health.meta === 'object') ? health.meta : {};
	const modelName = String(health?.model_alias || health?.model_name || 'llama-server').trim();
	const archRaw = String(health?.architecture || 'llama').toLowerCase();
	const nEmbd = Number(meta.n_embd || 1024);
	const nVocab = Number(meta.n_vocab || 32000);
	const nCtx = Number(health?.n_ctx ?? meta.n_ctx_train ?? meta.n_ctx ?? 4096);
	const nParams = Number(meta.n_params || 0);

	const headDim = /gemma3|gemma4/.test(archRaw) ? 256 : 128;
	const numHeads = Math.max(2, Math.round(nEmbd / Math.min(128, nEmbd >= 512 ? 128 : 32)));
	const numKvHeads = Math.max(1, Math.min(numHeads, numHeads >= 8 ? Math.floor(numHeads / 4) : Math.max(1, Math.floor(numHeads / 2))));
	const interSize = Math.round((nEmbd * 4) / 64) * 64 || nEmbd * 4;

	// Estimate layer count from non-embedding parameter budget
	let estLayers = Number(health?.n_layers || meta.n_layer || 0);
	if (!estLayers && nParams > 0) {
		const embParams = nEmbd * nVocab * (/gemma|gpt2/.test(archRaw) ? 1 : 2);
		const perLayer = 4 * nEmbd * (numHeads * headDim / nEmbd > 1 ? headDim * numHeads : nEmbd) + 3 * nEmbd * interSize;
		const rem = Math.max(perLayer * 4, nParams - embParams);
		estLayers = Math.max(4, Math.min(96, Math.round(rem / Math.max(1, perLayer))));
	}
	if (!estLayers) estLayers = nEmbd <= 256 ? 8 : (nEmbd <= 1024 ? 16 : 32);

	const cfg = {
		name: modelName,
		model_type: archRaw,
		hidden_size: nEmbd,
		num_hidden_layers: estLayers,
		intermediate_size: interSize,
		num_attention_heads: numHeads,
		num_key_value_heads: numKvHeads,
		head_dim: headDim,
		vocab_size: nVocab,
		max_position_embeddings: nCtx,
		rms_norm_eps: 1e-6,
		hidden_act: /gemma|gpt2/.test(archRaw) ? 'gelu' : 'silu',
		qk_norm: /gemma3|gemma4|qwen3|llama4/.test(archRaw),
		sandwich_norm: /gemma2|gemma3|gemma4/.test(archRaw),
		tie_word_embeddings: /gemma|gpt2/.test(archRaw) || nEmbd <= 512,
		uses_rope: archRaw !== 'gpt2' && !/mamba/.test(archRaw),
		quant_type: health?.model_ftype || meta.ftype || 'GGUF',
		estimated_from_server_meta: true,
	};

	if (cfg.uses_rope) {
		cfg.rope_theta = /gemma3|gemma4/.test(archRaw) ? 1000000 : 10000;
	}
	if (/gemma3|gemma4/.test(archRaw)) {
		cfg.sliding_window = 512;
		if (estLayers >= 6) cfg.global_attention_every_n_layers = 6;
	}
	if (/mamba/.test(archRaw)) {
		cfg.state_size = 128;
		cfg.expand = 2;
		cfg.conv_kernel = 4;
		cfg.n_groups = 1;
	}
	const mods = health?.modalities || {};
	if (mods.vision) {
		const vHidden = Math.max(256, Math.min(1152, nEmbd >= 2048 ? 1152 : 768));
		cfg.vision_config = {
			hidden_size: vHidden,
			num_hidden_layers: nEmbd >= 2048 ? 24 : 12,
			num_attention_heads: Math.max(4, Math.floor(vHidden / 64)),
			intermediate_size: vHidden * 4,
			patch_size: 16,
		};
	}
	if (mods.audio) {
		const aHidden = Math.max(256, Math.min(1536, nEmbd >= 2048 ? 1536 : 512));
		cfg.audio_config = {
			hidden_size: aHidden,
			num_hidden_layers: 12,
			num_attention_heads: Math.max(4, Math.floor(aHidden / 128)),
			intermediate_size: aHidden * 4,
			num_mel_bins: 128,
		};
	}
	return cfg;
}

function fmtCompact(n) {
	if (!Number.isFinite(n) || n <= 0) return '—';
	if (n >= 1000000) {
		const mBin = n / 1048576;
		if (Math.abs(mBin - Math.round(mBin)) < 0.01) return `${Math.round(mBin)}M`;
		return `${Number((n / 1e6).toFixed(1))}M`;
	}
	if (n >= 1024 && Math.abs((n / 1024) - Math.round(n / 1024)) < 0.01) {
		return `${Math.round(n / 1024)}K`;
	}
	return n.toLocaleString();
}

/**
 * Pure-JS instant generator producing a validated `llm-dataflow-skeleton` JSON
 * from any normalized config object (parsed `.gguf` header or server metadata).
 *
 * @param {string} modelName
 * @param {object} cfg
 * @param {object} [sourceMeta]
 */
export function buildSkeletonFromConfigJS(modelName, cfg, sourceMeta = {}) {
	const name = String(modelName || cfg?.name || 'Model').trim();
	const arch = String(cfg?.model_type || 'llama').toLowerCase();
	const H = Math.max(16, Number(cfg?.hidden_size || 1024));
	const L = Math.max(1, Number(cfg?.num_hidden_layers || 12));
	const I = Math.max(32, Number(cfg?.intermediate_size || H * 4));
	const Q_HEADS = Math.max(1, Number(cfg?.num_attention_heads || 8));
	const KV_HEADS = Math.max(1, Number(cfg?.num_key_value_heads || Q_HEADS));
	const HEAD_DIM = Math.max(16, Number(cfg?.head_dim || Math.floor(H / Q_HEADS)));
	const VOCAB = Math.max(100, Number(cfg?.vocab_size || 32000));
	const T_TEXT = 12;

	const tensors = {};
	const nodes = [];
	const edges = [];

	const tensor = (id, shape, role, label) => {
		tensors[id] = { shape, dtype: cfg?.quant_type || 'float16', role, label };
		return id;
	};
	const param = (nameId, shape) => tensor(`param.${nameId}`, shape, 'parameter', nameId);
	const node = (id, op, label, inputs, output, section, layer, attrs = {}) => {
		nodes.push({ id, op, label, inputs, output, section, layer, attrs });
		return id;
	};
	const edge = (from, to, tid, kind = 'data') => {
		edges.push({ from, to, tensor: tid, kind });
	};

	// Input tokens & embedding
	const tokIds = tensor('input.tokens', [T_TEXT], 'input', 'Input token ids');
	const wEmb = param('model.embed_tokens.weight', [VOCAB, H]);
	const embOut = tensor('embed.tok.out', [T_TEXT, H], 'activation', 'Token embeddings');
	const embNode = node('embed.lookup', 'embedding_lookup', 'Token embedding', [tokIds], embOut, 'embedding', -1, {
		weight: wEmb,
		vocab_size: VOCAB,
		embedding_dim: H,
	});

	let streamT = embOut;
	let streamNode = embNode;
	let T_SEQ = T_TEXT;
	const modalInputs = [streamT];
	const modalNodes = [streamNode];

	// Learned absolute position embeddings (GPT-2 / non-RoPE)
	if (cfg?.uses_rope === false && !/mamba/.test(arch)) {
		const blockSize = Number(cfg?.max_position_embeddings || 1024);
		const wPos = param('model.wpe.weight', [blockSize, H]);
		const posIds = tensor('input.positions', [T_TEXT], 'input', 'Position ids');
		const posOut = tensor('embed.pos.out', [T_TEXT, H], 'activation', 'Position embeddings');
		const posNode = node('embed.position_lookup', 'embedding_lookup', 'Position embedding lookup', [posIds], posOut, 'embedding', -1, {
			weight: wPos,
			block_size: blockSize,
			embedding_dim: H,
		});
		const sumOut = tensor('embed.add.out', [T_TEXT, H], 'activation', 'Token + position sum');
		const addNode = node('embed.add', 'add', 'Embedding add', [embOut, posOut], sumOut, 'embedding', -1);
		edge(embNode, addNode, embOut, 'data');
		edge(posNode, addNode, posOut, 'data');
		streamT = sumOut;
		streamNode = addNode;
	}

	// Optional Vision encoder branch
	const hasVision = Boolean(cfg?.vision_config);
	const hasAudio = Boolean(cfg?.audio_config);
	if (hasVision) {
		const vc = cfg.vision_config;
		const VH = Number(vc.hidden_size || 768);
		const VI = Number(vc.intermediate_size || VH * 4);
		const V_HEADS = Number(vc.num_attention_heads || 12);
		const V_HDIM = Math.floor(VH / V_HEADS);
		const PATCH = Number(vc.patch_size || 16);
		const IMG_PX = PATCH * 16;
		const N_PATCHES = 16 * 16;
		const T_VIS = Math.max(4, Math.floor(N_PATCHES / 4));
		const pixIn = tensor('input.pixels', [3, IMG_PX, IMG_PX], 'input', 'Image pixels');
		const wPatch = param('vision_tower.patch_embed.weight', [VH, 3, PATCH, PATCH]);
		const patchOut = tensor('vision.patch.out', [N_PATCHES, VH], 'activation', 'Patch embeddings');
		let vNode = node('vision.patch_embed', 'patch_embed', 'Patch embedding', [pixIn], patchOut, 'vision', -2, {
			weight: wPatch,
			patch_size: PATCH,
			stride: PATCH,
			padding: 0,
		});
		let vT = patchOut;

		const vNormW = param('vision_tower.norm1.weight', [VH]);
		const vNormOut = tensor('vision.norm1.out', [N_PATCHES, VH], 'activation', 'ViT attn norm');
		const vNormN = node('vision.pre_attn', 'rmsnorm', 'ViT pre-attn norm', [vT], vNormOut, 'vision', -2, { weight: vNormW, epsilon: 1e-6 });
		edge(vNode, vNormN, vT, 'data');

		const vqW = param('vision_tower.q_proj.weight', [VH, VH]);
		const vkW = param('vision_tower.k_proj.weight', [VH, VH]);
		const vvW = param('vision_tower.v_proj.weight', [VH, VH]);
		const vqOut = tensor('vision.q.out', [N_PATCHES, VH], 'activation', 'ViT Q');
		const vkOut = tensor('vision.k.out', [N_PATCHES, VH], 'activation', 'ViT K');
		const vvOut = tensor('vision.v.out', [N_PATCHES, VH], 'activation', 'ViT V');
		const vqN = node('vision.q_proj', 'linear', 'ViT Q projection', [vNormOut], vqOut, 'vision', -2, { weight: vqW });
		const vkN = node('vision.k_proj', 'linear', 'ViT K projection', [vNormOut], vkOut, 'vision', -2, { weight: vkW });
		const vvN = node('vision.v_proj', 'linear', 'ViT V projection', [vNormOut], vvOut, 'vision', -2, { weight: vvW });
		edge(vNormN, vqN, vNormOut, 'data');
		edge(vNormN, vkN, vNormOut, 'data');
		edge(vNormN, vvN, vNormOut, 'data');

		const vqh = tensor('vision.qh.out', [V_HEADS, N_PATCHES, V_HDIM], 'activation', 'ViT Q heads');
		const vkh = tensor('vision.kh.out', [V_HEADS, N_PATCHES, V_HDIM], 'activation', 'ViT K heads');
		const vvh = tensor('vision.vh.out', [V_HEADS, N_PATCHES, V_HDIM], 'activation', 'ViT V heads');
		const vqhN = node('vision.q_heads', 'reshape_heads', 'ViT Q heads', [vqOut], vqh, 'vision', -2, { heads: V_HEADS, head_dim: V_HDIM });
		const vkhN = node('vision.k_heads', 'reshape_heads', 'ViT K heads', [vkOut], vkh, 'vision', -2, { heads: V_HEADS, head_dim: V_HDIM });
		const vvhN = node('vision.v_heads', 'reshape_heads', 'ViT V heads', [vvOut], vvh, 'vision', -2, { heads: V_HEADS, head_dim: V_HDIM });
		edge(vqN, vqhN, vqOut, 'data');
		edge(vkN, vkhN, vkOut, 'data');
		edge(vvN, vvhN, vvOut, 'data');

		const vqk = tensor('vision.qk.out', [V_HEADS, N_PATCHES, N_PATCHES], 'activation', 'ViT QKᵀ');
		const vqkN = node('vision.qk_dot', 'qk_dot', 'ViT QKᵀ', [vqh, vkh], vqk, 'vision', -2);
		edge(vqhN, vqkN, vqh, 'data');
		edge(vkhN, vqkN, vkh, 'data');

		const vsm = tensor('vision.sm.out', [V_HEADS, N_PATCHES, N_PATCHES], 'activation', 'ViT softmax');
		const vsmN = node('vision.softmax', 'softmax', 'ViT softmax', [vqk], vsm, 'vision', -2);
		edge(vqkN, vsmN, vqk, 'data');

		const vav = tensor('vision.av.out', [V_HEADS, N_PATCHES, V_HDIM], 'activation', 'ViT A·V');
		const vavN = node('vision.av', 'weighted_values', 'ViT A · V', [vsm, vvh], vav, 'vision', -2);
		edge(vsmN, vavN, vsm, 'data');
		edge(vvhN, vavN, vvh, 'data');

		const vcat = tensor('vision.cat.out', [N_PATCHES, VH], 'activation', 'ViT concat');
		const vcatN = node('vision.concat', 'concat_heads', 'Concat heads', [vav], vcat, 'vision', -2);
		edge(vavN, vcatN, vav, 'data');

		const voW = param('vision_tower.o_proj.weight', [VH, VH]);
		const voOut = tensor('vision.o.out', [N_PATCHES, VH], 'activation', 'ViT attn out');
		const voN = node('vision.o_proj', 'linear', 'ViT attn output', [vcat], voOut, 'vision', -2, { weight: voW });
		edge(vcatN, voN, vcat, 'data');

		const vRes1 = tensor('vision.res1.out', [N_PATCHES, VH], 'activation', 'ViT residual');
		const vRes1N = node('vision.attn_res', 'residual_add', 'ViT attn residual', [vT, voOut], vRes1, 'vision', -2);
		edge(vNode, vRes1N, vT, 'data');
		edge(voN, vRes1N, voOut, 'data');

		const vPoolOut = tensor('vision.pool.out', [T_VIS, VH], 'activation', 'Pooled vision tokens');
		const vPoolN = node('vision.pool2d', 'pool2d', '2D spatial pool', [vRes1], vPoolOut, 'vision', -2, { kernel_size: 2, stride: 2, pool_factor: 2 });
		edge(vRes1N, vPoolN, vRes1, 'data');

		const vProjW = param('mm_projector.weight', [H, VH]);
		const vProjOut = tensor('vision.proj.out', [T_VIS, H], 'activation', 'Vision embeddings');
		const vProjN = node('vision.projector', 'linear', 'Vision projector', [vPoolOut], vProjOut, 'vision', -2, { weight: vProjW });
		edge(vPoolN, vProjN, vPoolOut, 'data');

		modalInputs.push(vProjOut);
		modalNodes.push(vProjN);
		T_SEQ += T_VIS;
	}

	if (hasAudio) {
		const ac = cfg.audio_config;
		const AH = Number(ac.hidden_size || 512);
		const MELS = Number(ac.num_mel_bins || 128);
		const T_AUD = 8;
		const audIn = tensor('input.audio_mel', [1, T_AUD * 4, MELS], 'input', 'Log-mel spectrogram');
		const conv1W = param('audio_tower.subsample_conv1.weight', [32, 1, 3, 3]);
		const convH = T_AUD * 2;
		const convW = Math.floor(MELS / 2);
		const flatC = 32 * convW;
		const conv1Out = tensor('audio.conv1.out', [32, convH, convW], 'activation', 'Conv2D 1');
		const conv1N = node('audio.subsample_conv1', 'conv2d', 'Conv2D subsample 1', [audIn], conv1Out, 'audio', -3, { weight: conv1W, stride: 2, padding: 1 });
		const aFlatOut = tensor('audio.flat.out', [convH, flatC], 'activation', 'Flattened audio');
		const aFlatN = node('audio.flatten', 'reshape_groups', 'Flatten freq×ch', [conv1Out], aFlatOut, 'audio', -3);
		edge(conv1N, aFlatN, conv1Out, 'data');
		const aProjW = param('audio_projector.weight', [H, flatC]);
		const aProjOut = tensor('audio.proj.out', [convH, H], 'activation', 'Audio embeddings');
		const aProjN = node('audio.projector', 'linear', 'Audio projector', [aFlatOut], aProjOut, 'audio', -3, { weight: aProjW });
		edge(aFlatN, aProjN, aFlatOut, 'data');

		modalInputs.push(aProjOut);
		modalNodes.push(aProjN);
		T_SEQ += convH;
	}

	if (modalInputs.length > 1) {
		const mergeOut = tensor('embed.merged.out', [T_SEQ, H], 'activation', 'Merged token stream');
		const mergeN = node('embed.modality_merge', 'modality_merge', 'Modality merge', modalInputs, mergeOut, 'embedding', -1);
		for (let i = 0; i < modalInputs.length; i++) {
			edge(modalNodes[i], mergeN, modalInputs[i], 'data');
		}
		streamT = mergeOut;
		streamNode = mergeN;
	}

	// Build representative layer variants (max 2-3 clean columns like built-in skeletons)
	const isMamba = /mamba/.test(arch) && Number(cfg?.state_size || 0) > 0;
	const hasSwi = Boolean(cfg?.sliding_window && Number(cfg.sliding_window) > 0);
	const globalEvery = Number(cfg?.global_attention_every_n_layers || 0);
	const isHybridSw = hasSwi && globalEvery > 1 && L >= 2;
	const firstDense = Number(cfg?.first_k_dense_replace || 0);
	const isMoe = Number(cfg?.num_local_experts || 0) > 1;
	const isHybridMoe = isMoe && firstDense > 0 && L > firstDense;

	const variants = [];
	const schedule = [];
	const layerLabels = {};
	const layerDetails = {};

	if (isMamba) {
		variants.push({ layer: 0, label: 'Mamba SSM block', attention: 'ssm', kv: 'none', ffn: 'ssm' });
		layerLabels['0'] = 'Mamba SSM';
		layerDetails['0'] = { attention: 'ssm', kv: 'none', ffn: 'ssm', engram: false };
		for (let i = 0; i < L; i++) {
			schedule.push({ layer: i, attention: 'ssm', kv: 'none', engram: false });
		}
	} else {
		const layerTypes = new Map();
		for (let i = 0; i < L; i++) {
			const isFull = !hasSwi || (globalEvery > 1 && ((i + 1) % globalEvery === 0));
			const attnType = isFull ? 'full' : 'sliding';
			const ffnType = (isMoe && i >= firstDense) ? 'moe' : 'dense';
			const key = `${attnType}|${ffnType}`;
			if (!layerTypes.has(key)) {
				const lbl = `${isFull ? (cfg?.global_nope ? 'Global NoPE' : 'Full attention') : `SWA-${cfg.sliding_window}`} ${ffnType === 'moe' ? 'MoE' : ''}`.trim();
				layerTypes.set(key, { layer: i, label: lbl, attention: attnType, kv: 'none', ffn: ffnType });
			}
			schedule.push({ layer: i, attention: attnType, kv: 'none', engram: false });
		}
		for (const v of layerTypes.values()) {
			variants.push(v);
			layerLabels[String(v.layer)] = v.label;
			layerDetails[String(v.layer)] = {
				attention: v.attention,
				kv: 'none',
				ffn: v.ffn,
				...(isMoe ? { dense: v.ffn === 'dense' } : {}),
				engram: false,
			};
		}
	}

	const normOp = arch === 'gpt2' ? 'layernorm' : 'rmsnorm';
	const actOp = cfg?.hidden_act === 'gelu' ? 'gelu' : (cfg?.hidden_act === 'relu2' ? 'relu2' : 'silu');
	const actLabel = actOp === 'gelu' ? 'GELU' : (actOp === 'relu2' ? 'ReLU²' : 'SiLU');
	const useGatedMlp = arch !== 'gpt2';
	const useResGate = Boolean(/ergo/.test(arch));
	const resOp = useResGate ? 'gated_residual' : 'residual_add';

	for (let vi = 0; vi < variants.length; vi++) {
		const v = variants[vi];
		const layerIdx = v.layer;
		const pfx = `L${layerIdx}`;

		if (vi > 0) {
			const inCarry = tensor(`${pfx}.in`, [T_SEQ, H], 'activation', `${v.label} input`);
			const inNode = node(`${pfx}.input_node`, 'input', `${v.label} residual in`, [streamT], inCarry, 'attention', layerIdx);
			edge(streamNode, inNode, streamT, 'residual');
			streamT = inCarry;
			streamNode = inNode;
		}

		if (isMamba) {
			const nW = param(`blk.${layerIdx}.attn_norm.weight`, [H]);
			const nOut = tensor(`${pfx}.norm.out`, [T_SEQ, H], 'activation', 'Pre-SSM norm');
			const nNode = node(`${pfx}.pre_ssm`, 'rmsnorm', 'Pre-SSM RMSNorm', [streamT], nOut, 'ssm', layerIdx, { weight: nW });
			edge(streamNode, nNode, streamT, 'data');

			const expand = Number(cfg?.expand || 2);
			const dInner = H * expand;
			const stateN = Number(cfg?.state_size || 128);
			const inProjW = param(`blk.${layerIdx}.ssm_in.weight`, [dInner, H]);
			const inProjOut = tensor(`${pfx}.in_proj.out`, [T_SEQ, dInner], 'activation', 'SSM in proj');
			const inProjN = node(`${pfx}.in_proj`, 'linear', 'SSM in projection', [nOut], inProjOut, 'ssm', layerIdx, { weight: inProjW });
			edge(nNode, inProjN, nOut, 'data');

			const convW = param(`blk.${layerIdx}.ssm_conv1d.weight`, [dInner, 1, Number(cfg?.conv_kernel || 4)]);
			const scanOut = tensor(`${pfx}.scan.out`, [T_SEQ, dInner], 'activation', 'SSM scan out');
			const scanN = node(`${pfx}.ssm_scan`, 'ssm_scan', 'Selective SSM scan', [inProjOut], scanOut, 'ssm', layerIdx, {
				weight: convW,
				state_size: stateN,
				conv_kernel: Number(cfg?.conv_kernel || 4),
			});
			edge(inProjN, scanN, inProjOut, 'data');

			const outW = param(`blk.${layerIdx}.ssm_out.weight`, [H, dInner]);
			const outT = tensor(`${pfx}.out.out`, [T_SEQ, H], 'activation', 'SSM output');
			const outN = node(`${pfx}.out_proj`, 'linear', 'SSM out projection', [scanOut], outT, 'ssm', layerIdx, { weight: outW });
			edge(scanN, outN, scanOut, 'data');

			const resOut = tensor(`${pfx}.ssm_res.out`, [T_SEQ, H], 'activation', 'SSM residual out');
			const resN = node(`${pfx}.ssm_res`, 'residual_add', 'SSM residual', [streamT, outT], resOut, 'ssm', layerIdx);
			edge(streamNode, resN, streamT, 'data');
			edge(outN, resN, outT, 'data');
			streamT = resOut;
			streamNode = resN;
			continue;
		}

		// Pre-Attention Norm
		const preAttnW = param(`blk.${layerIdx}.attn_norm.weight`, [H]);
		const preAttnOut = tensor(`${pfx}.pre_attn.out`, [T_SEQ, H], 'activation', 'Pre-attn norm');
		const preAttnN = node(`${pfx}.pre_attn`, normOp, normOp === 'rmsnorm' ? 'Pre-attn RMSNorm' : 'Pre-attn LayerNorm', [streamT], preAttnOut, 'attention', layerIdx, {
			weight: preAttnW,
			epsilon: cfg?.rms_norm_eps || 1e-6,
		});
		edge(streamNode, preAttnN, streamT, 'data');

		// Q / K / V Projections
		const qDim = Q_HEADS * HEAD_DIM;
		const kvDim = KV_HEADS * HEAD_DIM;
		const wq = param(`blk.${layerIdx}.attn_q.weight`, [qDim, H]);
		const wk = param(`blk.${layerIdx}.attn_k.weight`, [kvDim, H]);
		const wv = param(`blk.${layerIdx}.attn_v.weight`, [kvDim, H]);
		const qOut = tensor(`${pfx}.q.out`, [T_SEQ, qDim], 'activation', 'Q projection');
		const kOut = tensor(`${pfx}.k.out`, [T_SEQ, kvDim], 'activation', 'K projection');
		const vOut = tensor(`${pfx}.v.out`, [T_SEQ, kvDim], 'activation', 'V projection');
		const qN = node(`${pfx}.q_proj`, 'linear', 'Q projection', [preAttnOut], qOut, 'attention', layerIdx, { weight: wq });
		const kN = node(`${pfx}.k_proj`, 'linear', 'K projection', [preAttnOut], kOut, 'attention', layerIdx, { weight: wk });
		const vN = node(`${pfx}.v_proj`, 'linear', 'V projection', [preAttnOut], vOut, 'attention', layerIdx, { weight: wv });
		edge(preAttnN, qN, preAttnOut, 'data');
		edge(preAttnN, kN, preAttnOut, 'data');
		edge(preAttnN, vN, preAttnOut, 'data');

		// Reshape Heads
		const qhOut = tensor(`${pfx}.qh.out`, [Q_HEADS, T_SEQ, HEAD_DIM], 'activation', 'Q heads');
		const khOut = tensor(`${pfx}.kh.out`, [KV_HEADS, T_SEQ, HEAD_DIM], 'activation', 'K heads');
		const vhOut = tensor(`${pfx}.vh.out`, [KV_HEADS, T_SEQ, HEAD_DIM], 'activation', 'V heads');
		let curQNode = node(`${pfx}.q_reshape`, 'reshape_heads', 'Q heads', [qOut], qhOut, 'attention', layerIdx, { heads: Q_HEADS, head_dim: HEAD_DIM });
		let curKNode = node(`${pfx}.k_reshape`, 'reshape_heads', 'K heads', [kOut], khOut, 'attention', layerIdx, { heads: KV_HEADS, head_dim: HEAD_DIM });
		let curVNode = node(`${pfx}.v_reshape`, 'reshape_heads', 'V heads', [vOut], vhOut, 'attention', layerIdx, { heads: KV_HEADS, head_dim: HEAD_DIM });
		let curQT = qhOut;
		let curKT = khOut;
		let curVT = vhOut;
		edge(qN, curQNode, qOut, 'data');
		edge(kN, curKNode, kOut, 'data');
		edge(vN, curVNode, vOut, 'data');

		// Optional Q/K RMSNorm
		if (cfg?.qk_norm) {
			const qnW = param(`blk.${layerIdx}.attn_q_norm.weight`, [HEAD_DIM]);
			const knW = param(`blk.${layerIdx}.attn_k_norm.weight`, [HEAD_DIM]);
			const qnOut = tensor(`${pfx}.qn.out`, [Q_HEADS, T_SEQ, HEAD_DIM], 'activation', 'Q RMSNorm');
			const knOut = tensor(`${pfx}.kn.out`, [KV_HEADS, T_SEQ, HEAD_DIM], 'activation', 'K RMSNorm');
			const qnN = node(`${pfx}.q_norm`, 'rmsnorm', 'Q RMSNorm', [curQT], qnOut, 'attention', layerIdx, { weight: qnW, heads: Q_HEADS, head_dim: HEAD_DIM });
			const knN = node(`${pfx}.k_norm`, 'rmsnorm', 'K RMSNorm', [curKT], knOut, 'attention', layerIdx, { weight: knW, heads: KV_HEADS, head_dim: HEAD_DIM });
			edge(curQNode, qnN, curQT, 'data');
			edge(curKNode, knN, curKT, 'data');
			curQT = qnOut; curQNode = qnN;
			curKT = knOut; curKNode = knN;
		}

		// Optional RoPE
		const useLayerRope = cfg?.uses_rope !== false && !(cfg?.global_nope && v.attention === 'full');
		if (useLayerRope) {
			const ropeAttrsQ = { theta: cfg?.rope_theta || 10000, heads: Q_HEADS, head_dim: HEAD_DIM };
			const ropeAttrsK = { theta: cfg?.rope_theta || 10000, heads: KV_HEADS, head_dim: HEAD_DIM };
			if (cfg?.partial_rotary_factor) {
				ropeAttrsQ.partial_rotary_factor = cfg.partial_rotary_factor;
				ropeAttrsK.partial_rotary_factor = cfg.partial_rotary_factor;
			}
			const qrOut = tensor(`${pfx}.q_rope.out`, [Q_HEADS, T_SEQ, HEAD_DIM], 'activation', 'Q RoPE');
			const krOut = tensor(`${pfx}.k_rope.out`, [KV_HEADS, T_SEQ, HEAD_DIM], 'activation', 'K RoPE');
			const qrN = node(`${pfx}.q_rope_op`, 'rope', 'Q RoPE', [curQT], qrOut, 'attention', layerIdx, ropeAttrsQ);
			const krN = node(`${pfx}.k_rope_op`, 'rope', 'K RoPE', [curKT], krOut, 'attention', layerIdx, ropeAttrsK);
			edge(curQNode, qrN, curQT, 'data');
			edge(curKNode, krN, curKT, 'data');
			curQT = qrOut; curQNode = qrN;
			curKT = krOut; curKNode = krN;
		}

		// Optional GQA / MQA Repeat KV
		if (KV_HEADS < Q_HEADS && Q_HEADS % KV_HEADS === 0) {
			const groups = Math.floor(Q_HEADS / KV_HEADS);
			const kRepOut = tensor(`${pfx}.k_rep.out`, [Q_HEADS, T_SEQ, HEAD_DIM], 'activation', 'Repeated K heads');
			const vRepOut = tensor(`${pfx}.v_rep.out`, [Q_HEADS, T_SEQ, HEAD_DIM], 'activation', 'Repeated V heads');
			const kRepN = node(`${pfx}.k_repeat`, 'repeat_kv', 'Repeat K heads', [curKT], kRepOut, 'attention', layerIdx, { groups, heads: Q_HEADS });
			const vRepN = node(`${pfx}.v_repeat`, 'repeat_kv', 'Repeat V heads', [curVT], vRepOut, 'attention', layerIdx, { groups, heads: Q_HEADS });
			edge(curKNode, kRepN, curKT, 'data');
			edge(curVNode, vRepN, curVT, 'data');
			curKT = kRepOut; curKNode = kRepN;
			curVT = vRepOut; curVNode = vRepN;
		}

		// Attention Score -> Scale -> Mask -> Softmax -> A*V -> Concat -> O Proj
		const qkOut = tensor(`${pfx}.qk.out`, [Q_HEADS, T_SEQ, T_SEQ], 'activation', 'QKᵀ logits');
		const qkN = node(`${pfx}.qk_dot`, 'qk_dot', 'QKᵀ dot products', [curQT, curKT], qkOut, 'attention', layerIdx, { heads: Q_HEADS });
		edge(curQNode, qkN, curQT, 'data');
		edge(curKNode, qkN, curKT, 'data');

		const scOut = tensor(`${pfx}.scale.out`, [Q_HEADS, T_SEQ, T_SEQ], 'activation', 'Scaled QKᵀ');
		const scN = node(`${pfx}.scale_op`, 'scale', 'Scale 1/√d', [qkOut], scOut, 'attention', layerIdx, { factor: `1/sqrt(${HEAD_DIM})`, heads: Q_HEADS });
		edge(qkN, scN, qkOut, 'data');

		const maskOut = tensor(`${pfx}.mask.out`, [Q_HEADS, T_SEQ, T_SEQ], 'activation', 'Masked logits');
		const maskLbl = v.attention === 'sliding' ? `Sliding mask (${cfg.sliding_window})` : 'Causal mask';
		const maskN = node(`${pfx}.mask_op`, 'causal_mask', maskLbl, [scOut], maskOut, 'attention', layerIdx, {
			heads: Q_HEADS,
			...(v.attention === 'sliding' ? { window: cfg.sliding_window } : {}),
		});
		edge(scN, maskN, scOut, 'data');

		const smOut = tensor(`${pfx}.sm.out`, [Q_HEADS, T_SEQ, T_SEQ], 'activation', 'Attention weights');
		const smN = node(`${pfx}.softmax_op`, 'softmax', 'Attention softmax', [maskOut], smOut, 'attention', layerIdx, { heads: Q_HEADS });
		edge(maskN, smN, maskOut, 'data');

		const avOut = tensor(`${pfx}.av.out`, [Q_HEADS, T_SEQ, HEAD_DIM], 'activation', 'Weighted V');
		const avN = node(`${pfx}.av_op`, 'weighted_values', 'A · V', [smOut, curVT], avOut, 'attention', layerIdx, { heads: Q_HEADS });
		edge(smN, avN, smOut, 'data');
		edge(curVNode, avN, curVT, 'data');

		const catOut = tensor(`${pfx}.cat.out`, [T_SEQ, qDim], 'activation', 'Concatenated heads');
		const catN = node(`${pfx}.concat_op`, 'concat_heads', 'Concat heads', [avOut], catOut, 'attention', layerIdx);
		edge(avN, catN, avOut, 'data');

		const oW = param(`blk.${layerIdx}.attn_output.weight`, [H, qDim]);
		const oOut = tensor(`${pfx}.attn_o.out`, [T_SEQ, H], 'activation', 'Attention output');
		let attnOutN = node(`${pfx}.o_proj`, 'linear', 'Attn output', [catOut], oOut, 'attention', layerIdx, { weight: oW });
		let attnOutT = oOut;
		edge(catN, attnOutN, catOut, 'data');

		if (cfg?.sandwich_norm) {
			const poW = param(`blk.${layerIdx}.post_attention_norm.weight`, [H]);
			const poOut = tensor(`${pfx}.post_attn.out`, [T_SEQ, H], 'activation', 'Post-attn norm');
			const poN = node(`${pfx}.post_attn_norm`, 'rmsnorm', 'Post-attn RMSNorm', [attnOutT], poOut, 'attention', layerIdx, { weight: poW });
			edge(attnOutN, poN, attnOutT, 'data');
			attnOutN = poN;
			attnOutT = poOut;
		}

		const attnResOut = tensor(`${pfx}.attn_res.out`, [T_SEQ, H], 'activation', 'Post-attention stream');
		const attnResN = node(`${pfx}.attn_res`, resOp, useResGate ? 'Gated residual' : 'Attention residual', [streamT, attnOutT], attnResOut, 'attention', layerIdx);
		edge(streamNode, attnResN, streamT, 'data');
		edge(attnOutN, attnResN, attnOutT, 'data');
		streamT = attnResOut;
		streamNode = attnResN;

		// Pre-FFN Norm
		const preFfnW = param(`blk.${layerIdx}.ffn_norm.weight`, [H]);
		const preFfnOut = tensor(`${pfx}.pre_ffn.out`, [T_SEQ, H], 'activation', 'Pre-FFN norm');
		const preFfnN = node(`${pfx}.pre_ffn`, normOp, normOp === 'rmsnorm' ? 'Pre-FFN RMSNorm' : 'Pre-FFN LayerNorm', [streamT], preFfnOut, 'mlp', layerIdx, {
			weight: preFfnW,
			epsilon: cfg?.rms_norm_eps || 1e-6,
		});
		edge(streamNode, preFfnN, streamT, 'data');

		let ffnOutT;
		let ffnOutN;
		if (v.ffn === 'moe') {
			const nExp = Number(cfg.num_local_experts);
			const topK = Number(cfg.num_experts_per_tok || 2);
			const moeI = Number(cfg.moe_intermediate_size || I);
			const rW = param(`blk.${layerIdx}.ffn_gate_inp.weight`, [nExp, H]);
			const rOut = tensor(`${pfx}.router.out`, [T_SEQ, nExp], 'activation', 'Router logits');
			const rN = node(`${pfx}.moe_gate`, 'linear', 'MoE router', [preFfnOut], rOut, 'mlp', layerIdx, { weight: rW });
			edge(preFfnN, rN, preFfnOut, 'data');

			const topOut = tensor(`${pfx}.topk.out`, [T_SEQ, topK], 'activation', 'Top-k routing');
			const topN = node(`${pfx}.moe_topk`, 'topk', `Top-${topK}`, [rOut], topOut, 'mlp', layerIdx, { top_k: topK });
			edge(rN, topN, rOut, 'data');

			const expW = param(`blk.${layerIdx}.ffn_gate_exps.weight`, [nExp * moeI, H]);
			const expOut = tensor(`${pfx}.experts.out`, [T_SEQ, H], 'activation', 'Routed expert output');
			const expN = node(`${pfx}.experts`, 'moe_experts', `${nExp} experts · top-${topK}`, [preFfnOut, topOut], expOut, 'mlp', layerIdx, {
				weight: expW,
				num_experts: nExp,
				top_k: topK,
			});
			edge(preFfnN, expN, preFfnOut, 'data');
			edge(topN, expN, topOut, 'data');
			ffnOutT = expOut;
			ffnOutN = expN;

			if (cfg.shared_expert_intermediate_size) {
				const shI = Number(cfg.shared_expert_intermediate_size);
				const shUpW = param(`blk.${layerIdx}.ffn_up_shexp.weight`, [shI, H]);
				const shDnW = param(`blk.${layerIdx}.ffn_down_shexp.weight`, [H, shI]);
				const shUpOut = tensor(`${pfx}.sh_up.out`, [T_SEQ, shI], 'activation', 'Shared up');
				const shUpN = node(`${pfx}.shared_up`, 'linear', 'Shared expert up', [preFfnOut], shUpOut, 'mlp', layerIdx, { weight: shUpW });
				edge(preFfnN, shUpN, preFfnOut, 'data');
				const shDnOut = tensor(`${pfx}.sh_dn.out`, [T_SEQ, H], 'activation', 'Shared down');
				const shDnN = node(`${pfx}.shared_down`, 'linear', 'Shared expert down', [shUpOut], shDnOut, 'mlp', layerIdx, { weight: shDnW });
				edge(shUpN, shDnN, shUpOut, 'data');
				const moeSumOut = tensor(`${pfx}.moe_sum.out`, [T_SEQ, H], 'activation', 'Routed + shared');
				const moeSumN = node(`${pfx}.moe_add`, 'add', 'Routed + shared', [expOut, shDnOut], moeSumOut, 'mlp', layerIdx);
				edge(expN, moeSumN, expOut, 'data');
				edge(shDnN, moeSumN, shDnOut, 'data');
				ffnOutT = moeSumOut;
				ffnOutN = moeSumN;
			}
		} else if (useGatedMlp) {
			const gW = param(`blk.${layerIdx}.ffn_gate.weight`, [I, H]);
			const uW = param(`blk.${layerIdx}.ffn_up.weight`, [I, H]);
			const dW = param(`blk.${layerIdx}.ffn_down.weight`, [H, I]);
			const gOut = tensor(`${pfx}.gate.out`, [T_SEQ, I], 'activation', 'Gate projection');
			const uOut = tensor(`${pfx}.up.out`, [T_SEQ, I], 'activation', 'Up projection');
			const gN = node(`${pfx}.gate_proj`, 'linear', 'Gate projection', [preFfnOut], gOut, 'mlp', layerIdx, { weight: gW });
			const uN = node(`${pfx}.up_proj`, 'linear', 'Up projection', [preFfnOut], uOut, 'mlp', layerIdx, { weight: uW });
			edge(preFfnN, gN, preFfnOut, 'data');
			edge(preFfnN, uN, preFfnOut, 'data');

			const actOut = tensor(`${pfx}.act.out`, [T_SEQ, I], 'activation', `${actLabel}(gate)`);
			const actN = node(`${pfx}.act_op`, actOp, actLabel, [gOut], actOut, 'mlp', layerIdx);
			edge(gN, actN, gOut, 'data');

			const mulOut = tensor(`${pfx}.mul.out`, [T_SEQ, I], 'activation', 'Gate × Up');
			const mulN = node(`${pfx}.mul_op`, 'multiply', 'Gate × Up', [actOut, uOut], mulOut, 'mlp', layerIdx);
			edge(actN, mulN, actOut, 'data');
			edge(uN, mulN, uOut, 'data');

			const dOut = tensor(`${pfx}.down.out`, [T_SEQ, H], 'activation', 'Down projection');
			const dN = node(`${pfx}.down_proj`, 'linear', 'Down projection', [mulOut], dOut, 'mlp', layerIdx, { weight: dW });
			edge(mulN, dN, mulOut, 'data');
			ffnOutT = dOut;
			ffnOutN = dN;
		} else {
			const uW = param(`blk.${layerIdx}.ffn_up.weight`, [I, H]);
			const dW = param(`blk.${layerIdx}.ffn_down.weight`, [H, I]);
			const uOut = tensor(`${pfx}.up.out`, [T_SEQ, I], 'activation', 'MLP up');
			const uN = node(`${pfx}.up_proj`, 'linear', 'MLP up', [preFfnOut], uOut, 'mlp', layerIdx, { weight: uW });
			edge(preFfnN, uN, preFfnOut, 'data');
			const actOut = tensor(`${pfx}.act.out`, [T_SEQ, I], 'activation', actLabel);
			const actN = node(`${pfx}.act_op`, actOp, actLabel, [uOut], actOut, 'mlp', layerIdx);
			edge(uN, actN, uOut, 'data');
			const dOut = tensor(`${pfx}.down.out`, [T_SEQ, H], 'activation', 'MLP down');
			const dN = node(`${pfx}.down_proj`, 'linear', 'MLP down', [actOut], dOut, 'mlp', layerIdx, { weight: dW });
			edge(actN, dN, actOut, 'data');
			ffnOutT = dOut;
			ffnOutN = dN;
		}

		if (cfg?.sandwich_norm) {
			const pfwW = param(`blk.${layerIdx}.post_ffw_norm.weight`, [H]);
			const pfwOut = tensor(`${pfx}.post_ffn.out`, [T_SEQ, H], 'activation', 'Post-FFN norm');
			const pfwN = node(`${pfx}.post_ffn_norm`, 'rmsnorm', 'Post-FFN RMSNorm', [ffnOutT], pfwOut, 'mlp', layerIdx, { weight: pfwW });
			edge(ffnOutN, pfwN, ffnOutT, 'data');
			ffnOutN = pfwN;
			ffnOutT = pfwOut;
		}

		const ffnResOut = tensor(`${pfx}.ffn_res.out`, [T_SEQ, H], 'activation', 'Layer output stream');
		const ffnResN = node(`${pfx}.ffn_res`, resOp, useResGate ? 'Gated residual' : 'MLP residual', [streamT, ffnOutT], ffnResOut, 'mlp', layerIdx);
		edge(streamNode, ffnResN, streamT, 'data');
		edge(ffnOutN, ffnResN, ffnOutT, 'data');
		streamT = ffnResOut;
		streamNode = ffnResN;
	}

	// Output Head (Final Norm + LM Head + optional Softcap)
	const fnW = param('output_norm.weight', [H]);
	const fnOut = tensor('final.norm.out', [T_SEQ, H], 'activation', 'Final normalized stream');
	const fnN = node('final.norm', normOp, normOp === 'rmsnorm' ? 'Final RMSNorm' : 'Final LayerNorm', [streamT], fnOut, 'output', L, {
		weight: fnW,
		epsilon: cfg?.rms_norm_eps || 1e-6,
	});
	edge(streamNode, fnN, streamT, 'data');

	const lmW = cfg?.tie_word_embeddings ? wEmb : param('output.weight', [VOCAB, H]);
	const logitsOut = tensor('final.logits.out', [T_SEQ, VOCAB], 'activation', 'Vocabulary logits');
	let outNode = node('final.lm_head', 'linear', 'LM head', [fnOut], logitsOut, 'output', L, {
		weight: lmW,
		tied: Boolean(cfg?.tie_word_embeddings),
	});
	let outT = logitsOut;
	edge(fnN, outNode, fnOut, 'data');

	if (cfg?.final_logit_softcapping && Number(cfg.final_logit_softcapping) > 0) {
		const scOut = tensor('final.softcap.out', [T_SEQ, VOCAB], 'activation', 'Softcapped logits');
		const scN = node('final.softcap', 'softcap', 'Logit softcap', [logitsOut], scOut, 'output', L, { cap: Number(cfg.final_logit_softcapping) });
		edge(outNode, scN, logitsOut, 'data');
		outNode = scN;
		outT = scOut;
	}

	const gqaNote = KV_HEADS === Q_HEADS ? `${Q_HEADS} MHA heads` : `${Q_HEADS} Q / ${KV_HEADS} KV heads`;
	const cardLines = [
		`${L} layers · ${gqaNote} (dim ${HEAD_DIM}) · hidden ${H.toLocaleString()}`,
		`FFN ${I.toLocaleString()}${cfg?.qk_norm ? ' · QK-Norm' : ''}${cfg?.sandwich_norm ? ' · Sandwich norm' : ''}${cfg?.tie_word_embeddings ? ' · Tied emb' : ''}`,
		`${hasVision ? 'Vision encoder · ' : ''}${hasAudio ? 'Audio encoder · ' : ''}vocab ${VOCAB.toLocaleString()}${cfg?.quant_type ? ` · ${cfg.quant_type}` : ''}${cfg?.estimated_from_server_meta ? ' · meta est.' : ''}`,
	];

	const useRep = variants.length < L;
	const layerMapTitle = isMamba
		? `${L}-layer Mamba SSM forward order`
		: `${L}-layer forward order${isHybridSw ? ` (${globalEvery - 1}:1 SWA-${cfg.sliding_window} + Full)` : ''}`;

	return {
		schema_version: '0.1.0',
		format: 'llm-dataflow-skeleton',
		mode: 'structure',
		model: {
			id: name.toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '') || 'gguf-model',
			name,
			architecture: arch,
			config: cfg,
			layer_mode: useRep ? 'representative' : 'full',
			layer_labels: layerLabels,
			layer_schedule: useRep ? schedule : null,
			layer_details: useRep ? layerDetails : null,
			layer_map_title: layerMapTitle,
			layer_map_subtitle: `${gqaNote} · hidden ${H.toLocaleString()}${cfg?.quant_type ? ` · ${cfg.quant_type}` : ''}`,
			card_lines: cardLines,
			precision: cfg?.quant_type || 'gguf',
			batch_size: 1,
			sequence_length: T_SEQ,
			source: {
				generated_by: 'gguf_parser.js',
				...sourceMeta,
			},
		},
		input: {
			prompt: '',
			tokens: new Array(T_TEXT).fill(0),
			positions: Array.from({ length: T_SEQ }, (_, idx) => idx),
			batch_size: 1,
			sequence_length: T_SEQ,
		},
		graph: { nodes, edges },
		tensors,
		notes: {
			mode: 'structure-only',
			desc: cfg?.estimated_from_server_meta
				? 'Generated from live llama-server metadata (/v1/models + /props).'
				: 'Generated directly from GGUF file header metadata & tensor shapes.',
			layer_count: L,
		},
	};
}
