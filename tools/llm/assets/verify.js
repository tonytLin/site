/**
 * In-browser static architecture & data-flow verifier.
 * Mirrors tools/llm/scripts/validate_skeleton.py so every loaded skeleton
 * (built-in sample, pasted JSON, opened file, or HF-generated) gets an
 * instant mathematical & structural verification report.
 */

const VALID_KINDS = new Set(['data', 'residual', 'shared_kv']);

function arrEq(a, b) {
	if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
	for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
	return true;
}

function prod(arr) {
	return arr.reduce((acc, v) => acc * v, 1);
}

function getShape(tensors, tid) {
	if (!tid || !tensors[tid]) return null;
	const s = tensors[tid].shape;
	return Array.isArray(s) ? s : null;
}

function pair(val, fallback = 1) {
	if (Array.isArray(val) && val.length === 2) return [Number(val[0]), Number(val[1])];
	if (Number.isInteger(val)) return [val, val];
	return [fallback, fallback];
}

function checkOpShapes(node, tensors) {
	const errors = [];
	const nid = node.id || '<unnamed>';
	const op = node.op || '';
	const attrs = node.attrs || {};
	const inIds = Array.isArray(node.inputs) ? node.inputs : [];
	const inShapes = inIds.map((id) => getShape(tensors, id));
	const outShape = getShape(tensors, node.output);
	const wShape = attrs.weight ? getShape(tensors, attrs.weight) : null;

	if (!outShape) {
		errors.push(`${nid} (${op}): missing output tensor shape`);
		return errors;
	}
	if (inShapes.some((s) => !s)) {
		errors.push(`${nid} (${op}): missing input tensor shape`);
		return errors;
	}

	if (op === 'embedding_lookup') {
		if (inShapes.length >= 1 && wShape && wShape.length === 2) {
			const expected = [...inShapes[0], wShape[1]];
			if (!arrEq(outShape, expected)) {
				errors.push(`${nid} (embedding_lookup): expected [${expected}], got [${outShape}]`);
			}
		}
	} else if (op === 'linear') {
		if (inShapes.length >= 1 && wShape) {
			const x = inShapes[0];
			const groups = attrs.groups;
			if (groups && x.length >= 2 && x[x.length - 2] === groups) {
				const inF = wShape.length === 2 ? wShape[1] : wShape[2];
				const outF = wShape.length === 2 ? Math.floor(wShape[0] / groups) : wShape[1];
				if (x[x.length - 1] !== inF) {
					errors.push(`${nid} (grouped linear): input dim ${x[x.length - 1]} != weight in_features ${inF}`);
				}
				const expected = [...x.slice(0, -1), outF];
				if (!arrEq(outShape, expected)) {
					errors.push(`${nid} (grouped linear): expected [${expected}], got [${outShape}]`);
				}
			} else if (wShape.length === 2) {
				const [outF, inF] = wShape;
				if (x[x.length - 1] !== inF) {
					errors.push(`${nid} (linear): input dim ${x[x.length - 1]} != weight in_features ${inF}`);
				}
				const expected = [...x.slice(0, -1), outF];
				if (!arrEq(outShape, expected)) {
					errors.push(`${nid} (linear): expected [${expected}], got [${outShape}]`);
				}
			}
		}
	} else if (op === 'rmsnorm' || op === 'layernorm') {
		if (inShapes.length >= 1) {
			const x = inShapes[0];
			if (!arrEq(outShape, x)) errors.push(`${nid} (${op}): output [${outShape}] != input [${x}]`);
			if (wShape && !arrEq(wShape, [x[x.length - 1]])) {
				errors.push(`${nid} (${op}): weight [${wShape}] != last dim [${x[x.length - 1]}]`);
			}
		}
	} else if (op === 'slice') {
		if (inShapes.length >= 1) {
			const x = inShapes[0];
			if (!arrEq(outShape.slice(0, -1), x.slice(0, -1))) {
				errors.push(`${nid} (slice): leading dims mismatch`);
			}
			if (Number.isInteger(attrs.start) && Number.isInteger(attrs.stop)) {
				if (outShape[outShape.length - 1] !== attrs.stop - attrs.start) {
					errors.push(`${nid} (slice): width ${outShape[outShape.length - 1]} != ${attrs.stop - attrs.start}`);
				}
			}
		}
	} else if (op === 'reshape_heads') {
		if (inShapes.length >= 1) {
			const x = inShapes[0];
			if (prod(x) !== prod(outShape)) {
				errors.push(`${nid} (reshape_heads): element count ${prod(x)} != ${prod(outShape)}`);
			}
			if (Number.isInteger(attrs.heads) && Number.isInteger(attrs.head_dim)) {
				if (outShape.length !== 3 || outShape[0] !== attrs.heads || outShape[2] !== attrs.head_dim) {
					errors.push(`${nid} (reshape_heads): expected [${attrs.heads}, T, ${attrs.head_dim}], got [${outShape}]`);
				}
			}
		}
	} else if (op === 'repeat_kv') {
		if (inShapes.length >= 1) {
			const x = inShapes[0];
			if (x.length === 3 && outShape.length === 3) {
				if (!arrEq(x.slice(1), outShape.slice(1))) {
					errors.push(`${nid} (repeat_kv): trailing dims mismatch`);
				}
				if (Number.isInteger(attrs.groups) && outShape[0] !== x[0] * attrs.groups) {
					errors.push(`${nid} (repeat_kv): heads ${outShape[0]} != ${x[0]} * ${attrs.groups}`);
				}
			}
		}
	} else if (op === 'qk_dot') {
		if (inShapes.length >= 2) {
			const [q, k] = inShapes;
			if (q.length === 3 && k.length === 3) {
				if (q[0] !== k[0] || q[2] !== k[2]) errors.push(`${nid} (qk_dot): incompatible Q=[${q}] and K=[${k}]`);
				const expected = [q[0], q[1], k[1]];
				if (!arrEq(outShape, expected)) errors.push(`${nid} (qk_dot): expected [${expected}], got [${outShape}]`);
			} else if (q.length === 3 && k.length === 2) {
				if (q[2] !== k[1]) errors.push(`${nid} (qk_dot): head dim mismatch Q=[${q}] vs K=[${k}]`);
				const expected = [q[0], q[1], k[0]];
				if (!arrEq(outShape, expected)) errors.push(`${nid} (qk_dot): expected [${expected}], got [${outShape}]`);
			}
		}
	} else if (op === 'sparse_attention') {
		if (inShapes.length >= 2) {
			const [q, kv] = inShapes;
			if (q.length === 3 && kv.length === 2) {
				if (q[2] !== kv[1]) errors.push(`${nid} (sparse_attention): head dim ${q[2]} != KV dim ${kv[1]}`);
				const expected = [q[0], q[1], kv[0]];
				if (!arrEq(outShape, expected)) errors.push(`${nid} (sparse_attention): expected [${expected}], got [${outShape}]`);
			}
		}
	} else if (op === 'weighted_values') {
		if (inShapes.length >= 2) {
			const [a, v] = inShapes;
			if (a.length === 3 && v.length === 3) {
				if (a[0] !== v[0] || a[2] !== v[1]) errors.push(`${nid} (weighted_values): incompatible A=[${a}] and V=[${v}]`);
				const expected = [a[0], a[1], v[2]];
				if (!arrEq(outShape, expected)) errors.push(`${nid} (weighted_values): expected [${expected}], got [${outShape}]`);
			} else if (a.length === 3 && v.length === 2) {
				if (a[2] !== v[0]) errors.push(`${nid} (weighted_values): seq length mismatch A=[${a}] vs V=[${v}]`);
				const expected = [a[0], a[1], v[1]];
				if (!arrEq(outShape, expected)) errors.push(`${nid} (weighted_values): expected [${expected}], got [${outShape}]`);
			}
		}
	} else if (op === 'concat_heads' || op === 'reshape_groups') {
		if (inShapes.length >= 1 && prod(inShapes[0]) !== prod(outShape)) {
			errors.push(`${nid} (${op}): element count ${prod(inShapes[0])} != ${prod(outShape)}`);
		}
	} else if (['scale', 'causal_mask', 'softmax', 'gelu', 'silu', 'relu', 'relu2', 'sigmoid', 'tanh', 'softcap', 'rope', 'per_layer_embedding', 'loop_blend'].includes(op)) {
		if (inShapes.length >= 1 && !arrEq(outShape, inShapes[0])) {
			errors.push(`${nid} (${op}): output [${outShape}] != input [${inShapes[0]}]`);
		}
	} else if (['add', 'residual_add', 'gated_residual', 'multiply', 'swiglu'].includes(op)) {
		if (inShapes.length >= 2) {
			if (!arrEq(inShapes[0], inShapes[1])) {
				errors.push(`${nid} (${op}): operand shapes [${inShapes[0]}] vs [${inShapes[1]}]`);
			}
			if (!arrEq(outShape, inShapes[0])) {
				errors.push(`${nid} (${op}): output [${outShape}] != operand [${inShapes[0]}]`);
			}
		}
	} else if (op === 'concat_kv') {
		if (inShapes.length >= 1) {
			const totalT = inShapes.reduce((s, sh) => s + sh[0], 0);
			const expected = [totalT, ...inShapes[0].slice(1)];
			if (!arrEq(outShape, expected)) {
				errors.push(`${nid} (concat_kv): expected [${expected}], got [${outShape}]`);
			}
		}
	} else if (op === 'compress_pool') {
		if (inShapes.length >= 2 && Number.isInteger(attrs.compress_ratio) && attrs.compress_ratio > 0) {
			const expected = [Math.floor(inShapes[0][0] / attrs.compress_ratio), ...inShapes[0].slice(1)];
			if (!arrEq(outShape, expected)) errors.push(`${nid} (compress_pool): expected [${expected}], got [${outShape}]`);
		}
	} else if (op === 'expand_copies') {
		if (inShapes.length >= 1 && Number.isInteger(attrs.copies)) {
			const expected = [inShapes[0][0], attrs.copies, inShapes[0][1]];
			if (!arrEq(outShape, expected)) errors.push(`${nid} (expand_copies): expected [${expected}], got [${outShape}]`);
		}
	} else if (op === 'hc_pre') {
		if (inShapes.length >= 1 && inShapes[0].length === 3) {
			const expected = [inShapes[0][0], inShapes[0][2]];
			if (!arrEq(outShape, expected)) errors.push(`${nid} (hc_pre): expected [${expected}], got [${outShape}]`);
		}
	} else if (op === 'hc_post') {
		if (inShapes.length >= 2 && !arrEq(outShape, inShapes[1])) {
			errors.push(`${nid} (hc_post): output [${outShape}] != stream [${inShapes[1]}]`);
		}
	} else if (op === 'topk' || op === 'lookahead_index') {
		const k = attrs.top_k || attrs.topk;
		if (Number.isInteger(k) && outShape[outShape.length - 1] !== k) {
			errors.push(`${nid} (${op}): trailing dim ${outShape[outShape.length - 1]} != k=${k}`);
		}
	} else if (op === 'delta_scan') {
		if (inShapes.length >= 3) {
			if (!arrEq(outShape, inShapes[0])) {
				errors.push(`${nid} (delta_scan): output [${outShape}] != query [${inShapes[0]}]`);
			}
			if (!arrEq(inShapes[1], inShapes[0]) || !arrEq(inShapes[2], inShapes[0])) {
				errors.push(`${nid} (delta_scan): mismatched Q/K/V head shapes`);
			}
		}
	} else if (op === 'moe_experts') {
		if (inShapes.length >= 2 && !arrEq(outShape, inShapes[0])) {
			errors.push(`${nid} (moe_experts): output [${outShape}] != input [${inShapes[0]}]`);
		}
	} else if (op === 'engram_lookup') {
		if (inShapes.length >= 1) {
			const expected = [inShapes[0][0], inShapes[0][inShapes[0].length - 1]];
			if (!arrEq(outShape, expected)) errors.push(`${nid} (engram_lookup): expected [${expected}], got [${outShape}]`);
		}
	} else if (op === 'engram_add') {
		if (inShapes.length >= 2 && !arrEq(outShape, inShapes[0])) {
			errors.push(`${nid} (engram_add): output [${outShape}] != residual [${inShapes[0]}]`);
		}
	} else if (op === 'argmax') {
		if (inShapes.length >= 1 && !arrEq(outShape, inShapes[0].slice(0, -1))) {
			errors.push(`${nid} (argmax): expected [${inShapes[0].slice(0, -1)}], got [${outShape}]`);
		}
	} else if (op === 'patch_embed') {
		if (inShapes.length >= 1 && wShape) {
			const x = inShapes[0];
			if (wShape.length === 4 && x.length === 3) {
				const [outC, inC, kh, kw] = wShape;
				if (x[0] !== inC) errors.push(`${nid} (patch_embed): input channels ${x[0]} != weight in_channels ${inC}`);
				const [sh, sw] = pair(attrs.stride || attrs.patch_size, kh);
				const [ph, pw] = pair(attrs.padding, 0);
				const hOut = Math.floor((x[1] + 2 * ph - kh) / sh) + 1;
				const wOut = Math.floor((x[2] + 2 * pw - kw) / sw) + 1;
				const expSeq = [hOut * wOut, outC];
				const exp3d = [outC, hOut, wOut];
				if (!arrEq(outShape, expSeq) && !arrEq(outShape, exp3d)) {
					errors.push(`${nid} (patch_embed): expected [${expSeq}] (or [${exp3d}]), got [${outShape}]`);
				}
			} else if (wShape.length === 2 && x.length === 2) {
				const [outF, inF] = wShape;
				if (x[1] !== inF) errors.push(`${nid} (patch_embed): patch dim ${x[1]} != weight in_features ${inF}`);
				const expected = [x[0], outF];
				if (!arrEq(outShape, expected)) errors.push(`${nid} (patch_embed): expected [${expected}], got [${outShape}]`);
			}
		}
	} else if (op === 'conv2d') {
		if (inShapes.length >= 1 && wShape && wShape.length === 4 && inShapes[0].length === 3) {
			const x = inShapes[0];
			const [outC, inCG, kh, kw] = wShape;
			const groups = Number.isInteger(attrs.groups) ? attrs.groups : 1;
			if (x[0] % groups !== 0 || Math.floor(x[0] / groups) !== inCG) {
				errors.push(`${nid} (conv2d): input channels ${x[0]} incompatible with weight [${wShape}] (groups=${groups})`);
			}
			const [sh, sw] = pair(attrs.stride, 1);
			const [ph, pw] = pair(attrs.padding, 0);
			const [dh, dw] = pair(attrs.dilation, 1);
			const hOut = Math.floor((x[1] + 2 * ph - dh * (kh - 1) - 1) / sh) + 1;
			const wOut = Math.floor((x[2] + 2 * pw - dw * (kw - 1) - 1) / sw) + 1;
			const exp3d = [outC, hOut, wOut];
			const expSeq = [hOut * wOut, outC];
			if (attrs.flatten) {
				if (!arrEq(outShape, expSeq)) errors.push(`${nid} (conv2d): expected [${expSeq}], got [${outShape}]`);
			} else if (!arrEq(outShape, exp3d)) {
				errors.push(`${nid} (conv2d): expected [${exp3d}], got [${outShape}]`);
			}
		}
	} else if (op === 'conv1d' || op === 'depthwise_conv') {
		if (inShapes.length >= 1 && wShape && wShape.length === 3 && inShapes[0].length === 2) {
			const x = inShapes[0];
			const [outC, inCG, k] = wShape;
			const layout = attrs.layout || 'TC';
			const [tIn, cIn] = layout === 'CT' ? [x[1], x[0]] : [x[0], x[1]];
			const groups = Number.isInteger(attrs.groups) ? attrs.groups : (op === 'depthwise_conv' ? cIn : 1);
			if (op === 'depthwise_conv' && (groups !== cIn || outC !== cIn || inCG !== 1)) {
				errors.push(`${nid} (depthwise_conv): expected depthwise weight [${cIn}, 1, ${k}], got [${wShape}]`);
			} else if (cIn % groups !== 0 || Math.floor(cIn / groups) !== inCG) {
				errors.push(`${nid} (${op}): input channels ${cIn} incompatible with weight [${wShape}] (groups=${groups})`);
			}
			const stride = Number.isInteger(attrs.stride) ? attrs.stride : 1;
			const dilation = Number.isInteger(attrs.dilation) ? attrs.dilation : 1;
			const padding = attrs.padding ?? 0;
			const tOut = (attrs.causal || padding === 'same')
				? Math.floor((tIn + stride - 1) / stride)
				: Math.floor((tIn + 2 * Number(padding) - dilation * (k - 1) - 1) / stride) + 1;
			const expected = layout === 'CT' ? [outC, tOut] : [tOut, outC];
			if (!arrEq(outShape, expected)) errors.push(`${nid} (${op}): expected [${expected}], got [${outShape}]`);
		}
	} else if (op === 'pool2d') {
		if (inShapes.length >= 1) {
			const x = inShapes[0];
			const [kh, kw] = pair(attrs.kernel_size || attrs.pool_factor, 2);
			const [sh, sw] = pair(attrs.stride, kh);
			const [ph, pw] = pair(attrs.padding, 0);
			if (x.length === 3) {
				const hOut = Math.floor((x[1] + 2 * ph - kh) / sh) + 1;
				const wOut = Math.floor((x[2] + 2 * pw - kw) / sw) + 1;
				const expected = [x[0], hOut, wOut];
				if (!arrEq(outShape, expected)) errors.push(`${nid} (pool2d): expected [${expected}], got [${outShape}]`);
			} else if (x.length === 2) {
				let expected;
				if (Number.isInteger(attrs.grid_h) && Number.isInteger(attrs.grid_w)) {
					if (attrs.grid_h * attrs.grid_w !== x[0]) {
						errors.push(`${nid} (pool2d): grid ${attrs.grid_h}x${attrs.grid_w} != tokens ${x[0]}`);
					}
					const hOut = Math.floor((attrs.grid_h + 2 * ph - kh) / sh) + 1;
					const wOut = Math.floor((attrs.grid_w + 2 * pw - kw) / sw) + 1;
					expected = [hOut * wOut, x[1]];
				} else {
					const factor = kh * kw;
					if (x[0] % factor !== 0) errors.push(`${nid} (pool2d): token count ${x[0]} not divisible by ${kh}x${kw}`);
					expected = [Math.floor(x[0] / factor), x[1]];
				}
				if (!arrEq(outShape, expected)) errors.push(`${nid} (pool2d): expected [${expected}], got [${outShape}]`);
			}
		}
	} else if (op === 'ssm_scan') {
		if (inShapes.length >= 1) {
			const x = inShapes[0];
			if (!arrEq(outShape, x)) errors.push(`${nid} (ssm_scan): output [${outShape}] != input x [${x}]`);
			const tSeq = x[0];
			for (let i = 1; i < inShapes.length; i++) {
				if (inShapes[i][0] !== tSeq) errors.push(`${nid} (ssm_scan): input[${i}] seq len ${inShapes[i][0]} != ${tSeq}`);
			}
			if (Number.isInteger(attrs.n_heads) && Number.isInteger(attrs.head_dim) && x.length === 2) {
				if (x[1] !== attrs.n_heads * attrs.head_dim) {
					errors.push(`${nid} (ssm_scan): d_inner ${x[1]} != ${attrs.n_heads} * ${attrs.head_dim}`);
				}
			}
			const nGroups = Number.isInteger(attrs.n_groups) ? attrs.n_groups : 1;
			if (Number.isInteger(attrs.d_state) && inShapes.length >= 3) {
				const expBC = nGroups * attrs.d_state;
				if (inShapes[1][inShapes[1].length - 1] !== expBC) {
					errors.push(`${nid} (ssm_scan): B width ${inShapes[1][inShapes[1].length - 1]} != ${expBC}`);
				}
				if (inShapes[2][inShapes[2].length - 1] !== expBC) {
					errors.push(`${nid} (ssm_scan): C width ${inShapes[2][inShapes[2].length - 1]} != ${expBC}`);
				}
			}
			if (Number.isInteger(attrs.n_heads) && inShapes.length >= 4) {
				const dtW = inShapes[3][inShapes[3].length - 1];
				if (dtW !== attrs.n_heads && dtW !== x[x.length - 1]) {
					errors.push(`${nid} (ssm_scan): dt width ${dtW} != n_heads (${attrs.n_heads})`);
				}
			}
		}
	} else if (op === 'modality_merge') {
		if (inShapes.length >= 2) {
			const hidden = inShapes[0][inShapes[0].length - 1];
			for (let i = 0; i < inShapes.length; i++) {
				if (inShapes[i].length !== 2 || inShapes[i][inShapes[i].length - 1] !== hidden) {
					errors.push(`${nid} (modality_merge): input[${i}] [${inShapes[i]}] hidden dim != ${hidden}`);
				}
			}
			const mode = attrs.mode || 'concat';
			const expected = mode === 'replace'
				? [...inShapes[0]]
				: [inShapes.reduce((sum, s) => sum + s[0], 0), hidden];
			if (!arrEq(outShape, expected)) {
				errors.push(`${nid} (modality_merge/${mode}): expected [${expected}], got [${outShape}]`);
			}
		}
	} else if (op === 'cross_attention') {
		if (inShapes.length >= 3) {
			const [q, k, v] = inShapes;
			if (q.length === 3 && k.length === 3 && v.length === 3) {
				if (q[0] !== k[0] || k[0] !== v[0]) errors.push(`${nid} (cross_attention): head count mismatch`);
				if (q[2] !== k[2] || k[1] !== v[1]) errors.push(`${nid} (cross_attention): dim/seq mismatch`);
				const expected = [q[0], q[1], v[2]];
				if (!arrEq(outShape, expected)) errors.push(`${nid} (cross_attention): expected [${expected}], got [${outShape}]`);
			}
		} else if (inShapes.length === 2) {
			const [q, enc] = inShapes;
			if (q.length === 3 && enc.length === 3) {
				if (q[0] !== enc[0] || q[2] !== enc[2]) errors.push(`${nid} (cross_attention): incompatible Q/K`);
				const expected = [q[0], q[1], enc[1]];
				if (!arrEq(outShape, expected)) errors.push(`${nid} (cross_attention): expected [${expected}], got [${outShape}]`);
			} else if (q.length === 2 && enc.length === 2) {
				if (q[1] !== enc[1]) errors.push(`${nid} (cross_attention): hidden dim mismatch`);
				if (!arrEq(outShape, q)) errors.push(`${nid} (cross_attention): expected [${q}], got [${outShape}]`);
			}
		}
	}
	return errors;
}

export function verifySkeleton(data, extraChecks = []) {
	const errors = [];
	const checks = [];
	const nodes = (data && data.graph && Array.isArray(data.graph.nodes)) ? data.graph.nodes : [];
	const edges = (data && data.graph && Array.isArray(data.graph.edges)) ? data.graph.edges : [];
	const tensors = (data && data.tensors) || {};

	const nodeById = new Map();
	for (const node of nodes) nodeById.set(node.id, node);

	// 1. Graph & edge integrity
	const graphErrors = [];
	if (nodeById.size !== nodes.length) graphErrors.push('Duplicate node IDs detected');
	const producer = new Map();
	for (const node of nodes) {
		if (!node.output) {
			graphErrors.push(`${node.id}: missing output`);
			continue;
		}
		if (producer.has(node.output)) graphErrors.push(`Tensor ${node.output} has multiple producers`);
		producer.set(node.output, node.id);
	}

	const edgeKeys = new Set();
	const edgesByTarget = new Map();
	const edgeCounts = {};
	for (const edge of edges) {
		const kind = edge.kind || 'data';
		edgeCounts[kind] = (edgeCounts[kind] || 0) + 1;
		const label = `${edge.from} -> ${edge.to} [${edge.tensor}]`;
		if (!VALID_KINDS.has(kind)) graphErrors.push(`${label}: unknown kind ${kind}`);
		if (!nodeById.has(edge.from) || !nodeById.has(edge.to)) {
			graphErrors.push(`${label}: missing endpoint node`);
			continue;
		}
		if (!tensors[edge.tensor]) graphErrors.push(`${label}: missing tensor`);
		if (producer.get(edge.tensor) !== edge.from) {
			graphErrors.push(`${label}: tensor producer mismatch`);
		}
		const key = `${edge.from}|${edge.to}|${edge.tensor}`;
		if (edgeKeys.has(key)) graphErrors.push(`${label}: duplicate edge`);
		edgeKeys.add(key);
		const tk = `${edge.to}|${edge.tensor}`;
		if (!edgesByTarget.has(tk)) edgesByTarget.set(tk, []);
		edgesByTarget.get(tk).push(edge);

		const target = nodeById.get(edge.to);
		if (kind === 'data' && !(target.inputs || []).includes(edge.tensor)) {
			graphErrors.push(`${label}: target does not consume tensor`);
		} else if (kind === 'residual' && target.op !== 'input') {
			graphErrors.push(`${label}: residual edge must target an input node`);
		} else if (kind === 'shared_kv' && target.op !== 'cache_read') {
			graphErrors.push(`${label}: shared_kv edge must target a cache_read node`);
		}
	}

	const externalInputs = new Set();
	for (const node of nodes) {
		if (node.op === 'input') continue;
		for (const tid of node.inputs || []) {
			if (!producer.has(tid)) {
				externalInputs.add(tid);
				continue;
			}
			const inc = edgesByTarget.get(`${node.id}|${tid}`) || [];
			if (inc.length !== 1) graphErrors.push(`${node.id}: input ${tid} has ${inc.length} incoming edges`);
		}
	}

	let paramRefs = 0;
	for (const node of nodes) {
		const w = node.attrs && node.attrs.weight;
		if (w) {
			paramRefs += 1;
			if (!tensors[w]) graphErrors.push(`${node.id}: missing weight ${w}`);
			else if (tensors[w].role !== 'parameter') graphErrors.push(`${node.id}: weight ${w} is not a parameter`);
		}
	}

	const adj = new Map(nodes.map((n) => [n.id, new Set()]));
	const indeg = new Map(nodes.map((n) => [n.id, 0]));
	for (const e of edges) {
		if (adj.has(e.from) && adj.has(e.to) && !adj.get(e.from).has(e.to)) {
			adj.get(e.from).add(e.to);
			indeg.set(e.to, (indeg.get(e.to) || 0) + 1);
		}
	}
	const q = [...indeg.entries()].filter(([, d]) => d === 0).map(([id]) => id);
	let visited = 0;
	while (q.length) {
		const cur = q.pop();
		visited += 1;
		for (const nxt of adj.get(cur) || []) {
			const nextDeg = indeg.get(nxt) - 1;
			indeg.set(nxt, nextDeg);
			if (nextDeg === 0) q.push(nxt);
		}
	}
	if (visited !== nodes.length) graphErrors.push('Graph contains a cycle');

	errors.push(...graphErrors);
	checks.push({
		id: 'graph_integrity',
		title: 'Graph & edge integrity (DAG)',
		ok: graphErrors.length === 0,
		detail: `${nodes.length} nodes · ${edges.length} edges · ${paramRefs} weight refs · acyclic`,
		errors: graphErrors,
	});

	// 2. Data-flow reachability & dead-end ops
	const flowErrors = [];
	const hasIncoming = new Set(edges.map((e) => e.to));
	const roots = nodes.filter((n) => !hasIncoming.has(n.id)).map((n) => n.id);
	const reachable = new Set();
	const bfs = [...roots];
	while (bfs.length) {
		const cur = bfs.shift();
		if (reachable.has(cur)) continue;
		reachable.add(cur);
		for (const nxt of adj.get(cur) || []) {
			if (!reachable.has(nxt)) bfs.push(nxt);
		}
	}
	const unreachable = nodes.filter((n) => !reachable.has(n.id)).map((n) => n.id);
	if (unreachable.length) flowErrors.push(`Unreachable nodes: ${unreachable.slice(0, 6).join(', ')}`);
	const deadEnds = nodes
		.filter((n) => (adj.get(n.id)?.size || 0) === 0 && n.section !== 'output')
		.map((n) => n.id);
	if (deadEnds.length) flowErrors.push(`Dead-end non-output nodes: ${deadEnds.join(', ')}`);

	errors.push(...flowErrors);
	checks.push({
		id: 'dataflow_reachability',
		title: 'Data-flow reachability & continuity',
		ok: flowErrors.length === 0,
		detail: flowErrors.length === 0
			? `${reachable.size}/${nodes.length} nodes reachable from ${roots.length} root(s) · 0 dead ends`
			: `${flowErrors.length} connectivity issue(s)`,
		errors: flowErrors,
	});

	// 3. Tensor shape propagation
	const shapeErrors = [];
	for (const node of nodes) {
		shapeErrors.push(...checkOpShapes(node, tensors));
	}
	for (const edge of edges) {
		if (edge.kind === 'residual' || edge.kind === 'shared_kv') {
			const src = nodeById.get(edge.from);
			const dst = nodeById.get(edge.to);
			if (src && dst) {
				const sSh = getShape(tensors, src.output);
				const dSh = getShape(tensors, dst.output);
				if (!arrEq(sSh, dSh)) {
					shapeErrors.push(`${edge.from} -> ${edge.to} (${edge.kind}): [${sSh}] != [${dSh}]`);
				}
			}
		}
	}
	errors.push(...shapeErrors);
	checks.push({
		id: 'shape_propagation',
		title: 'Tensor shape & matrix math propagation',
		ok: shapeErrors.length === 0,
		detail: shapeErrors.length === 0
			? `All ${nodes.length} ops & cross-layer edges pass exact dimension math`
			: `${shapeErrors.length} shape mismatch(es)`,
		errors: shapeErrors,
	});

	// 4. Config & layer-schedule alignment
	const configErrors = [];
	const model = data.model || {};
	const cfg = model.config || {};
	const schedule = model.layer_schedule;
	const layers = cfg.num_logical_passes || cfg.num_hidden_layers || cfg.n_layer;
	if (Array.isArray(schedule) && Number.isInteger(layers) && schedule.length !== layers) {
		configErrors.push(`Layer schedule has ${schedule.length} entries, config says ${layers}`);
	}
	const hiddenCfg = cfg.hidden_size || cfg.n_embd;
	const vocabCfg = cfg.vocab_size;
	if (Number.isInteger(hiddenCfg)) {
		for (const en of nodes.filter((n) => n.op === 'embedding_lookup')) {
			const sh = getShape(tensors, en.output);
			if (sh && sh[sh.length - 1] !== hiddenCfg) {
				configErrors.push(`${en.id} dim ${sh[sh.length - 1]} != config hidden_size ${hiddenCfg}`);
			}
		}
	}
	if (Number.isInteger(vocabCfg)) {
		for (const ln of nodes.filter((n) => n.section === 'output' && n.op === 'linear')) {
			const sh = getShape(tensors, ln.output);
			if (sh && sh[sh.length - 1] !== vocabCfg) {
				configErrors.push(`${ln.id} vocab ${sh[sh.length - 1]} != config vocab_size ${vocabCfg}`);
			}
		}
	}
	errors.push(...configErrors);
	checks.push({
		id: 'config_alignment',
		title: 'Config & layer-schedule alignment',
		ok: configErrors.length === 0,
		detail: `${layers || '?'} layers · hidden ${hiddenCfg || '?'} · vocab ${vocabCfg || '?'}` +
			(Array.isArray(schedule) ? ` · ${schedule.length}-step schedule` : ''),
		errors: configErrors,
	});

	// Merge any extra checks (e.g. HF checkpoint weight map from Pyodide)
	for (const extra of extraChecks || []) {
		if (!checks.some((c) => c.id === extra.id)) {
			checks.push(extra);
			if (Array.isArray(extra.errors)) errors.push(...extra.errors);
		}
	}

	return {
		ok: errors.length === 0,
		nodes: nodes.length,
		edges: edges.length,
		edge_counts: edgeCounts,
		external_inputs: externalInputs.size,
		checks,
		errors,
	};
}
