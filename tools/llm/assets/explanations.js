/**
 * Rich, math-backed block explanations with KaTeX LaTeX rendering,
 * symbol glossaries, concrete tensor shape flows, and intuitive descriptions.
 */

export function renderLatex(container, latex, displayMode = true) {
	if (!container) return;
	container.textContent = '';
	if (!latex) return;
	if (typeof window !== 'undefined' && window.katex && typeof window.katex.render === 'function') {
		try {
			window.katex.render(latex, container, {
				displayMode,
				throwOnError: false,
				strict: false,
				trust: false,
			});
			return;
		} catch {
			// Fall through to plain text fallback
		}
	}
	container.textContent = latex;
}

function fmtCount(n) {
	if (!Number.isFinite(n)) return '';
	if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
	if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
	if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
	return String(n);
}

function fmtShape(shape) {
	return Array.isArray(shape) ? `[${shape.join(' × ')}]` : '—';
}

function tensorElements(shape) {
	if (!Array.isArray(shape) || !shape.length) return 0;
	return shape.reduce((acc, v) => acc * v, 1);
}

function sectionName(section) {
	const map = {
		embedding: 'Embedding',
		vision: 'Vision Encoder',
		audio: 'Audio Encoder',
		ssm: 'State Space (SSM)',
		encoder: 'Encoder',
		attention: 'Attention',
		mlp: 'MLP / FFN',
		output: 'Output Head',
	};
	return map[section] || 'Model';
}

export function buildBlockExplanation({ node, isWeight = false, tensorInfo = null, skeleton = null }) {
	const attrs = (node && node.attrs) || {};
	const label = (node && node.label) || 'Operation';
	const tensors = (skeleton && skeleton.tensors) || {};
	const nodes = (skeleton && skeleton.graph && skeleton.graph.nodes) || [];
	const edges = (skeleton && skeleton.graph && skeleton.graph.edges) || [];
	const nodeById = new Map(nodes.map((n) => [n.id, n]));

	const outShape = tensorInfo && Array.isArray(tensorInfo.shape) ? tensorInfo.shape : null;
	const inTensors = (node && Array.isArray(node.inputs) ? node.inputs : [])
		.map((id) => ({ id, info: tensors[id] }))
		.filter((x) => x.info);
	const weightId = attrs.weight;
	const weightInfo = weightId ? tensors[weightId] : null;

	// Connected upstream / downstream nodes for clickable Inspector navigation
	const upstream = [];
	const downstream = [];
	if (node && !isWeight) {
		for (const e of edges) {
			if (e.to === node.id && nodeById.has(e.from)) {
				const src = nodeById.get(e.from);
				upstream.push({
					id: src.id,
					label: src.label,
					kind: e.kind || 'data',
					shape: tensors[e.tensor]?.shape || null,
				});
			}
			if (e.from === node.id && nodeById.has(e.to)) {
				const dst = nodeById.get(e.to);
				downstream.push({
					id: dst.id,
					label: dst.label,
					kind: e.kind || 'data',
					shape: tensors[e.tensor]?.shape || null,
				});
			}
		}
	} else if (node && isWeight) {
		downstream.push({
			id: node.id,
			label: node.label,
			kind: 'weight',
			shape: tensors[node.output]?.shape || null,
		});
	}

	const shapeRows = [];
	if (isWeight) {
		const elems = tensorElements(outShape);
		shapeRows.push({ role: 'Parameter', name: tensorInfo?.label || weightId || 'W', shape: fmtShape(outShape) });
		if (elems) shapeRows.push({ role: 'Parameters', name: `${elems.toLocaleString()} weights`, shape: fmtCount(elems) });
		return {
			title: `${label} · Weight`,
			subtitle: `Fixed Parameter · ${sectionName(node?.section)}`,
			shortSummary: `Learned weight matrix for ${label} (${fmtCount(elems)} parameters). Frozen during inference.`,
			intuition: `This block represents the trained weight tensor stored in the model checkpoint for "${label}". During a forward pass, incoming token activations are multiplied by (or indexed into) these learned numbers. Skeleton mode displays its exact matrix dimensions without downloading the multi-gigabyte weight values.`,
			latex: outShape
				? `\\mathbf{W} \\in \\mathbb{R}^{${outShape.join(' \\times ')}}`
				: `\\mathbf{W} \\in \\mathbb{R}^{d_{\\text{out}} \\times d_{\\text{in}}}`,
			symbols: [
				{ sym: '\\mathbf{W}', meaning: `Learned parameter tensor (${tensorInfo?.label || 'weight'})` },
				...(outShape && outShape.length === 2
					? [
						{ sym: String(outShape[0]), meaning: 'Output features (or vocabulary / table rows)' },
						{ sym: String(outShape[1]), meaning: 'Input features (channels read per token)' },
					]
					: []),
			],
			shapeRows,
			meta: `Fixed parameter · ${fmtCount(elems)} params · values omitted`,
			upstream,
			downstream,
			nodeId: node?.id || null,
		};
	}

	for (const inp of inTensors) {
		shapeRows.push({ role: 'Input', name: inp.info.label || inp.id, shape: fmtShape(inp.info.shape) });
	}
	if (weightInfo) {
		const elems = tensorElements(weightInfo.shape);
		shapeRows.push({
			role: 'Weight',
			name: `${weightInfo.label || weightId} (${fmtCount(elems)})`,
			shape: fmtShape(weightInfo.shape),
		});
	}
	if (outShape) {
		shapeRows.push({ role: 'Output', name: tensorInfo?.label || node.output, shape: fmtShape(outShape) });
	}

	const eps = attrs.epsilon;
	const H = attrs.heads;
	const D = attrs.head_dim;
	const inF = attrs.input_features;
	const outF = attrs.output_features;
	const factor = attrs.factor;

	let shortSummary = `${label} transforms the incoming tensor.`;
	let intuition = `${label} performs the "${node.op}" operation on the incoming activation tensor.`;
	let latex = '';
	let symbols = [];
	let meta = '';

	switch (node.op) {
		case 'embedding_lookup':
			shortSummary = 'Turns each integer token ID into a dense vector by looking up a row in the embedding table.';
			intuition = `Language models cannot do math directly on text or token IDs. This lookup table stores one learned vector of length ${attrs.embedding_dim || (outShape ? outShape[outShape.length - 1] : 'd')} for every entry in the vocabulary. For each position in the prompt, it simply selects that row — no matrix multiplication is needed.`;
			latex = `\\mathbf{X}_t = \\mathbf{E}[\\text{id}_t] \\in \\mathbb{R}^{${attrs.embedding_dim || 'd'}}`;
			symbols = [
				{ sym: '\\mathbf{E}', meaning: `Embedding table of shape ${fmtShape(weightInfo?.shape)}` },
				{ sym: '\\text{id}_t', meaning: 'Integer token (or position) index at step t' },
				{ sym: '\\mathbf{X}_t', meaning: 'Output vector representing token t' },
			];
			meta = `${attrs.vocab_size ? `${Number(attrs.vocab_size).toLocaleString()} vocab × ` : ''}${attrs.embedding_dim || ''} dim`;
			break;

		case 'input':
			shortSummary = 'Residual stream entering this layer from the previous transformer block.';
			intuition = 'In a deep transformer, each layer receives the accumulated residual stream from the layer before it. Because large models repeat similar layer types dozens of times, this representative column shows the layer structure once and links its input back to the prior column.';
			latex = `\\mathbf{X}^{(\\ell)} = \\mathbf{X}^{(\\ell-1)}_{\\text{out}}`;
			symbols = [
				{ sym: '\\mathbf{X}^{(\\ell)}', meaning: `Input activations of shape ${fmtShape(outShape)}` },
			];
			meta = 'Representative layer entry';
			break;

		case 'cache_read':
			shortSummary = 'Reuses cached Keys, Values, or sparse index positions already computed by an earlier layer.';
			intuition = 'Computing fresh Key and Value projections at every single layer is expensive in memory bandwidth (KV cache). Shared-KV layers skip projecting K and V altogether and read the already-normalized, RoPE-rotated tensors produced by an earlier source layer.';
			latex = `\\mathbf{K}^{(\\ell)}, \\mathbf{V}^{(\\ell)} \\leftarrow \\text{Cache}[\\ell_{\\text{src}}]`;
			symbols = [
				{ sym: '\\ell_{\\text{src}}', meaning: 'Earlier KV-producing layer that owns this cache' },
				{ sym: fmtShape(outShape), meaning: 'Cached tensor shape reused without recomputation' },
			];
			meta = H && D ? `${H} shared KV heads · dim ${D}` : 'Cross-layer KV reuse';
			break;

		case 'rmsnorm': {
			const hasScale = Boolean(weightInfo);
			shortSummary = hasScale
				? 'Rescales each token vector to unit root-mean-square magnitude, then multiplies by learned channel scales.'
				: 'Rescales each token vector to unit root-mean-square magnitude (no learned scale or mean subtraction).';
			intuition = `Deep networks suffer from activation drift where vector magnitudes explode or vanish across layers. RMSNorm keeps every token vector at a steady scale by dividing by its root-mean-square norm${hasScale ? ', then lets the model re-weight individual channels with a learned vector γ' : ''}. Compared to LayerNorm, skipping mean subtraction is faster with virtually identical quality.`;
			latex = hasScale
				? `\\mathbf{y} = \\frac{\\mathbf{x}}{\\sqrt{\\frac{1}{d}\\sum_{i=1}^{d} x_i^2 + \\varepsilon}} \\odot \\boldsymbol{\\gamma}`
				: `\\mathbf{y} = \\frac{\\mathbf{x}}{\\sqrt{\\frac{1}{d}\\sum_{i=1}^{d} x_i^2 + \\varepsilon}}`;
			symbols = [
				{ sym: '\\mathbf{x}', meaning: `Token vector of dimension d = ${outShape ? outShape[outShape.length - 1] : 'd'}` },
				{ sym: '\\varepsilon', meaning: `Tiny stability constant (${eps ?? '1e-6'}) preventing divide-by-zero` },
				...(hasScale ? [{ sym: '\\boldsymbol{\\gamma}', meaning: 'Learned per-channel scale vector' }] : []),
			];
			meta = `ε = ${eps ?? '1e-6'}${hasScale ? '' : ' · scale-free'}`;
			break;
		}

		case 'layernorm':
			shortSummary = 'Centers each token vector to zero mean and unit variance, then applies learned scale γ and shift β.';
			intuition = 'LayerNorm stabilizes training and inference by subtracting each token vector’s mean and dividing by its standard deviation across the feature dimension, then applying learned per-channel scale (γ) and bias (β) parameters.';
			latex = `\\mathbf{y} = \\frac{\\mathbf{x} - \\mu}{\\sqrt{\\sigma^2 + \\varepsilon}} \\odot \\boldsymbol{\\gamma} + \\boldsymbol{\\beta}`;
			symbols = [
				{ sym: '\\mu, \\sigma^2', meaning: 'Mean and variance computed across channels of one token' },
				{ sym: '\\boldsymbol{\\gamma}, \\boldsymbol{\\beta}', meaning: 'Learned per-channel scale and bias' },
				{ sym: '\\varepsilon', meaning: `Stability constant (${eps ?? '1e-5'})` },
			];
			meta = `ε = ${eps ?? '1e-5'}`;
			break;

		case 'linear': {
			const lower = label.toLowerCase();
			if (lower.includes('lm head') || lower.includes('mlm head')) {
				shortSummary = 'Scores every token in the entire vocabulary from the final hidden vector to produce next-token logits.';
				intuition = `After the final layer and norm, each token’s hidden vector (${inF || 'd'} dims) is dot-producted against every vocabulary vector (${outF ? Number(outF).toLocaleString() : 'V'} tokens). The resulting raw scores ("logits") tell us how likely each vocabulary word is to come next.`;
			} else if (lower.includes('projector')) {
				shortSummary = `Maps modality encoder features (${inF || 'd_mod'} dims) into the shared language-model embedding space (${outF || 'd'} dims).`;
				intuition = `Vision and audio encoders operate in their own native feature spaces. This multimodal projector linearly aligns those modality tokens to the exact width and geometry of the text decoder’s hidden stream so they can be merged directly with text embeddings.`;
			} else if (lower.includes('ssm in')) {
				shortSummary = `Fused parallel projection expanding hidden state (${inF || 'd'}) into the gate Z, convolution inputs (X, B, C), and step-size Δt.`;
				intuition = `Unlike Mamba-1 which computes B, C, and Δt sequentially after the convolution, Mamba-2 produces the gate Z, state inputs (X, B, C), and per-head step sizes Δt in one parallel GEMM — maximizing GPU tensor-core utilization.`;
			} else if (lower.includes('pointwise')) {
				shortSummary = '1×1 pointwise convolution mixing information across channels at each audio time frame.';
				intuition = 'Paired with the depthwise Conv1D in a Conformer block: depthwise convolution mixes across neighboring time steps per channel, while this pointwise linear map mixes across all feature channels at each time step.';
			} else if (lower.includes('q ') || lower.includes('q_proj') || lower.includes('q projection')) {
				shortSummary = 'Projects each token vector into Query vectors ("what information am I looking for?").';
				intuition = `In self-attention, each token needs a Query vector to match against earlier tokens’ Keys. This matrix multiplication maps the ${inF || 'd'}-dim hidden state into ${outF || 'd_q'} Query channels (which are then split across attention heads).`;
			} else if (lower.includes('k ') || lower.includes('k projection')) {
				shortSummary = 'Projects each token vector into Key vectors ("what information do I contain?").';
				intuition = `Keys act like searchable index labels for each token. Queries dot-product against Keys to decide attention weights. Mapping ${inF || 'd'} → ${outF || 'd_k'} channels (often smaller than Q under GQA) shrinks the KV cache.`;
			} else if (lower.includes('v ') || lower.includes('v projection')) {
				shortSummary = 'Projects each token vector into Value vectors ("what content should I pass along if attended to?").';
				intuition = `Once attention weights decide how much to focus on each earlier token, those weights blend the Value vectors. This projection maps ${inF || 'd'} → ${outF || 'd_v'} Value channels.`;
			} else if (lower.includes('latent')) {
				shortSummary = `Projects tokens through a shared low-rank latent bottleneck (${inF || 'd'} → ${outF || 'd_lat'}) before/between sparse experts.`;
				intuition = `Stable LatentMoE compresses or expands activations through a tighter shared latent manifold so hundreds of tiny specialized experts share capacity efficiently with lower communication overhead.`;
			} else if (lower.includes('router') || lower.includes('moe')) {
				shortSummary = 'Scores every expert for each token so the top-k router can pick which experts run.';
				intuition = `In Mixture-of-Experts (MoE), not every token uses the same MLP weights. This tiny linear layer produces one affinity score per expert (${outF || 'E'} scores per token) so only the top-k experts are activated.`;
			} else if (lower.includes('gate') || lower.includes('up')) {
				shortSummary = 'Expands each token vector into the wider MLP hidden space to extract rich nonlinear features.';
				intuition = `The MLP expands each token from ${inF || 'd'} channels up to ${outF || 'd_ff'} channels so the nonlinear activation (GELU/SiLU) can separate complex concepts before projecting back down.`;
			} else if (lower.includes('down') || lower.includes('o proj') || lower.includes('output')) {
				shortSummary = 'Projects the intermediate representation back into the residual stream dimension.';
				intuition = `Mixes information across all channels (${inF || 'd_in'} → ${outF || 'd_out'}) and returns the vector to the model’s residual stream width so it can be added back cleanly.`;
			} else {
				shortSummary = `Applies a learned linear map (${inF || 'd_in'} → ${outF || 'd_out'} channels) independently to every token.`;
				intuition = `Every token vector is multiplied by the learned weight matrix Wᵀ, mixing all ${inF || 'input'} input channels into ${outF || 'output'} output channels independently at each sequence position.`;
			}
			latex = attrs.groups
				? `\\mathbf{Y}_g = \\mathbf{X}_g \\mathbf{W}_g^\\top \\quad (g = 1,\\dots,${attrs.groups})`
				: `\\mathbf{Y} = \\mathbf{X}\\mathbf{W}^\\top`;
			symbols = [
				{ sym: '\\mathbf{X}', meaning: `Input activations ${fmtShape(inTensors[0]?.info?.shape)}` },
				{ sym: '\\mathbf{W}', meaning: `Learned weight matrix ${fmtShape(weightInfo?.shape)}` },
				{ sym: '\\mathbf{Y}', meaning: `Projected output ${fmtShape(outShape)}` },
			];
			meta = (Number.isFinite(inF) && Number.isFinite(outF))
				? `${Number(inF).toLocaleString()} → ${Number(outF).toLocaleString()} channels${attrs.groups ? ` · ${attrs.groups} groups` : ''}`
				: '';
			break;
		}

		case 'slice':
			shortSummary = 'Splits a fused QKV tensor into separate Query, Key, or Value slices without extra math.';
			intuition = 'Some models compute Q, K, and V in a single fused matrix multiply for GPU efficiency. This slice simply selects the contiguous channel range belonging to one of Q, K, or V.';
			latex = `\\mathbf{Y} = \\mathbf{X}_{[:,\\; ${attrs.start ?? 'a'}:${attrs.stop ?? 'b'}]}`;
			symbols = [
				{ sym: `${attrs.start ?? 'a'}:${attrs.stop ?? 'b'}`, meaning: 'Selected channel range along the feature axis' },
			];
			meta = attrs.start !== undefined ? `channels [${attrs.start}, ${attrs.stop})` : '';
			break;

		case 'reshape_heads':
			shortSummary = `Splits the flat channel vector into ${H || 'H'} independent attention heads of size ${D || 'd_k'}.`;
			intuition = `Multi-head attention lets the model track multiple relationships in parallel (e.g., syntax, coreference, local patterns). Reshaping reinterprets the ${H && D ? H * D : 'H·d'} channels as ${H || 'H'} separate stacks of ${D || 'd'}-dim vectors — zero extra FLOPs, just changing tensor layout.`;
			latex = `\\mathbb{R}^{T \\times (H \\cdot d_k)} \\;\\longrightarrow\\; \\mathbb{R}^{H \\times T \\times d_k}`;
			symbols = [
				{ sym: 'H', meaning: `Number of heads (${H || '—'})` },
				{ sym: 'T', meaning: `Sequence length (${outShape ? outShape[1] : 'T'})` },
				{ sym: 'd_k', meaning: `Dimension per head (${D || '—'})` },
			];
			meta = H && D ? `${H} heads × ${D} dim` : '';
			break;

		case 'rope': {
			const partial = attrs.partial_rotary_factor && attrs.partial_rotary_factor < 1;
			shortSummary = attrs.inverse
				? 'Applies the inverse rotary angle to undo positional rotation on the output.'
				: 'Rotates pairs of features by position-dependent angles so Q·K dot products naturally encode relative distance.';
			intuition = `Attention by itself is permutation-invariant — it doesn’t know word order. RoPE pairs adjacent channels into 2D coordinates and rotates each pair by an angle proportional to token position m. Because rotating Q by m and K by n makes QᵀK depend only on (m − n), attention automatically becomes relative-position aware${partial ? ` (applied to ${Math.round(attrs.partial_rotary_factor * 100)}% of head dims here)` : ''}.`;
			latex = `\\begin{pmatrix} x'_{2i} \\\\ x'_{2i+1} \\end{pmatrix} = \\begin{pmatrix} \\cos(m\\theta_i) & -\\sin(m\\theta_i) \\\\ \\sin(m\\theta_i) & \\cos(m\\theta_i) \\end{pmatrix} \\begin{pmatrix} x_{2i} \\\\ x_{2i+1} \\end{pmatrix}, \\quad \\theta_i = ${attrs.theta ? Number(attrs.theta).toLocaleString() : '10000'}^{-2i/d}`;
			symbols = [
				{ sym: 'm', meaning: 'Token position index in the sequence' },
				{ sym: '\\theta_i', meaning: `Base frequency (base = ${attrs.theta ? Number(attrs.theta).toLocaleString() : '10,000'})` },
			];
			meta = `θ = ${attrs.theta ? Number(attrs.theta).toLocaleString() : '10,000'}${partial ? ` · ${Math.round(attrs.partial_rotary_factor * 100)}% rotary` : ''}`;
			break;
		}

		case 'repeat_kv':
			shortSummary = `Duplicates each Key/Value head ${attrs.groups || 'G'}× so every Query head has a matching K/V head (GQA).`;
			intuition = `Grouped-Query Attention (GQA) stores fewer K/V heads than Q heads to drastically cut memory bandwidth and KV-cache size. Before computing QKᵀ and A·V, each KV head is broadcast across its group of ${attrs.groups || 'G'} query heads.`;
			latex = `\\mathbf{K}_{h} = \\mathbf{K}^{\\text{kv}}_{\\lfloor h / G \\rfloor}, \\quad G = \\frac{H_q}{H_{kv}} = ${attrs.groups || 'G'}`;
			symbols = [
				{ sym: 'G', meaning: `Group size (${attrs.groups || 'G'} query heads share 1 KV head)` },
				{ sym: 'H_q, H_{kv}', meaning: `Query heads vs stored KV heads` },
			];
			meta = attrs.groups ? `${attrs.groups} Q heads per KV head` : 'GQA broadcast';
			break;

		case 'qk_dot':
			shortSummary = 'Computes pairwise similarity scores between every Query token and every Key token inside each head.';
			intuition = `Each entry S[h, i, j] measures how relevant token j’s Key is to token i’s Query in head h. High dot products mean "token i should pay strong attention to token j." This produces a T × T attention score grid per head.`;
			latex = `\\mathbf{S}_h = \\mathbf{Q}_h \\mathbf{K}_h^\\top \\in \\mathbb{R}^{T \\times T}`;
			symbols = [
				{ sym: '\\mathbf{Q}_h, \\mathbf{K}_h', meaning: `Query and Key matrices for head h (dim ${D || 'd_k'})` },
				{ sym: 'S_{h,i,j}', meaning: 'Raw compatibility score from query token i to key token j' },
			];
			meta = H && D ? `${H} heads · dot product over ${D} dims` : '';
			break;

		case 'scale':
			shortSummary = `Divides raw QKᵀ scores by √d_k so dot products stay well-behaved before softmax.`;
			intuition = `When vectors have dimension d_k, their dot product’s variance grows proportionally to d_k. Without dividing by √d_k, large scores push softmax into extreme 0/1 saturation where gradients vanish. Scaling restores unit variance.`;
			latex = `\\tilde{\\mathbf{S}}_h = \\frac{\\mathbf{S}_h}{\\sqrt{d_k}} ${factor ? `\\approx ${Number(factor).toFixed(4)} \\, \\mathbf{S}_h` : ''}`;
			symbols = [
				{ sym: 'd_k', meaning: `Head dimension (${D || (factor ? Math.round(1 / (factor * factor)) : 'd_k')})` },
			];
			meta = factor ? `scale = ${Number(factor).toFixed(4)}` : '1 / √d_k';
			break;

		case 'causal_mask':
			shortSummary = attrs.sliding_window
				? `Blocks future tokens AND tokens older than ${attrs.sliding_window} steps (sliding-window causal attention).`
				: 'Sets scores for future tokens (j > i) to −∞ so a token can never peek ahead.';
			intuition = attrs.sliding_window
				? `Autoregressive models predict left-to-right, so future positions are masked to −∞ (becoming 0 after softmax). Sliding-window attention additionally masks tokens further back than ${attrs.sliding_window} steps, keeping compute and KV cache O(T · W) instead of O(T²).`
				: 'During next-token prediction, token i must only attend to itself and earlier tokens (j ≤ i). Adding −∞ to all upper-triangular entries forces their softmax probability to exactly 0.';
			latex = attrs.sliding_window
				? `M_{i,j} = \\begin{cases} 0 & \\text{if } 0 \\le i - j < ${attrs.sliding_window} \\\\ -\\infty & \\text{otherwise} \\end{cases}`
				: `M_{i,j} = \\begin{cases} 0 & \\text{if } j \\le i \\\\ -\\infty & \\text{if } j > i \\end{cases}`;
			symbols = [
				{ sym: 'i, j', meaning: 'Query token position i and key token position j' },
				...(attrs.sliding_window ? [{ sym: String(attrs.sliding_window), meaning: 'Sliding window size W' }] : []),
			];
			meta = attrs.sliding_window ? `sliding window = ${attrs.sliding_window}` : 'strictly causal';
			break;

		case 'softmax':
			shortSummary = 'Converts each row of masked scores into positive attention probabilities summing to 1.';
			intuition = 'Softmax exponentiates scores (turning −∞ masked entries into 0) and divides by the row total. Each row now forms a probability distribution telling token i what percentage of its attention budget to give each earlier token.';
			latex = `A_{h,i,j} = \\frac{\\exp(\\tilde{S}_{h,i,j} - m_i)}{\\sum_{k} \\exp(\\tilde{S}_{h,i,k} - m_i)}`;
			symbols = [
				{ sym: 'm_i', meaning: 'Row maximum subtracted for numerical stability' },
				{ sym: 'A_{h,i,j}', meaning: 'Attention weight ∈ [0, 1] summing to 1 across j' },
			];
			meta = 'Row-wise probability normalization';
			break;

		case 'weighted_values':
			shortSummary = 'Combines Value vectors using the attention probabilities — the step where context actually moves between tokens.';
			intuition = 'This matrix multiply computes a weighted average of all Value vectors for every query position. If token i puts 70% attention on token 2 and 30% on token 5, its output becomes 0.7·V₂ + 0.3·V₅ — literally gathering context across the sequence.';
			latex = `\\mathbf{O}_h = \\mathbf{A}_h \\mathbf{V}_h = \\sum_{j} A_{h,i,j} \\, \\mathbf{V}_{h,j}`;
			symbols = [
				{ sym: '\\mathbf{A}_h', meaning: 'Attention probabilities from softmax' },
				{ sym: '\\mathbf{V}_h', meaning: 'Value vectors for head h' },
			];
			meta = H && D ? `${H} heads · output dim ${D}` : '';
			break;

		case 'concat_heads':
			shortSummary = 'Stitches all independent attention head outputs back into one combined vector per token.';
			intuition = 'Each attention head extracted a different aspect of the context in parallel. Concatenation places all head outputs side-by-side into a single vector per token so the output projection W_O can blend insights across heads.';
			latex = `\\mathbf{O} = \\operatorname{Concat}(\\mathbf{O}_1, \\mathbf{O}_2, \\dots, \\mathbf{O}_H) \\in \\mathbb{R}^{T \\times (H \\cdot d_k)}`;
			symbols = [
				{ sym: '\\mathbf{O}_h', meaning: `Output of head h` },
			];
			meta = outShape ? `flattened to ${fmtShape(outShape)}` : '';
			break;

		case 'residual_add':
		case 'add':
			shortSummary = 'Adds a sublayer’s update directly onto the running residual stream (skip connection).';
			intuition = 'Instead of overwriting the token representation at every layer, residual connections let each attention or MLP block propose an incremental edit f(x) added to x. This creates a clean gradient highway during training and lets early features persist all the way to the output.';
			latex = `\\mathbf{x}_{\\text{next}} = \\mathbf{x} + f(\\mathbf{x})`;
			symbols = [
				{ sym: '\\mathbf{x}', meaning: 'Skip-connection residual stream' },
				{ sym: 'f(\\mathbf{x})', meaning: 'Sublayer update (attention or MLP output)' },
			];
			meta = `Elementwise add · ${fmtShape(outShape)}`;
			break;

		case 'gelu':
			shortSummary = 'Smooth nonlinearity that lets positive features pass and softly suppresses negative ones.';
			intuition = 'Without a nonlinear activation between linear projections, stacked matrices would collapse into a single linear map. GELU weights each value by the Gaussian cumulative probability that it exceeds random noise, giving smooth gradients everywhere.';
			latex = `\\operatorname{GELU}(x) \\approx \\frac{x}{2}\\left(1 + \\tanh\\!\\left(\\sqrt{\\frac{2}{\\pi}}(x + 0.044715\\,x^3)\\right)\\right)`;
			symbols = [{ sym: 'x', meaning: 'Scalar activation at each MLP channel' }];
			meta = attrs.approximation || 'Gaussian Error Linear Unit';
			break;

		case 'silu':
			shortSummary = 'Smooth self-gated activation x · σ(x), used as the gating nonlinearity in SwiGLU MLPs.';
			intuition = 'SiLU (also called Swish) multiplies each activation by its own sigmoid σ(x). Positive activations grow linearly while negative ones gently dip below zero and fade out, yielding smoother optimization than ReLU.';
			latex = `\\operatorname{SiLU}(x) = x \\cdot \\sigma(x) = \\frac{x}{1 + e^{-x}}`;
			symbols = [{ sym: '\\sigma(x)', meaning: 'Logistic sigmoid function' }];
			meta = 'Swish / SiLU activation';
			break;

		case 'multiply':
			shortSummary = 'Multiplies the activated Gate branch elementwise by the Up branch (GeGLU / SwiGLU gating).';
			intuition = 'Gated Linear Units split the MLP expansion into two parallel projections: a "content" path (up) and a learned "valve" path (gate). Multiplying them elementwise lets the model dynamically open or close each hidden feature per token.';
			latex = `\\mathbf{h} = \\phi(\\mathbf{X}\\mathbf{W}_{\\text{gate}}^\\top) \\odot (\\mathbf{X}\\mathbf{W}_{\\text{up}}^\\top)`;
			symbols = [
				{ sym: '\\phi', meaning: 'Activation function (GELU or SiLU)' },
				{ sym: '\\odot', meaning: 'Elementwise (Hadamard) multiplication' },
			];
			meta = 'Gated MLP fusion';
			break;

		case 'swiglu':
			shortSummary = 'Computes SiLU(gate) ⊙ up with optional clamping for numerical stability.';
			intuition = 'Combines the SiLU-activated gate branch with the up-projection branch elementwise. Modern frontier models often clamp extreme values to stabilize FP8/BF16 training.';
			latex = `\\mathbf{h} = \\operatorname{SiLU}(\\mathbf{g}) \\odot \\mathbf{u}`;
			symbols = [
				{ sym: '\\mathbf{g}, \\mathbf{u}', meaning: 'Gate and up projection tensors' },
				...(attrs.clamp ? [{ sym: `\\pm ${attrs.clamp}`, meaning: 'Activation clamp limit' }] : []),
			];
			meta = attrs.clamp ? `clamped at ±${attrs.clamp}` : 'SwiGLU gating';
			break;

		case 'per_layer_embedding':
			shortSummary = 'Injects a compact per-layer token embedding directly into this layer’s residual stream (Gemma 4 PLE).';
			intuition = 'Gemma 4 gives every decoder layer a tiny dedicated lookup table (PLE) keyed by the original input token ID. Gating and adding it back in lets smaller models memorize rich token-specific facts without enlarging the main hidden dimension.';
			latex = `\\mathbf{x}' = \\mathbf{x} + \\mathbf{W}_{\\text{out}}\\bigl(\\sigma(\\mathbf{x}\\mathbf{W}_{\\text{gate}}^\\top) \\odot \\mathbf{e}_{\\text{PLE}}^{(\\ell)}\\bigr)`;
			symbols = [
				{ sym: '\\mathbf{e}_{\\text{PLE}}^{(\\ell)}', meaning: `Layer-specific embedding of dim ${attrs.per_layer_dim || 256}` },
			];
			meta = attrs.per_layer_dim ? `PLE dim = ${attrs.per_layer_dim}` : 'Gemma 4 PLE';
			break;

		case 'softcap':
			shortSummary = `Smoothly caps final logits inside (−${attrs.softcap || 30}, +${attrs.softcap || 30}) using tanh.`;
			intuition = 'Unbounded logits can grow arbitrarily large and destabilize training or over-sharpen probabilities. Softcapping passes logits through cap · tanh(x / cap), keeping small logits nearly linear while gently saturating extreme values.';
			latex = `\\tilde{z}_v = c \\cdot \\tanh\\!\\left(\\frac{z_v}{c}\\right), \\quad c = ${attrs.softcap || 30}`;
			symbols = [{ sym: 'c', meaning: `Softcap ceiling (${attrs.softcap || 30})` }];
			meta = `cap = ±${attrs.softcap || 30}`;
			break;

		case 'argmax':
			shortSummary = 'Selects the vocabulary token index with the highest predicted score.';
			intuition = 'Greedy decoding picks the single token with the highest probability/logit at each sequence position.';
			latex = `\\hat{y}_t = \\arg\\max_{v \\in \\mathcal{V}} P(v \\mid x_{\\le t})`;
			symbols = [{ sym: '\\mathcal{V}', meaning: 'Model vocabulary' }];
			meta = 'Greedy next-token selection';
			break;

		case 'expand_copies':
			shortSummary = `Replicates the token embedding into ${attrs.copies || 4} parallel residual streams for Hyper-Connections.`;
			intuition = 'Standard transformers carry a single residual stream of shape [T, d]. Hyper-Connections widen the highway into n parallel streams ([T, n, d]) that layers can dynamically mix, expanding representational capacity at tiny compute cost.';
			latex = `\\mathbf{H}^{(0)} = [\\mathbf{x},\\, \\mathbf{x},\\, \\dots,\\, \\mathbf{x}] \\in \\mathbb{R}^{T \\times ${attrs.copies || 4} \\times d}`;
			symbols = [{ sym: String(attrs.copies || 4), meaning: 'Number of parallel Hyper-Connection residual copies' }];
			meta = `${attrs.copies || 4} residual streams`;
			break;

		case 'hc_pre':
			shortSummary = `Mixes the ${attrs.copies || 4} parallel residual streams into a single sublayer input vector.`;
			intuition = 'Before running attention or MoE, Hyper-Connections compute a learned, token-dependent weighted sum of the parallel residual copies so the sublayer operates on a standard [T, d] input.';
			latex = `\\mathbf{x}_{\\text{sub}} = \\sum_{c=1}^{${attrs.copies || 4}} \\alpha_c(\\mathbf{H}) \\, \\mathbf{H}_c`;
			symbols = [{ sym: '\\alpha_c', meaning: 'Dynamic pre-mixing weight for stream c' }];
			meta = `${attrs.copies || 4} streams → 1 sublayer input`;
			break;

		case 'hc_post':
			shortSummary = `Writes the sublayer output back into all ${attrs.copies || 4} parallel residual streams via a learned mixing matrix.`;
			intuition = 'After attention or MoE completes, Hyper-Connections broadcast the update across the parallel streams while simultaneously mixing existing streams with a learned C × C matrix.';
			latex = `\\mathbf{H}'_c = \\beta_c \\, \\mathbf{y} + \\sum_{j=1}^{${attrs.copies || 4}} M_{c,j} \\, \\mathbf{H}_j`;
			symbols = [
				{ sym: '\\beta_c', meaning: 'Post-projection write weight into stream c' },
				{ sym: 'M_{c,j}', meaning: 'Learned cross-stream mixing matrix' },
			];
			meta = `Mixes back into ${attrs.copies || 4} streams`;
			break;

		case 'compress_pool':
			shortSummary = `Pools every ${attrs.compress_ratio || 2} consecutive tokens into 1 compressed KV latent using softmax gating.`;
			intuition = 'Long-context KV caches grow linearly with prompt length. DeepSeek V4.1 compresses groups of consecutive tokens into compact summary latents via a learned softmax-weighted average, slashing memory for distant context.';
			latex = `\\mathbf{c}_g = \\sum_{k=1}^{r} \\operatorname{softmax}(\\mathbf{g}_k) \\odot \\mathbf{v}_k, \\quad r = ${attrs.compress_ratio || 2}`;
			symbols = [{ sym: 'r', meaning: `Compression ratio (${attrs.compress_ratio || 2} tokens → 1 latent)` }];
			meta = `compression ratio = ${attrs.compress_ratio || 2}×`;
			break;

		case 'concat_kv':
			shortSummary = 'Combines high-resolution local sliding-window KV with compressed long-range KV into one key/value table.';
			intuition = 'Recent tokens stay at full resolution inside the sliding window while older history is represented by compressed latents. Concatenating them gives attention both sharp local precision and long-range memory.';
			latex = `\\mathbf{KV} = \\operatorname{Concat}(\\mathbf{KV}_{\\text{window}},\\; \\mathbf{KV}_{\\text{compressed}})`;
			symbols = [
				{ sym: '\\mathbf{KV}_{\\text{window}}', meaning: `Recent local tokens (window ${attrs.window || 'W'})` },
				{ sym: '\\mathbf{KV}_{\\text{compressed}}', meaning: 'Pooled distant-context latents' },
			];
			meta = attrs.compress_ratio ? `window ${attrs.window} + ${attrs.compress_ratio}× compressed` : `window ${attrs.window || 'local'}`;
			break;

		case 'sparse_attention':
			shortSummary = 'Computes attention scores over local sliding-window tokens plus only the top-k selected compressed positions.';
			intuition = 'Rather than attending to every single past token (quadratic cost), sparse attention attends densely to the recent window and selectively to only the top-k compressed KV blocks chosen by the lightweight indexer.';
			latex = `\\mathbf{S}_h = \\mathbf{Q}_h \\mathbf{K}_{\\mathcal{W} \\cup \\mathcal{I}_k}^\\top`;
			symbols = [
				{ sym: '\\mathcal{W}', meaning: `Local sliding window (${attrs.window || 128} tokens)` },
				{ sym: '\\mathcal{I}_k', meaning: `Top-${attrs.index_topk || 'k'} compressed blocks chosen by indexer` },
			];
			meta = `window ${attrs.window || '—'} · top-${attrs.index_topk || '—'}`;
			break;

		case 'topk': {
			const k = attrs.top_k || attrs.topk || 'k';
			shortSummary = attrs.experts
				? `Selects the top-${k} highest-scoring experts (out of ${attrs.experts}) and normalizes their routing weights.`
				: `Selects the top-${k} highest-scoring compressed KV positions for each query token.`;
			intuition = attrs.experts
				? `Sparsity is what makes MoE fast: out of ${attrs.experts} experts, each token only activates the ${k} experts with the highest router scores. Their normalized probabilities weight each active expert’s contribution.`
				: `The indexer scores every compressed KV block cheaply, then top-k keeps only the ${k} most relevant blocks for full attention.`;
			latex = `\\mathbf{g} = \\operatorname{Norm}\\!\\left(\\operatorname{TopK}_{${k}}(\\mathbf{s})\\right)`;
			symbols = [
				{ sym: '\\mathbf{s}', meaning: 'Input router or indexer scores' },
				{ sym: `k = ${k}`, meaning: 'Number of active items retained per token' },
			];
			meta = attrs.experts ? `top-${k} of ${attrs.experts} experts` : `top-${k} positions`;
			break;
		}

		case 'moe_experts': {
			const isRelu2 = String(attrs.activation || '').toLowerCase().includes('relu');
			const isSitu = String(attrs.activation || '').toLowerCase().includes('situ');
			const actName = isRelu2 ? 'ReLU² (with per-expert RMSNorm)' : (isSitu ? 'SiTU-GLU' : 'SwiGLU');
			shortSummary = `Runs only the ${attrs.active || 'k'} selected ${actName} expert FFNs (out of ${attrs.experts || 'E'}) per token and sums their outputs.`;
			intuition = `Mixture-of-Experts decouples total parameter count from per-token FLOPs. Each token is dispatched to its top-${attrs.active || 'k'} specialized FFN experts (hidden dim ${attrs.expert_dim || '—'}${attrs.precision ? `, ${attrs.precision} weights` : ''}), and their outputs are blended using the router weights.`;
			latex = isRelu2
				? `\\mathbf{y} = \\sum_{i \\in \\mathcal{T}_k} g_i \\cdot \\operatorname{RMSNorm}\\!\\left(\\max(0, \\mathbf{x}\\mathbf{W}_{\\text{up},i}^\\top)^2 \\mathbf{W}_{\\text{down},i}^\\top\\right)`
				: `\\mathbf{y} = \\sum_{i \\in \\mathcal{T}_k} g_i \\cdot \\operatorname{FFN}_i(\\mathbf{x})`;
			symbols = [
				{ sym: '\\mathcal{T}_k', meaning: `Selected top-${attrs.active || 'k'} experts out of ${attrs.experts || 'E'}` },
				{ sym: 'g_i', meaning: 'Normalized router weight for expert i' },
			];
			meta = `${attrs.experts || '—'} routed experts · ${attrs.active || '—'} active · dim ${attrs.expert_dim || '—'}${attrs.precision ? ` · ${attrs.precision}` : ''}`;
			break;
		}

		case 'reshape_groups':
			shortSummary = `Partitions concatenated head channels into ${attrs.groups || 'G'} groups for grouped low-rank output projection.`;
			intuition = 'Before applying a grouped low-rank output bottleneck (DeepSeek V4.1), the flattened head vector is reshaped into independent channel groups so each group compresses locally.';
			latex = `\\mathbb{R}^{T \\times (G \\cdot d_g)} \\;\\longrightarrow\\; \\mathbb{R}^{T \\times G \\times d_g}`;
			symbols = [
				{ sym: 'G', meaning: `Number of groups (${attrs.groups || 8})` },
				{ sym: 'd_g', meaning: `Input width per group (${attrs.group_input || '—'})` },
			];
			meta = `${attrs.groups || 8} groups × ${attrs.group_input || '—'}`;
			break;

		case 'engram_lookup':
			shortSummary = `Looks up hashed local n-gram embeddings (up to ${attrs.max_ngram_size || 4}-grams) from a large static memory table.`;
			intuition = 'Engram offloads static lexical/n-gram memorization out of transformer MLP weights into an O(1) hashed lookup table indexed by recent token n-grams, freeing attention layers for reasoning.';
			latex = `\\mathbf{v}_{\\text{eng}} = \\mathbf{W}_{\\text{proj}} \\operatorname{Concat}_{h}\\!\\left(\\mathbf{T}_h[\\operatorname{hash}(\\text{ngram}_t)]\\right)`;
			symbols = [
				{ sym: '\\mathbf{T}_h', meaning: `Hashed n-gram embedding table (${attrs.n_heads || 8} heads)` },
			];
			meta = `max ${attrs.max_ngram_size || 4}-gram · ${attrs.n_heads || 8} hash heads`;
			break;

		case 'engram_add':
			shortSummary = 'Gates the retrieved Engram n-gram memory against the residual stream and adds it in.';
			intuition = 'A context-dependent gate decides how much of the retrieved n-gram vector is relevant in the current context before folding it into the Hyper-Connection residual streams.';
			latex = `\\mathbf{H}' = \\mathbf{H} + \\operatorname{gate}(\\mathbf{H}, \\mathbf{v}_{\\text{eng}}) \\odot \\mathbf{v}_{\\text{eng}}`;
			symbols = [{ sym: '\\mathbf{v}_{\\text{eng}}', meaning: 'Retrieved Engram n-gram representation' }];
			meta = 'Gated n-gram memory injection';
			break;

		case 'patch_embed': {
			const p = attrs.patch_size || 14;
			const gh = attrs.grid_h;
			const gw = attrs.grid_w;
			shortSummary = `Slices the input image into non-overlapping ${p}×${p} patches and projects each patch into a dense vision token vector.`;
			intuition = `Vision Transformers treat an image like a sequence of visual "words." A strided ${p}×${p} convolution (with stride ${p}) extracts every non-overlapping patch and linearly projects its RGB pixels into a ${outShape ? outShape[outShape.length - 1] : 'd_v'}-dim token embedding — turning a 2D picture into a 1D sequence of ${outShape ? outShape[0] : 'N'} patch tokens.`;
			latex = `\\mathbf{z}_k = \\operatorname{Conv2D}_{P\\times P,\\, s=P}(\\mathbf{I})_k \\in \\mathbb{R}^{d_v}, \\quad N = \\frac{H}{P}\\cdot\\frac{W}{P}`;
			symbols = [
				{ sym: 'P', meaning: `Patch size (${p}×${p} pixels per patch)` },
				{ sym: 'N', meaning: `Number of patch tokens (${gh && gw ? `${gh}×${gw} = ${gh * gw}` : (outShape ? outShape[0] : 'N')})` },
				{ sym: 'd_v', meaning: `Vision encoder hidden dimension (${outShape ? outShape[outShape.length - 1] : 'd_v'})` },
			];
			meta = `${p}×${p} patches${gh && gw ? ` · ${gh}×${gw} grid` : ''}${attrs.vision_layers ? ` · ${attrs.vision_layers} ViT layers` : ''}`;
			break;
		}

		case 'conv2d': {
			const k = Array.isArray(attrs.kernel_size) ? attrs.kernel_size.join('×') : (attrs.kernel_size || '3×3');
			const s = Array.isArray(attrs.stride) ? attrs.stride.join('×') : (attrs.stride || '1');
			shortSummary = `Applies a 2D sliding-window convolution (kernel ${k}, stride ${s}) across spatial or time-frequency axes.`;
			intuition = `For audio spectrograms (or images), a strided 2D convolution captures local time-frequency patterns (like formants or edges) while downsampling resolution by ${s}× per layer — dramatically shortening the sequence before attention runs.`;
			latex = `Y_{c,i,j} = \\sum_{m=1}^{C_{\\text{in}}} \\sum_{u,v} W_{c,m,u,v} \\, X_{m,\\, i\\cdot s_h + u - p_h,\\; j\\cdot s_w + v - p_w}`;
			symbols = [
				{ sym: 'W', meaning: `Learned 2D filter bank ${fmtShape(weightInfo?.shape)}` },
				{ sym: 's_h, s_w', meaning: `Downsampling stride (${s})` },
			];
			meta = `kernel ${k} · stride ${s}`;
			break;
		}

		case 'conv1d': {
			const k = attrs.kernel_size || (weightInfo?.shape ? weightInfo.shape[2] : 4);
			const isCausal = Boolean(attrs.causal);
			const isDepthwise = attrs.groups && weightInfo?.shape && attrs.groups === weightInfo.shape[0];
			shortSummary = isCausal
				? `Applies a causal ${isDepthwise ? 'depthwise ' : ''}1D convolution (kernel ${k}) so each token mixes only with its ${k - 1} immediate predecessors.`
				: `Applies a 1D convolution (kernel ${k}, stride ${attrs.stride || 1}) along the temporal/sequence axis.`;
			intuition = isCausal
				? `Before the Mamba-2 selective scan, a lightweight causal depthwise Conv1D gives every channel a short local receptive field of ${k} tokens without leaking future tokens — acting like a fast local n-gram feature extractor.`
				: `Slides a 1D kernel of width ${k} across the sequence axis to extract local temporal motifs${attrs.stride > 1 ? ` while downsampling sequence length by ${attrs.stride}×` : ''}.`;
			latex = isCausal
				? `y_{t,c} = \\sum_{j=0}^{${k - 1}} w_{c,j} \\, x_{t - j,\\, c}`
				: `y_{t,c} = \\sum_{m} \\sum_{j} W_{c,m,j} \\, x_{t\\cdot s + j - p,\\, m}`;
			symbols = [
				{ sym: `k = ${k}`, meaning: '1D convolution kernel width' },
				...(attrs.groups > 1 ? [{ sym: `G = ${attrs.groups}`, meaning: 'Channel groups (depthwise when G = C)' }] : []),
			];
			meta = `${isCausal ? 'causal · ' : ''}${isDepthwise ? 'depthwise · ' : ''}k=${k}${attrs.stride && attrs.stride > 1 ? ` · stride ${attrs.stride}` : ''}`;
			break;
		}

		case 'depthwise_conv': {
			const k = attrs.kernel_size || (weightInfo?.shape ? weightInfo.shape[2] : 5);
			shortSummary = `Applies an independent 1D temporal filter (kernel ${k}) to each channel separately (Conformer conv module).`;
			intuition = `Conformer blocks combine global self-attention with local depthwise convolutions. Filtering each of the ${outShape ? outShape[outShape.length - 1] : 'C'} channels independently over ${k} neighboring frames captures fine acoustic/phonetic transitions at a tiny fraction of standard Conv1D FLOPs.`;
			latex = `y_{t,c} = \\sum_{j=-\\lfloor k/2 \\rfloor}^{\\lfloor k/2 \\rfloor} w_{c,j} \\, x_{t+j,\\, c}, \\quad k = ${k}`;
			symbols = [
				{ sym: 'w_{c,j}', meaning: `Per-channel 1D filter ${fmtShape(weightInfo?.shape)}` },
				{ sym: `k = ${k}`, meaning: 'Local temporal kernel width' },
			];
			meta = `depthwise · k=${k} · groups=${attrs.groups || 'C'}`;
			break;
		}

		case 'pool2d': {
			const k = Array.isArray(attrs.kernel_size) ? attrs.kernel_size.join('×') : (attrs.kernel_size || 2);
			const s = Array.isArray(attrs.stride) ? attrs.stride.join('×') : (attrs.stride || k);
			const ptype = attrs.pool_type === 'max' ? 'max' : 'average';
			shortSummary = `Downsamples the 2D patch grid by ${k}×${k} spatial ${ptype} pooling, reducing vision tokens by ${Number(k) ? Number(k) * Number(k) : 'k²'}×.`;
			intuition = `High-resolution images generate hundreds of patch tokens, which is expensive for the language decoder’s attention. Spatial 2D ${ptype} pooling merges each ${k}×${k} neighborhood of adjacent visual patches into one richer token before projecting into the LLM.`;
			latex = `\\mathbf{y}_{r,c} = \\frac{1}{k_h k_w} \\sum_{u=0}^{k_h-1} \\sum_{v=0}^{k_w-1} \\mathbf{x}_{r\\cdot s + u,\\; c\\cdot s + v}`;
			symbols = [
				{ sym: 'k_h, k_w', meaning: `Spatial pooling window (${k}×${k})` },
				{ sym: 's', meaning: `Pooling stride (${s})` },
			];
			meta = `${ptype} pool · ${k}×${k} window · stride ${s}`;
			break;
		}

		case 'ssm_scan': {
			const nh = attrs.n_heads || 'H';
			const hd = attrs.head_dim || 'P';
			const ds = attrs.d_state || 'N';
			shortSummary = `Runs the Selective State Space Duality (SSD) recurrence across the sequence in O(T) time with a fixed-size state (${ds}).`;
			intuition = `Instead of comparing every token to every earlier token like O(T²) self-attention (and growing a KV cache forever), Mamba-2 compresses sequence history into a fixed-size recurrent hidden state hₜ (size ${ds}) per channel. Input-dependent matrices Bₜ, Cₜ and decay step Δt let each token selectively write to, forget from, or read the state — mathematically dual to structured masked attention over chunks of ${attrs.chunk_size || 256} tokens.`;
			latex = `\\mathbf{h}_t = a_t \\mathbf{h}_{t-1} + \\Delta_t \\mathbf{B}_t \\mathbf{x}_t, \\qquad \\mathbf{y}_t = \\mathbf{C}_t^\\top \\mathbf{h}_t, \\quad a_t = \\exp(\\Delta_t A)`;
			symbols = [
				{ sym: '\\mathbf{h}_t', meaning: `Recurrent hidden state (state dim N = ${ds})` },
				{ sym: '\\Delta_t, a_t', meaning: `Per-head discretization step and decay factor (${nh} heads × ${hd} dim)` },
				{ sym: '\\mathbf{B}_t, \\mathbf{C}_t', meaning: 'Input-selective state write (B) and read (C) projections' },
			];
			meta = `${nh} heads × ${hd} dim · state N=${ds}${attrs.chunk_size ? ` · chunk ${attrs.chunk_size}` : ''}`;
			break;
		}

		case 'modality_merge': {
			const mods = Array.isArray(attrs.modalities) ? attrs.modalities.join(' + ') : 'text + modalities';
			const mode = attrs.mode || 'concat';
			shortSummary = mode === 'replace'
				? `Scatters projected modality tokens (${mods}) into placeholder positions of the text token stream.`
				: `Concatenates projected modality embeddings (${mods}) into one unified hidden sequence for the decoder.`;
			intuition = `During prefill, Token Embedding and any active Vision/Audio encoders run concurrently in parallel. Modality merge acts as a synchronization barrier: it waits until every active encoder finishes projecting into width ${outShape ? outShape[outShape.length - 1] : 'd'}, splices them into one unified sequence, and only then starts Layer 1. If a prompt has no image or audio, those encoders are skipped completely (0 FLOPs).`;
			latex = mode === 'replace'
				? `\\mathbf{X}_{\\text{merged}}[\\mathcal{M}] \\leftarrow \\mathbf{E}_{\\text{mod}} \\in \\mathbb{R}^{T \\times d}`
				: `\\mathbf{X}_{\\text{merged}} = \\operatorname{Concat}\\!\\left(\\mathbf{E}_{\\text{text}},\\; \\mathbf{E}_{\\text{vis}},\\; \\dots\\right) \\in \\mathbb{R}^{T_{\\text{all}} \\times d}`;
			symbols = [
				{ sym: 'T_{\\text{all}}', meaning: `Total merged tokens (${outShape ? outShape[0] : 'T'})` },
				{ sym: 'd', meaning: `Shared backbone hidden width (${outShape ? outShape[outShape.length - 1] : 'd'})` },
			];
			meta = `${mods} · ${mode}`;
			break;
		}

		case 'cross_attention': {
			shortSummary = 'Decoder Queries attend to Encoder Keys and Values so generation stays grounded in the source input.';
			intuition = `In encoder-decoder models (like Whisper or T5), self-attention only looks at previously generated output tokens. Cross-attention bridges the two halves: every decoder position emits Queries that search across all encoder output representations (Keys and Values) to read the relevant audio frames or source words.`;
			latex = `\\operatorname{CrossAttn}(\\mathbf{Q}_{\\text{dec}}, \\mathbf{K}_{\\text{enc}}, \\mathbf{V}_{\\text{enc}}) = \\operatorname{softmax}\\!\\left(\\frac{\\mathbf{Q}_{\\text{dec}} \\mathbf{K}_{\\text{enc}}^\\top}{\\sqrt{d_k}}\\right)\\mathbf{V}_{\\text{enc}}`;
			symbols = [
				{ sym: '\\mathbf{Q}_{\\text{dec}}', meaning: 'Queries projected from the decoder hidden stream' },
				{ sym: '\\mathbf{K}_{\\text{enc}}, \\mathbf{V}_{\\text{enc}}', meaning: 'Keys & Values projected from the encoder output' },
			];
			meta = H && D ? `${H} cross-attn heads · dim ${D}` : 'Encoder → Decoder attention';
			break;
		}

		case 'relu':
			shortSummary = 'Zeroes out negative activations while keeping positive activations unchanged: max(0, x).';
			intuition = 'The classic piecewise-linear nonlinearity: negative channel activations are switched off (set to 0), introducing sparsity and enabling neural networks to learn complex nonlinear functions.';
			latex = `\\operatorname{ReLU}(x) = \\max(0, x)`;
			symbols = [{ sym: 'x', meaning: 'Scalar activation at each FFN channel' }];
			meta = 'Rectified Linear Unit';
			break;

		case 'relu2':
			shortSummary = 'Applies squared ReLU nonlinearity max(0, x)² to induce high activation sparsity.';
			intuition = 'Squaring positive ReLU outputs amplifies confident features while zeroing all negative channels, yielding clean sparse expert MLPs.';
			latex = `\\operatorname{ReLU}^2(x) = \\bigl(\\max(0, x)\\bigr)^2`;
			symbols = [{ sym: 'x', meaning: 'Scalar activation at each expert channel' }];
			meta = 'Squared ReLU nonlinearity';
			break;

		case 'delta_scan': {
			const nh = attrs.heads || H || 'H';
			const hd = attrs.head_dim || D || 'd_k';
			shortSummary = 'Updates a fixed-size matrix memory state via a gated delta rule (KDA / Gated DeltaNet) in O(T) linear time.';
			intuition = `Instead of storing a growing KV cache, each step applies a learned forget decay αₜ to the matrix state Sₜ₋₁, erases the old value along kₜ, and writes the residual error βₜ(vₜ − Sₜ₋₁ kₜ) — maintaining high associative recall across 1M+ token contexts with O(1) per-token memory.`;
			latex = `\\mathbf{S}_t = \\alpha_t \\mathbf{S}_{t-1}\\!\\left(\\mathbf{I} - \\beta_t \\mathbf{k}_t \\mathbf{k}_t^\\top\\right) + \\beta_t \\mathbf{v}_t \\mathbf{k}_t^\\top, \\quad \\mathbf{y}_t = \\mathbf{S}_t \\mathbf{q}_t`;
			symbols = [
				{ sym: '\\mathbf{S}_t', meaning: `Recurrent key-value associative matrix state (${nh} heads × ${hd}×${hd})` },
				{ sym: '\\alpha_t, \\beta_t', meaning: 'Data-dependent decay gate and delta-rule learning rate' },
			];
			meta = `${nh} linear heads · dim ${hd} · O(1) memory state`;
			break;
		}

		case 'loop_blend':
			shortSummary = `Blends prior loop pass activations into the weight-reused looped layer core (pass ${attrs.loop_passes || 3}×).`;
			intuition = 'Looped transformers reuse the same physical layer weights across multiple recurrent depth passes. Message-passing gates mix the previous pass state with the incoming hidden stream so each pass refines reasoning deeper without extra parameters.';
			latex = `\\mathbf{h}^{(r)} = \\mathbf{h}^{(r)} + \\mathbf{g}_{\\text{loop}} \\odot \\operatorname{Message}\\!\\left(\\mathbf{h}^{(r-1)}\\right)`;
			symbols = [
				{ sym: 'r', meaning: `Recurrent layer-loop iteration (1..${attrs.loop_passes || 3})` },
				{ sym: '\\mathbf{g}_{\\text{loop}}', meaning: 'Learned per-channel message-passing gate' },
			];
			meta = `Looped core · ${attrs.loop_passes || 3} passes`;
			break;

		case 'gated_residual':
			shortSummary = 'Scales the branch output by a learned per-dimension gate before adding back to the residual stream.';
			intuition = 'A learned sigmoid/SiLU gate modulates each channel of the attention or FFN update before residual addition, stabilizing 1M-context training and ultra-deep MoE dynamics.';
			latex = `\\mathbf{x}_{\\text{out}} = \\mathbf{x}_{\\text{res}} + \\sigma(\\mathbf{g}) \\odot \\mathbf{y}_{\\text{branch}}`;
			symbols = [
				{ sym: '\\sigma(\\mathbf{g})', meaning: 'Learned per-hidden-dim residual gate' },
			];
			meta = 'Gated residual stream';
			break;

		case 'lookahead_index':
			shortSummary = 'Predicts top-K relevant KV token blocks two layers ahead using a compressed multi-head indexer (MSA2).';
			intuition = 'MiniMax Sparse Attention 2 (MSA2) pairs a lightweight compressed index branch with two-layer lookahead routing so the main 128Q/1KV MQA attention attends only to the selected sparse blocks across a 1M context window.';
			latex = `\\mathcal{I}_{\\ell+2} = \\operatorname{TopK}\\!\\left(\\mathbf{Q}_{\\text{idx}}\\mathbf{K}_{\\text{idx}}^\\top\\right)`;
			symbols = [
				{ sym: '\\mathcal{I}_{\\ell+2}', meaning: 'Predicted sparse KV block indices for lookahead layers' },
			];
			meta = 'MSA2 compressed block-sparse indexer';
			break;

		default:
			latex = attrs.operation || '';
			break;
	}

	return {
		title: label,
		subtitle: `${node.op || 'op'} · ${sectionName(node.section)}`,
		shortSummary,
		intuition,
		latex,
		symbols,
		shapeRows,
		meta,
		upstream,
		downstream,
		nodeId: node.id,
	};
}
