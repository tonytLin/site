const TYPED_ARRAYS = {
	float32: Float32Array,
	int32: Int32Array,
};

function decodeBase64(base64) {
	const binary = atob(base64);
	const bytes = new Uint8Array(binary.length);
	for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
	return bytes;
}

export function decodeTensor(tensor) {
	if (tensor.encoding === 'array') {
		const ArrayType = TYPED_ARRAYS[tensor.dtype];
		if (!ArrayType) throw new Error(`Unsupported tensor dtype: ${tensor.dtype}`);
		// Trace arrays are nested by tensor shape. Flatten before constructing
		// the typed array; constructing a Float32Array from nested arrays would
		// coerce each row to NaN.
		const flat = typeof tensor.data.flat === 'function'
			? tensor.data.flat(Infinity)
			: tensor.data;
		return new ArrayType(flat);
	}
	if (tensor.encoding !== 'base64') {
		throw new Error(`Unsupported tensor encoding: ${tensor.encoding}`);
	}
	const bytes = decodeBase64(tensor.data);
	const count = tensor.shape.reduce((product, value) => product * value, 1);
	if (tensor.dtype === 'float32') {
		const out = new Float32Array(count);
		const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
		for (let i = 0; i < count; i++) out[i] = view.getFloat32(i * 4, true);
		return out;
	}
	if (tensor.dtype === 'int32') {
		const out = new Int32Array(count);
		const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
		for (let i = 0; i < count; i++) out[i] = view.getInt32(i * 4, true);
		return out;
	}
	throw new Error(`Unsupported tensor dtype: ${tensor.dtype}`);
}

export async function loadTrace(url) {
	const response = await fetch(url);
	if (!response.ok) throw new Error(`Could not load trace: ${response.status}`);
	const trace = await response.json();
	const tensorMap = new Map(Object.entries(trace.tensors));
	const nodeMap = new Map(trace.graph.nodes.map((node) => [node.id, node]));
	return {
		...trace,
		tensor(id) {
			const tensor = tensorMap.get(id);
			if (!tensor) throw new Error(`Unknown tensor: ${id}`);
			return decodeTensor(tensor);
		},
		tensorInfo(id) {
			return tensorMap.get(id);
		},
		node(id) {
			return nodeMap.get(id);
		},
	};
}
