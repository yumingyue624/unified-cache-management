const MODEL_LAYERS = 78;
const NOPE_DIM = 512;
const ROPE_DIM = 64;
const INDEXER_DIM = 128;
const ASU_ALIGNMENT = 512;
const ASU_MAX_ENTRY_LENGTH = 0xffffff;
const ASCEND_KERNEL_BLOCK_SIZE = 128;
const SGLANG_CUDA_PAGE_SIZE = 64;

export const glm52 = Object.freeze({ name: 'GLM-5.2', layers: MODEL_LAYERS });

export function describeLayout(config) {
    if (config.engine === 'ascend') {
        const blockSize = Number(config.blockSize);
        const mainWidths = config.mainDtype === 'bf16'
            ? [NOPE_DIM * 2, ROPE_DIM * 2]
            : [NOPE_DIM + ROPE_DIM * 2 + NOPE_DIM / 128 * 4];
        const indexerWidths = {
            bf16: [INDEXER_DIM * 2],
            int8: [INDEXER_DIM, 2],
            fp8: [INDEXER_DIM, 4],
        }[config.indexerDtype];
        return {
            label: 'vLLM-Ascend v0.30.0 · Mooncake layerwise',
            mainLengths: mainWidths.map(width => width * blockSize),
            indexerLengths: indexerWidths.map(width => width * blockSize),
            indexerNote: '21 independent indexer layers across the model. Main KV and indexer share one object per PP stage.',
        };
    }

    const pageSize = Number(config.pageSize);
    const mainWidth = config.kvDtype === 'bf16'
        ? (NOPE_DIM + ROPE_DIM) * 2
        : config.backend === 'trtllm'
            ? NOPE_DIM + ROPE_DIM
            : NOPE_DIM + ROPE_DIM * 2 + NOPE_DIM / 128 * 4;
    return {
        label: 'SGLang v0.5.20 · Mooncake direct linker',
        mainLengths: [mainWidth * pageSize],
        indexerLengths: [(INDEXER_DIM + 4) * pageSize],
        indexerNote: 'SGLang uses FP8 for Indexer K and FP32 for its scale, regardless of the Main KV Dtype. '
            + 'K and scale are stored together, so each layer has one Indexer slice per page: '
            + '64 × (128 B for K + 4 B for scale) = 8,448 B. Main KV and Indexer are separate objects.',
    };
}

function alignOffset(offset) {
    return Math.ceil(offset / ASU_ALIGNMENT) * ASU_ALIGNMENT;
}

function asuValueSize(sliceLengths) {
    return sliceLengths.reduce((endOffset, length) => alignOffset(endOffset) + length, 0);
}

export function getInputErrors(config) {
    const errors = {};
    const baseNamespace = config.namespace.trim();
    if (!baseNamespace) {
        errors.namespace = 'Enter a base namespace.';
    } else if (baseNamespace.startsWith('_') || /[\x00-\x1f\x7f]/.test(baseNamespace)) {
        errors.namespace = 'The base namespace cannot start with an underscore or contain control characters.';
    }

    const pp = Number(config.pp);
    if (!Number.isInteger(pp) || pp < 1 || pp > MODEL_LAYERS) {
        errors.pp = `PP must be an integer between 1 and ${MODEL_LAYERS}.`;
    }
    if (!errors.pp && pp > 1) {
        const stageLayers = config.stageLayers.map(Number);
        const total = stageLayers.reduce((sum, layers) => sum + layers, 0);
        if (stageLayers.length !== pp || stageLayers.some(layers => !Number.isInteger(layers) || layers < 1)) {
            errors.stageLayers = 'Enter a positive whole number for every PP stage.';
        } else if (total !== MODEL_LAYERS) {
            errors.stageLayers = `PP stage layer counts must total ${MODEL_LAYERS}. Current total: ${total}.`;
        }
    }

    if (config.engine === 'ascend') {
        const blockSize = Number(config.blockSize);
        if (!Number.isSafeInteger(blockSize) || blockSize < ASCEND_KERNEL_BLOCK_SIZE
            || blockSize % ASCEND_KERNEL_BLOCK_SIZE !== 0) {
            errors.blockSize = 'Enter a positive block size that is a multiple of 128.';
        } else {
            const { mainLengths, indexerLengths } = describeLayout(config);
            if ([...mainLengths, ...indexerLengths].some(length => length > ASU_MAX_ENTRY_LENGTH)) {
                errors.blockSize = 'This block size produces a slice larger than one I/O entry.';
            }
        }
    } else if (Number(config.pageSize) !== SGLANG_CUDA_PAGE_SIZE) {
        errors.pageSize = 'Only 64 tokens per page are supported by the SGLang CUDA DSA pool.';
    }

    return errors;
}

export function calculateLayout(config) {
    const [error] = Object.values(getInputErrors(config));
    if (error) throw new Error(error);

    const baseNamespace = config.namespace.trim();
    const pp = Number(config.pp);
    const stageLayers = pp === 1 ? [MODEL_LAYERS] : config.stageLayers.map(Number);
    const layout = describeLayout(config);
    const objects = [];
    let startLayer = 0;
    for (const [stage, layers] of stageLayers.entries()) {
        const kvSlices = [];
        const indexerSlices = [];
        for (let layer = startLayer; layer < startLayer + layers; layer++) {
            kvSlices.push(...layout.mainLengths);
            if (config.engine === 'sglang') {
                indexerSlices.push(...layout.indexerLengths);
            } else if (layer < 2 || (layer - 2) % 4 === 0) {
                // Ascend stores each layer's main KV before its indexer buffers.
                kvSlices.push(...layout.indexerLengths);
            }
        }
        if (config.engine === 'ascend') {
            const namespace = pp === 1 ? baseNamespace : `${baseNamespace}_pp${stage}`;
            objects.push({ namespace, bytes: asuValueSize(kvSlices) });
        } else {
            // The v0.5.20 direct linker key has a _cpN_ppN_k or _cpN_ppN_indexer suffix.
            objects.push({ namespace: `${baseNamespace}_k_pp${stage}`, bytes: asuValueSize(kvSlices) });
            objects.push({ namespace: `${baseNamespace}_indexer_pp${stage}`, bytes: asuValueSize(indexerSlices) });
        }
        startLayer += layers;
    }

    return { layout, stageLayers, objects };
}
