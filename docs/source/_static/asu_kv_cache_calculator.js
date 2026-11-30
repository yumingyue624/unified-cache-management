import { calculateLayout, describeLayout, getInputErrors, glm52 } from './asu_kv_cache_layout.js';

const form = document.querySelector('#configuration');
const inputs = form.elements;
const stageInputs = document.querySelector('#stage-inputs');
const partitions = document.querySelector('#partitions');
const emptyResults = document.querySelector('#empty-results');
const resultCards = document.querySelector('#calculation-results');
const errorMessage = document.querySelector('#calculation-error');
const calculateButton = document.querySelector('#calculate');
const buttonLabel = calculateButton.textContent;
const formatBytes = new Intl.NumberFormat('en-US');
const touchedFields = new Set();
const errorFields = {
    namespace: 'namespace-error',
    pp: 'pp-error',
    blockSize: 'block-size-error',
    pageSize: 'page-size-error',
    stageLayers: 'stage-layers-error',
};

function readConfig() {
    return {
        engine: inputs.engine.value,
        namespace: inputs.namespace.value,
        pp: inputs.pp.value,
        stageLayers: Array.from(stageInputs.querySelectorAll('input'), input => input.value),
        blockSize: inputs.blockSize.value,
        mainDtype: inputs.mainDtype.value,
        indexerDtype: inputs.indexerDtype.value,
        pageSize: inputs.pageSize.value,
        kvDtype: inputs.kvDtype.value,
        backend: inputs.backend.value,
    };
}

function clearResults() {
    emptyResults.classList.remove('hidden');
    resultCards.classList.add('hidden');
    errorMessage.classList.add('hidden');
}

function updateStageInputs() {
    const count = Number(inputs.pp.value);
    const showStages = Number.isInteger(count) && count > 1 && count <= glm52.layers;
    partitions.classList.toggle('hidden', !showStages);
    stageInputs.replaceChildren();
    if (!showStages) return;

    const layers = Math.floor(glm52.layers / count);
    for (let stage = 0; stage < count; stage++) {
        const field = document.createElement('div');
        const label = document.createElement('label');
        label.className = 'form-label';
        label.htmlFor = `pp-stage-${stage}`;
        label.textContent = `PP Stage ${stage}`;
        const input = document.createElement('input');
        input.className = 'form-input';
        input.id = label.htmlFor;
        input.type = 'number';
        input.min = '1';
        input.max = String(glm52.layers);
        input.required = true;
        input.setAttribute('aria-describedby', errorFields.stageLayers);
        input.value = String(layers + (stage < glm52.layers % count ? 1 : 0));
        field.append(label, input);
        stageInputs.append(field);
    }
}

function updateFormula(config, errors) {
    const title = document.querySelector('#formula-title');
    const formula = document.querySelector('#formula-layout');
    if (errors.blockSize || errors.pageSize) {
        title.textContent = glm52.name;
        formula.textContent = 'Enter a valid block or page size to see the slice lengths.';
        return;
    }
    const { label, mainLengths, indexerLengths, indexerNote } = describeLayout(config);
    title.textContent = `${glm52.name} · ${label}`;
    formula.textContent =
        `Slices per layer in bytes: main KV [${mainLengths.join(', ')}], indexer [${indexerLengths.join(', ')}]. ${indexerNote}`;
}

function updateEngineFields() {
    const ascend = inputs.engine.value === 'ascend';
    document.querySelector('#ascend-fields').classList.toggle('active', ascend);
    document.querySelector('#sglang-fields').classList.toggle('active', !ascend);
}

function showInputErrors(errors) {
    for (const [name, errorId] of Object.entries(errorFields)) {
        const message = touchedFields.has(name) ? errors[name] || '' : '';
        const error = document.getElementById(errorId);
        if (error.textContent !== message) error.textContent = message;
        const fields = name === 'stageLayers' ? Array.from(stageInputs.querySelectorAll('input')) : [inputs[name]];
        const invalidFields = fields.filter(field => !field.validity.valid);
        for (const field of fields) {
            const invalid = Boolean(message) && (invalidFields.length === 0 || invalidFields.includes(field));
            field.setAttribute('aria-invalid', String(invalid));
        }
    }
}

function touchField(field) {
    const name = stageInputs.contains(field) ? 'stageLayers' : field.name;
    if (Object.hasOwn(errorFields, name)) touchedFields.add(name);
}

function showResults(config, { layout, stageLayers, objects }) {
    const modelConfiguration = document.querySelector('#model-configuration');
    const ascend = config.engine === 'ascend';
    const rows = [
        ['Model', glm52.name],
        ['Deployment Method', layout.label],
        ['Layers per PP Stage', stageLayers.join(', ')],
        ['Block / Page Size (tokens)', ascend ? config.blockSize : config.pageSize],
        ['Main KV Dtype', (ascend ? config.mainDtype : config.kvDtype).toUpperCase()],
    ];
    if (ascend) {
        rows.push(['Indexer Dtype', config.indexerDtype.toUpperCase()]);
    } else {
        rows.push(['DSA Backend', inputs.backend.selectedOptions[0].textContent]);
    }
    modelConfiguration.replaceChildren();
    for (const [label, value] of rows) {
        const row = document.createElement('div');
        row.className = 'formula-step';
        const term = document.createElement('dt');
        term.className = 'formula-step-label';
        term.textContent = label;
        const detail = document.createElement('dd');
        detail.className = 'formula-step-value';
        detail.textContent = value;
        row.append(term, detail);
        modelConfiguration.append(row);
    }

    const body = document.querySelector('#block-sizes');
    body.replaceChildren();
    for (const { namespace, bytes } of objects) {
        const row = body.insertRow();
        const name = document.createElement('th');
        name.scope = 'row';
        name.textContent = namespace;
        row.append(name);

        const exactSize = document.createElement('strong');
        exactSize.textContent = `${formatBytes.format(bytes)} B`;
        const mebibytes = document.createElement('span');
        mebibytes.className = 'size-mib';
        mebibytes.textContent = `(${(bytes / (1024 ** 2)).toFixed(2)} MiB)`;
        row.insertCell().append(exactSize, ' ', mebibytes);
    }
    emptyResults.classList.add('hidden');
    resultCards.classList.remove('hidden');
}

form.addEventListener('input', event => {
    clearResults();
    touchField(event.target);
    if (event.target === inputs.pp) updateStageInputs();
    if (event.target === inputs.engine) updateEngineFields();
    const config = readConfig();
    const errors = getInputErrors(config);
    showInputErrors(errors);
    if (event.target instanceof HTMLSelectElement || event.target === inputs.blockSize
        || event.target === inputs.pageSize) updateFormula(config, errors);
});

form.addEventListener('focusout', event => {
    touchField(event.target);
    showInputErrors(getInputErrors(readConfig()));
});

form.addEventListener('submit', event => {
    event.preventDefault();
    clearResults();
    const config = readConfig();
    const errors = getInputErrors(config);
    const invalidNames = Object.keys(errors);
    for (const name of invalidNames) touchedFields.add(name);
    showInputErrors(errors);
    if (invalidNames.length) {
        form.querySelector('[aria-invalid="true"]')?.focus();
        return;
    }
    calculateButton.disabled = true;
    calculateButton.textContent = '⏳ Calculating...';
    try {
        showResults(config, calculateLayout(config));
    } catch (error) {
        emptyResults.classList.add('hidden');
        errorMessage.textContent = error.message;
        errorMessage.classList.remove('hidden');
    } finally {
        calculateButton.textContent = buttonLabel;
        calculateButton.disabled = false;
    }
});

updateStageInputs();
updateEngineFields();
const initialConfig = readConfig();
updateFormula(initialConfig, getInputErrors(initialConfig));
