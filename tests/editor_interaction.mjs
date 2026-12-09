// Exercită protocolul real de editare: Canvas, drag, tastatură și confirmări.
import {readFile} from 'node:fs/promises';
import assert from 'node:assert/strict';

async function load(name) {
    let source = await readFile(new URL(`../cellab_ui/${name}`, import.meta.url), 'utf8');
    if(name === 'canvas.js') source = await readFile(new URL('../cellab_ui/grid_renderer.js',import.meta.url),'utf8') + '\n' + source;
    return (await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`)).default;
}
const render = await load('editor.js');
const renderMatrix = await load('canvas.js');
function surface() {
    const context = {
        createImageData(w, h) {return {data: new Uint8ClampedArray(w * h * 4)};},
        putImageData(image) {this.image = image; this.draws = (this.draws || 0) + 1;},
        fillRect() {},
        setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
        stroke() {this.strokes=(this.strokes||0)+1;},
        drawImage(surface) {this.image=surface.getContext('2d').image;this.draws=(this.draws||0)+1;},
    };
    const canvas = {style: {}, attributes: {}, width: 0, height: 0,
        setAttribute(name, value) {this.attributes[name] = value;},
        getContext: () => context, focus() {}, setPointerCapture() {},
        getBoundingClientRect() {return {top: 0, left: 0, width: this.width * 24, height: this.height * 24};}};
    const cursor = {style: {}, scrollIntoView() {}};
    return {canvas, cursor, context,
        parentElement: {querySelector(selector) {return selector === 'canvas' ? canvas : cursor;}}};
}
const event = (r, c) => ({button: 0, pointerId: 1, clientX: c * 24 + 12, clientY: r * 24 + 12, preventDefault() {}});
globalThis.document = {createElement:()=>surface().canvas};
for (const labels of [['DEAD', 'ALIVE'], ['OFF', 'FIRING', 'DYING'], ['EMPTY', 'TREE', 'FIRE']]) {
    const board = surface();
    const changes = [];
    const data = {width: 7, height: 4, cell_width: 1, pixels: Buffer.alloc(28).toString('base64'),
        empty: 0, brush: 1, revision: 0, ack: 0,
        colors: labels.map((_, i) => ['#D7DEE4', '#16A6AA', '#EF854E'][i]), labels};
    const component = {...board, data, setStateValue(key, value) {assert.equal(key, 'changes'); changes.push(value);}};
    let cleanup = render(component);
    board.canvas.onpointerdown(event(1, 2));
    board.canvas.onpointermove(event(1, 5));
    assert.equal(changes.length, 0); // Un singur mesaj pentru întreaga tușă.
    board.canvas.onpointerup();
    assert.deepEqual(changes.at(-1).cells, [[9, 1], [10, 1], [11, 1], [12, 1]]);
    assert.equal(changes.at(-1).sequence, 4);
    assert.equal('grid' in changes.at(-1), false);
    board.canvas.onpointerdown(event(1, 2));
    board.canvas.onpointerup();
    assert.equal(changes.at(-1).cells.find(([i]) => i === 9)[1], 0);
    const bytes = Buffer.alloc(28);
    for (const [index, code] of changes.at(-1).cells) bytes[index] = code;
    const acknowledged = changes.at(-1).sequence;
    // O editare nouă sosește înaintea confirmării răspunsului precedent.
    board.canvas.onpointerdown(event(3, 6));
    board.canvas.onpointerup();
    cleanup();
    data.pixels = bytes.toString('base64');
    data.ack = acknowledged;
    data.brush = labels.length - 1;
    cleanup = render(component);
    assert.equal(board.canvas._editor.grid[27], 1); // Răspunsul vechi nu șterge editarea nouă.
    assert.equal(board.canvas._editor.pending.size, 1);
    board.canvas.onkeydown({key: 'Enter', preventDefault() {}});
    await new Promise(resolve => setTimeout(resolve, 100));
    const expected = data.brush === 1 ? 0 : data.brush;
    assert.equal(changes.at(-1).cells.find(([i]) => i === 27)[1], expected);
    assert.match(board.canvas.attributes['aria-label'], /Linia 4, coloana 7/);
    board.canvas.onkeydown({key: 'ArrowLeft', preventDefault() {}});
    assert.match(board.canvas.attributes['aria-label'], /coloana 6/);
    cleanup();
}
for (const cellWidth of [1, 2, 4]) {
    const board = surface();
    const bytes = Buffer.alloc(2 * cellWidth);
    bytes.writeUIntLE(1, cellWidth, cellWidth);
    const data = {width: 2, height: 1, cell_width: cellWidth, pixels: bytes.toString('base64'),
        colors: ['#000000', '#16A6AA'], label: 'Dreptunghi'};
    renderMatrix({...board, data});
    assert.deepEqual(Array.from(board.context.image.data), [0, 0, 0, 255, 22, 166, 170, 255]);
    renderMatrix({...board, data: {...data, label: 'Generația următoare'}});
    assert.equal(board.context.draws, 1);
    assert.equal(board.context.strokes, 1,'Cell separators are painted once and cached with the state');
    assert.equal(board.canvas.attributes['aria-label'], 'Generația următoare');
}
console.log('Canvas: culori, bytes/celulă, drag, ștergere, tastatură, patch-uri și confirmări OK');
