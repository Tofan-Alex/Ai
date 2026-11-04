// Verifică handler-ele reale ale editorului fără un browser sau pachete externe.
import {readFile} from 'node:fs/promises';
import assert from 'node:assert/strict';

const source = await readFile(new URL('../cellab_ui/editor.js', import.meta.url), 'utf8');
const {default: render} = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
globalThis.document = {createElement: () => ({style: {}, attributes: {},
    setAttribute(name, value) {this.attributes[name] = value;}})};

for (const states of [['DEAD', 'ALIVE'], ['OFF', 'FIRING', 'DYING'], ['EMPTY', 'TREE', 'FIRE']]) {
    const board = {style: {}, children: [], replaceChildren() {this.children = [];},
        appendChild(cell) {this.children.push(cell);}};
    const changes = [];
    const data = {grid: Array.from({length: 4}, () => Array(7).fill(states[0])),
        empty: states[0], brush: states[1],
        colors: Object.fromEntries(states.map((s, i) => [s, `color-${i}`])),
        labels: Object.fromEntries(states.map(s => [s, s]))};
    const component = {get data() {return {payload: JSON.stringify(data)};}, parentElement: {querySelector: () => board},
        setStateValue(key, grid) {assert.equal(key, 'grid'); changes.push(grid);}};
    render(component);
    assert.equal(board.children.length, 28);
    board.children[9].onclick();
    board.children[10].onclick();
    assert.equal(changes.at(-1)[1][2], states[1]);
    assert.equal(changes.at(-1)[1][3], states[1]);
    assert.equal(data.grid[1][2], states[0]); // Fără mutarea datelor primite.
    board.children[9].onclick();
    assert.equal(changes.at(-1)[1][2], states[0]);
    assert.equal(changes[0][1][2], states[1]); // Snapshot-uri independente.
    data.grid = changes.at(-1);
    data.brush = states.at(-1);
    render(component);
    board.children[27].onclick();
    assert.equal(changes.at(-1)[3][6], states.at(-1));
    assert.match(board.children[27].attributes['aria-label'], /Linia 4, coloana 7/);
    data.brush = states[0];
    data.grid = changes.at(-1);
    render(component);
    board.children[27].onclick();
    assert.equal(changes.at(-1)[3][6], states[0]);
}
console.log('Editor: click, ștergere, toate stările, coordonate și snapshot-uri OK');
