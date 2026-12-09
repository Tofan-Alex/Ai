export default function({parentElement, data, setStateValue}) {
    const canvas = parentElement.querySelector('canvas');
    const cursor = parentElement.querySelector('.editor-cursor');
    const size = 24;
    const total = data.width * data.height;
    const context = canvas.getContext('2d');
    const old = canvas._editor;
    const model = old && old.revision === data.revision ? old : {
        revision: data.revision, sequence: data.ack, pending: new Map(), row: 0, column: 0,
    };
    canvas._editor = model;
    model.sequence = Math.max(model.sequence, data.ack);
    for (const [index, edit] of model.pending) {
        if (edit.sequence <= data.ack) model.pending.delete(index);
    }
    const raw = atob(data.pixels);
    model.grid = new Uint32Array(total);
    for (let index = 0; index < total; index++) {
        for (let byte = 0; byte < data.cell_width; byte++) {
            model.grid[index] += raw.charCodeAt(index * data.cell_width + byte) * (2 ** (8 * byte));
        }
    }
    for (const [index, edit] of model.pending) model.grid[index] = edit.code;
    canvas.width = data.width;
    canvas.height = data.height;
    canvas.style.width = `${data.width * size}px`;
    canvas.style.height = `${data.height * size}px`;
    canvas.setAttribute('aria-rowcount', data.height);
    canvas.setAttribute('aria-colcount', data.width);
    const palette = data.colors.map(hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)));
    const image = context.createImageData(data.width, data.height);
    model.grid.forEach((code, index) => {
        image.data.set(palette[code], index * 4);
        image.data[index * 4 + 3] = 255;
    });
    context.putImageData(image, 0, 0);

    function focusCell(row, column) {
        model.row = Math.max(0, Math.min(data.height - 1, row));
        model.column = Math.max(0, Math.min(data.width - 1, column));
        cursor.style.top = `${model.row * size}px`;
        cursor.style.left = `${model.column * size}px`;
        const code = model.grid[model.row * data.width + model.column];
        canvas.setAttribute('aria-label', `Matrice editabilă. Linia ${model.row + 1}, coloana ${model.column + 1}: ${data.labels[code]}`);
    }
    function flush() {
        clearTimeout(model.timer);
        if (!model.pending.size) return;
        setStateValue('changes', {
            revision: data.revision, sequence: model.sequence,
            cells: Array.from(model.pending, ([index, edit]) => [index, edit.code]),
        });
    }
    function paint(row, column, code) {
        const index = row * data.width + column;
        if (model.grid[index] === code) return;
        model.grid[index] = code;
        model.sequence++;
        model.pending.set(index, {code, sequence: model.sequence});
        context.fillStyle = data.colors[code];
        context.fillRect(column, row, 1, 1);
        focusCell(row, column);
    }
    function position(event) {
        const rect = canvas.getBoundingClientRect();
        return [
            Math.max(0, Math.min(data.height - 1, Math.floor((event.clientY - rect.top) / rect.height * data.height))),
            Math.max(0, Math.min(data.width - 1, Math.floor((event.clientX - rect.left) / rect.width * data.width))),
        ];
    }
    canvas.onpointerdown = event => {
        if (event.button !== 0) return;
        event.preventDefault();
        canvas.focus({preventScroll: true});
        canvas.setPointerCapture(event.pointerId);
        const [row, column] = position(event);
        model.drawing = true;
        model.stroke = model.grid[row * data.width + column] === data.brush ? data.empty : data.brush;
        paint(row, column, model.stroke);
        focusCell(row, column);
    };
    canvas.onpointermove = event => {
        if (!model.drawing) return;
        const [row, column] = position(event);
        // Interpolează pentru a nu lăsa goluri când mouse-ul se mișcă repede.
        const dr = row - model.row, dc = column - model.column;
        const steps = Math.max(Math.abs(dr), Math.abs(dc));
        const startRow = model.row, startColumn = model.column;
        for (let step = 1; step <= steps; step++) {
            paint(Math.round(startRow + dr * step / steps), Math.round(startColumn + dc * step / steps), model.stroke);
        }
        focusCell(row, column);
    };
    canvas.onpointerup = canvas.onpointercancel = () => {
        if (!model.drawing) return;
        model.drawing = false;
        flush();
    };
    canvas.onlostpointercapture = canvas.onpointerup;
    canvas.onblur = flush;
    canvas.onkeydown = event => {
        const offsets = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]};
        if (offsets[event.key]) {
            event.preventDefault();
            const [dr, dc] = offsets[event.key];
            focusCell(model.row + dr, model.column + dc);
            cursor.scrollIntoView({block: 'nearest', inline: 'nearest'});
        } else if (event.key === ' ' || event.key === 'Enter') {
            event.preventDefault();
            const code = model.grid[model.row * data.width + model.column];
            paint(model.row, model.column, code === data.brush ? data.empty : data.brush);
            clearTimeout(model.timer);
            model.timer = setTimeout(flush, 80);
        }
    };
    focusCell(model.row, model.column);
    return () => {
        clearTimeout(model.timer);
        // Livrează și editările de tastatură înaintea unei alte actualizări.
        if (model.pending.size && model.sequence > data.ack) flush();
        canvas.onpointerdown = canvas.onpointermove = canvas.onpointerup = canvas.onpointercancel = canvas.onkeydown = canvas.onblur = canvas.onlostpointercapture = null;
    };
}
