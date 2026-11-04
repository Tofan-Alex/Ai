export default function(component) {
    const {parentElement, setStateValue} = component;
    const data = component.data.payload ? JSON.parse(component.data.payload) : component.data;
    const grid = data.grid.map(row => [...row]);
    const board = parentElement.querySelector('.editor-grid');
    board.replaceChildren();
    board.style.gridTemplateColumns = `repeat(${grid[0].length}, 24px)`;
    grid.forEach((row, r) => row.forEach((state, c) => {
        const cell = document.createElement('button');
        cell.type = 'button';
        cell.style.background = data.colors[state];
        cell.setAttribute('aria-label', `Linia ${r + 1}, coloana ${c + 1}: ${data.labels[state]}`);
        cell.title = `(${r + 1}, ${c + 1}) · ${data.labels[state]}`;
        cell.onclick = () => {
            // Un al doilea click cu aceeași pensulă șterge celula.
            const next = grid[r][c] === data.brush ? data.empty : data.brush;
            grid[r][c] = next;
            cell.style.background = data.colors[next];
            cell.setAttribute('aria-label', `Linia ${r + 1}, coloana ${c + 1}: ${data.labels[next]}`);
            cell.title = `(${r + 1}, ${c + 1}) · ${data.labels[next]}`;
            setStateValue('grid', grid.map(line => [...line]));
        };
        board.appendChild(cell);
    }));
}
