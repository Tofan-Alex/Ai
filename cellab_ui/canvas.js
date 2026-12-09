export default function({parentElement, data}) {
    const canvas = parentElement.querySelector('canvas');
    canvas.setAttribute('aria-label', data.label);
    if (canvas._pixels !== data.pixels || canvas._colors !== data.colors.join(',')) {
        const raw = atob(data.pixels);
        const codes = new Uint32Array(data.width * data.height);
        for (let index = 0; index < codes.length; index++) {
        let code = 0;
        for (let byte = 0; byte < data.cell_width; byte++) {
            code += raw.charCodeAt(index * data.cell_width + byte) * (2 ** (8 * byte));
        }
            codes[index] = code;
        }
        canvas._codes = codes;
        canvas._pixels = data.pixels;
        canvas._colors = data.colors.join(',');
    }
    const paint = () => drawCellGrid(canvas, canvas._codes, data.width, data.height, data.colors, data.max_height ?? 520);
    paint();
    const resize = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(paint);
    resize?.observe(canvas.parentElement);
    return () => resize?.disconnect();
}
