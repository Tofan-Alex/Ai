export default function({parentElement, data}) {
    const canvas = parentElement.querySelector('canvas');
    canvas.setAttribute('aria-label', data.label);
    canvas.style.maxWidth = `${Math.min(740, 520 * data.width / data.height)}px`;
    const colors = data.colors.join(',');
    if (canvas._pixels === data.pixels && canvas._colors === colors && canvas.width === data.width && canvas.height === data.height) return;
    if (canvas.width !== data.width) canvas.width = data.width;
    if (canvas.height !== data.height) canvas.height = data.height;
    const context = canvas.getContext('2d');
    const image = context.createImageData(data.width, data.height);
    const raw = atob(data.pixels);
    const palette = data.colors.map(hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)));
    for (let index = 0; index < data.width * data.height; index++) {
        let code = 0;
        for (let byte = 0; byte < data.cell_width; byte++) {
            code += raw.charCodeAt(index * data.cell_width + byte) * (2 ** (8 * byte));
        }
        const rgb = palette[code];
        image.data.set(rgb, index * 4);
        image.data[index * 4 + 3] = 255;
    }
    context.putImageData(image, 0, 0);
    canvas._pixels = data.pixels;
    canvas._colors = colors;
}
