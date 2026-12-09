// Paint one immutable state into a persistent, high-resolution Canvas.
function drawCellGrid(canvas, codes, width, height, colors, maxHeight = 520) {
    const available = canvas.parentElement?.clientWidth || 740;
    const cssWidth = Math.max(1, Math.min(available - 2, 740, maxHeight * width / height));
    const cssHeight = cssWidth * height / width;
    const dpr = Math.min(globalThis.devicePixelRatio || 1, 2);
    const cache = canvas._cellGrid;
    if (cache && cache.codes === codes && cache.cssWidth === cssWidth && cache.dpr === dpr &&
        cache.width === width && cache.height === height) return;
    const backingWidth = Math.max(1, Math.round(cssWidth * dpr));
    const backingHeight = Math.max(1, Math.round(cssHeight * dpr));
    if (canvas.width !== backingWidth) canvas.width = backingWidth;
    if (canvas.height !== backingHeight) canvas.height = backingHeight;
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;
    let surface = canvas._surface;
    if (!surface || surface.width !== width || surface.height !== height) {
        surface = document.createElement('canvas');
        surface.width = width;
        surface.height = height;
        canvas._surface = surface;
        canvas._image = surface.getContext('2d').createImageData(width, height);
    }
    const palette = colors.map(hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)));
    const pixels = canvas._image;
    for (let i = 0; i < codes.length; i++) {
        const rgb = palette[codes[i]];
        pixels.data[i * 4] = rgb[0]; pixels.data[i * 4 + 1] = rgb[1];
        pixels.data[i * 4 + 2] = rgb[2]; pixels.data[i * 4 + 3] = 255;
    }
    surface.getContext('2d').putImageData(pixels, 0, 0);
    const context = canvas.getContext('2d');
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.imageSmoothingEnabled = false;
    context.clearRect(0, 0, cssWidth, cssHeight);
    context.drawImage(surface, 0, 0, cssWidth, cssHeight);
    context.beginPath();
    for (let x = 1; x < width; x++) {
        const px = Math.round(x * cssWidth / width * dpr) / dpr + .5 / dpr;
        context.moveTo(px, 0); context.lineTo(px, cssHeight);
    }
    for (let y = 1; y < height; y++) {
        const py = Math.round(y * cssHeight / height * dpr) / dpr + .5 / dpr;
        context.moveTo(0, py); context.lineTo(cssWidth, py);
    }
    context.lineWidth = 1 / dpr;
    context.strokeStyle = cssWidth / width >= 4 ? 'rgba(255,255,255,.7)' : 'rgba(255,255,255,.3)';
    context.stroke();
    canvas._cellGrid = {codes, cssWidth, dpr, width, height};
}
