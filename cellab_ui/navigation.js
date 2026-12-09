export default function({parentElement, data, setStateValue}) {
    const root = parentElement.querySelector('.trajectory-navigation');
    const model = root._navigation ?? {sequence: data.ack};
    root._navigation = model;
    // Keep newer local actions while a response to an older action is arriving.
    if (model.sequence <= data.ack) {
        model.frame = data.frame;
        model.playing = data.playing;
        model.rate = data.rate;
        model.sequence = data.ack;
    }
    const previous = root.querySelector('.nav-prev');
    const next = root.querySelector('.nav-next');
    const play = root.querySelector('.nav-play');
    const range = root.querySelector('.nav-range');
    const number = root.querySelector('.nav-number');
    const rates = root.querySelectorAll('.nav-rate');
    const progress = root.querySelector('.nav-progress');
    function draw() {
        previous.disabled = model.frame <= 0;
        next.disabled = model.frame >= data.maximum;
        play.textContent = model.playing ? 'Ⅱ Pauză slideshow' : '▶ Redă slideshow';
        play.setAttribute('aria-label', model.playing ? 'Pauză slideshow' : 'Redă slideshow');
        range.max = number.max = data.maximum;
        range.value = model.frame;
        if (number !== document.activeElement) number.value = model.frame;
        rates.forEach(input => {input.checked = Number(input.value) === model.rate;});
        progress.textContent = `Pasul ${model.frame} din ${data.maximum}`;
    }
    function send() {
        model.sequence++;
        setStateValue('command', {sequence:model.sequence, frame:model.frame,
                                 rate:model.rate, playing:model.playing});
        draw();
    }
    function seek(value) {
        if (!Number.isInteger(value)) return;
        model.frame = Math.max(0, Math.min(data.maximum, value));
        model.playing = false;
        send();
    }
    previous.onclick = () => seek(model.frame - 1);
    next.onclick = () => seek(model.frame + 1);
    play.onclick = () => {
        if (!model.playing && model.frame >= data.maximum) model.frame = 0;
        model.playing = !model.playing && model.frame < data.maximum;
        send();
    };
    range.oninput = () => seek(Number(range.value));
    number.oninput = () => {
        if (number.value.trim() !== '') seek(Number(number.value));
    };
    number.onblur = () => {number.value = model.frame;};
    rates.forEach(input => {input.onchange = () => {model.rate = Number(input.value); send();};});
    draw();
    return () => {
        previous.onclick = next.onclick = play.onclick = range.oninput = number.oninput = number.onblur = null;
        rates.forEach(input => {input.onchange = null;});
    };
}
