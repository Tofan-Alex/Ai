export default function({parentElement, data, setStateValue}) {
    const root = parentElement.querySelector('.comparison-player');
    const nav = root.querySelector('.trajectory-navigation');
    const model = root._player ?? {frame:data.frame, rate:data.rate, playing:false, sequence:data.ack,
                                  windows:new Map(), nextAt:0, request:null};
    root._player = model;
    for (const packet of data.windows) {
        if (!model.windows.has(packet.start)) {
            const frames = {};
            for (const [name, encoded] of Object.entries(packet.frames)) {
                const raw = atob(encoded), bytes = new Uint8Array(raw.length);
                for (let i=0;i<raw.length;i++) bytes[i] = raw.charCodeAt(i);
                frames[name] = bytes;
            }
            model.windows.set(packet.start, {...packet, frames});
        }
        if (model.request >= packet.start && model.request < packet.start + packet.count) model.request = null;
    }
    function packetFor(frame) {
        return [...model.windows.values()].find(p => frame >= p.start && frame < p.start + p.count);
    }
    // Keep at most four packets; retain the current and first packets.
    for (const [start, packet] of model.windows) {
        if (model.windows.size <= 4) break;
        if (start !== 0 && packet !== packetFor(model.frame) && !data.windows.some(p=>p.start===start)) model.windows.delete(start);
    }
    model.sequence = Math.max(model.sequence, data.ack);
    const previous=nav.querySelector('.nav-prev'), next=nav.querySelector('.nav-next');
    const play=nav.querySelector('.nav-play'), range=nav.querySelector('.nav-range'), number=nav.querySelector('.nav-number');
    const rates=nav.querySelectorAll('.nav-rate'), progress=nav.querySelector('.nav-progress');
    const title=root.querySelector('.player-title'), status=root.querySelector('.player-status');
    function send(request=model.frame) {
        model.sequence++;
        setStateValue('command',{sequence:model.sequence, frame:model.frame, rate:model.rate,
                                 playing:model.playing, request});
    }
    function request(frame) {
        if (packetFor(frame) || model.request === frame) return;
        model.request = frame;
        send(frame);
    }
    function codes(packet, name, frame) {
        const source = packet.frames[name];
        if (!source) return null;
        const count=data.width*data.height, offset=(frame-packet.start)*count*data.cell_width;
        const view=new DataView(source.buffer, source.byteOffset+offset, count*data.cell_width);
        const result=new Uint32Array(count);
        for(let i=0;i<count;i++) result[i]=data.cell_width===1 ? view.getUint8(i) :
            data.cell_width===2 ? view.getUint16(i*2,true) : view.getUint32(i*4,true);
        return result;
    }
    function draw() {
        previous.disabled=model.frame<=0; next.disabled=model.frame>=data.maximum;
        play.textContent=model.playing?'Ⅱ Pauză slideshow':'▶ Redă slideshow';
        play.setAttribute('aria-label',model.playing?'Pauză slideshow':'Redă slideshow');
        range.max=number.max=data.maximum; range.value=model.frame;
        if(number!==document.activeElement) number.value=model.frame;
        rates.forEach(input=>{input.checked=Number(input.value)===model.rate;});
        progress.textContent=`Pasul ${model.frame} din ${data.maximum}`;
        const packet=packetFor(model.frame);
        if(!packet) {status.textContent='Se încarcă lotul de cadre…'; request(model.frame); return false;}
        status.textContent='Cadre sincronizate · redare locală în browser · separatoare între celule';
        if (model.painted !== model.frame || model.repaint) {
            const exact=codes(packet,'exact',model.frame);
            model.current={exact};
            for(const name of ['exact','cnn','bayes']) {
                const values=name==='exact'?exact:codes(packet,name,model.frame);
                const canvas=root.querySelector(`.grid-${name}`);
                if (!values) {canvas.style.display='none'; continue;}
                model.current[name]=values;
                drawCellGrid(canvas,values,data.width,data.height,data.colors,240);
                canvas.setAttribute('aria-label',`${name}, generația ${data.base_generation+model.frame}`);
                if(name!=='exact') {
                    const errors=new Uint32Array(exact.length); let wrong=0;
                    for(let i=0;i<exact.length;i++) {errors[i]=exact[i]===values[i]?0:1; wrong+=errors[i];}
                    drawCellGrid(root.querySelector(`.grid-error-${name}`),errors,data.width,data.height,['#D7DEE4','#EF854E'],240);
                    root.querySelector(`.score-${name}`).textContent=`${(100*(1-wrong/exact.length)).toFixed(2)}%`;
                    const row=packet.rows[model.frame-packet.start];
                    const localAccuracy=row?.[name==='cnn'?'one_step_accuracy':'bayes_one_step_accuracy'];
                    const first=data.first_errors?.[name];
                    root.querySelector(`.detail-${name}`).textContent=`${wrong} celule greșite din ${exact.length}\n`+
                        (first==null?'Nicio diferență în pașii calculați.':`Prima diferență: pasul ${first}`)+
                        (localAccuracy==null?'':`\nUn pas din starea exactă: ${(100*localAccuracy).toFixed(2)}%`);
                }
            }
            if(!data.has_bayes) {
                root.querySelector('.grid-error-bayes').style.display='none';
                root.querySelector('.score-bayes').textContent='—';
                root.querySelector('.detail-bayes').textContent='Antrenează Naive Bayes pe datasetul CNN pentru comparație.';
            }
            title.textContent=`Comparație · pasul ${model.frame}`;
            model.painted=model.frame; model.repaint=false;
        }
        // Prefetch before reaching the edge, while buffered frames keep playing.
        if(model.playing && model.frame+12>=packet.start+packet.count && packet.start+packet.count<=data.maximum) request(packet.start+packet.count);
        return true;
    }
    function seek(value) {
        if(!Number.isInteger(value)) return;
        model.frame=Math.max(0,Math.min(data.maximum,value)); model.playing=false;
        model.request=null; draw(); send();
    }
    previous.onclick=event=>{event.preventDefault();seek(model.frame-1);};
    next.onclick=event=>{event.preventDefault();seek(model.frame+1);};
    play.onclick=event=>{
        event.preventDefault();
        if(!model.playing && model.frame>=data.maximum) model.frame=0;
        model.playing=!model.playing && model.frame<data.maximum;
        model.nextAt=performance.now()+1000/model.rate;
        draw();send();
    };
    range.oninput=()=>seek(Number(range.value));
    number.oninput=()=>{if(number.value.trim()!=='')seek(Number(number.value));};
    number.onblur=()=>{number.value=model.frame;};
    number.onkeydown=event=>{if(event.key==='Enter'){event.preventDefault();number.blur();}};
    rates.forEach(input=>{input.onchange=()=>{model.rate=Number(input.value);model.nextAt=performance.now()+1000/model.rate;draw();send();};});
    const exportButton=root.querySelector('.player-export');
    exportButton.onclick=event=>{
        event.preventDefault();
        if(model.painted!==model.frame) return;
        const decode=values=>Array.from({length:data.height},(_,r)=>Array.from(values.slice(r*data.width,(r+1)*data.width),id=>data.states[id]));
        const result={step:model.frame,exact:decode(model.current.exact),predicted:decode(model.current.cnn),
                      initial:decode(codes(packetFor(0),'exact',0)),
                      naive_bayes:model.current.bayes?decode(model.current.bayes):null};
        const url=URL.createObjectURL(new Blob([JSON.stringify(result)],{type:'application/json'}));
        const link=document.createElement('a'); link.href=url;link.download=`comparatie_pas_${model.frame}.json`;link.click();
        setTimeout(()=>URL.revokeObjectURL(url),1000);
    };
    let active=true;
    function animate(now) {
        if(!active)return;
        if(model.playing && now>=model.nextAt) {
            if(packetFor(model.frame+1)) {
                model.frame++;model.nextAt=now+1000/model.rate;
                if(model.frame>=data.maximum){model.playing=false;send();}
                draw();
            } else {request(model.frame+1);model.nextAt=now+1000/model.rate;}
        }
        model.raf=requestAnimationFrame(animate);
    }
    const resize=typeof ResizeObserver==='undefined'?null:new ResizeObserver(()=>{model.repaint=true;draw();});
    resize?.observe(root);
    draw();model.raf=requestAnimationFrame(animate);
    return ()=>{
        active=false;cancelAnimationFrame(model.raf);resize?.disconnect();
        previous.onclick=next.onclick=play.onclick=range.oninput=number.oninput=number.onblur=number.onkeydown=exportButton.onclick=null;
        rates.forEach(input=>{input.onchange=null;});
    };
}
