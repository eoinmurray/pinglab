// A storyboard, not inference. Every example uses the same displayed wiring.
// Each scripted route ends in one output spike, counted only after arrival.
const drawDigits = (() => {
  const style=getComputedStyle(document.documentElement);
  const [ink,blue,red,paper,muted,rule]=['ink','blue','red','paper','muted','rule']
    .map(name=>style.getPropertyValue('--'+name).trim());
  let seed=701;
  const random=()=>(seed=seed*16807%2147483647)/2147483647;
  const choose=list=>list[Math.floor(random()*list.length)];
  const grid=28, size=10, left=6, top=108;
  const scenes=[
    ['M5 6 Q13 5 23 5 C18 10 14 17 10 24',[1,4,2,1,1,0,0,14,1,3]],
    ['M6 7 C14 1 28 4 13 13 C26 11 20 24 11 24 Q6 24 5 21',[1,1,3,13,0,4,0,1,5,2]],
    ['M14 13 C-2 6 19 0 21 7 C22 13 5 14 6 21 C8 28 31 22 14 13',[4,0,1,3,0,1,4,1,15,3]],
    ['M9 10 Q14 7 17 4 Q16 12 13 24',[0,14,1,0,2,0,0,4,1,1]]
  ];

  const layers=[12,10,8,10].map((n,l)=>Array.from({length:n},(_,i)=>({
    x:385+l*190,y:78+i*333/(n-1),incoming:[],times:[]
  })));
  const mesh=new Path2D();
  for(let l=1;l<layers.length;l++){
    const prev=layers[l-1];
    layers[l].forEach((node,i)=>{
      const centre=Math.round(i*(prev.length-1)/(layers[l].length-1));
      const indices=new Set([centre,Math.max(0,centre-1),Math.min(prev.length-1,centre+1)]);
      while(indices.size<4) indices.add(Math.floor(random()*prev.length));
      for(const index of indices){
        const source=prev[index];
        node.incoming.push(source);
        mesh.moveTo(source.x,source.y);
        mesh.lineTo(node.x,node.y);
      }
    });
  }

  // Rasterise original strokes once. Pixel intensity controls the rate of flashes.
  function pixelsFor(path){
    const bitmap=document.createElement('canvas');
    bitmap.width=bitmap.height=grid;
    const c=bitmap.getContext('2d');
    c.lineWidth=2.65;c.lineJoin=c.lineCap='round';
    c.stroke(new Path2D(path));
    const data=c.getImageData(0,0,grid,grid).data;
    const pixels=[];
    for(let i=0;i<grid*grid;i++){
      const darkness=data[4*i+3]/255;
      if(!darkness) continue;
      pixels.push({x:left+size*(i%grid+.5),y:top+size*(Math.floor(i/grid)+.5),darkness});
    }
    return pixels;
  }
  const step=.29;
  const examples=scenes.map(([path,counts],scene)=>{
    const pixels=pixelsFor(path);
    for(const node of layers.flat()) node.times[scene]=[];
    const routes=[];
    // Sample in proportion to ink coverage. Only routed spikes light a pixel.
    const pool=pixels.flatMap(pixel=>Array(Math.round(pixel.darkness*16)).fill(pixel));
    counts.forEach((count,digit)=>{
      const output=layers[3][digit];
      for(let i=0;i<count;i++){
        const jitter=(i+random()*.8)/count;
        // Let the first pixel reach the output before the other routes start.
        const start=routes.length?1.43+.94*jitter:.12;
        const route=[output];
        for(let l=3;l>0;l--) route.unshift(choose(route[0].incoming));
        route.forEach((node,j)=>node.times[scene].push(start+(j+1)*step));
        const pixel=choose(pool);
        routes.push({start,points:[pixel,...route]});
      }
    });
    return {pixels,routes};
  });

  return function draw(ctx,p){
    const scene=Math.min(Math.floor(p*examples.length),examples.length-1);
    const t=(p*examples.length-scene)*5;
    const {pixels,routes}=examples[scene];
    ctx.clearRect(0,0,1312,500);
    ctx.save();
    ctx.lineCap=ctx.lineJoin='round';
    function label(text,x,y,color=ink,font=23,align='center'){
      ctx.fillStyle=color;ctx.textAlign=align;
      ctx.font=font+'px "IBM Plex Sans", sans-serif';
      ctx.fillText(text,x,y);
    }
    function circle(x,y,r,color,border){
      ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);
      ctx.fillStyle=color;ctx.fill();
      if(border){ctx.lineWidth=2.2;ctx.strokeStyle=border;ctx.stroke()}
    }
    label('Input image',146,32,ink,25);
    label('Spiking neural network',575,32,ink,25);
    label('Output',955,32,ink,25);
    label('Spike count',1158,32,ink,25);

    ctx.fillStyle=paper;
    ctx.fillRect(left,top,size*grid,size*grid);
    ctx.fillStyle=ink;
    for(const pixel of pixels){
      ctx.globalAlpha=pixel.darkness;
      ctx.fillRect(pixel.x-size/2,pixel.y-size/2,size,size);
    }
    ctx.globalAlpha=.32;
    ctx.strokeStyle=rule;ctx.lineWidth=.8;
    ctx.beginPath();
    for(let i=1;i<grid;i++){
      ctx.moveTo(left+i*size,top);ctx.lineTo(left+i*size,top+grid*size);
      ctx.moveTo(left,top+i*size);ctx.lineTo(left+grid*size,top+i*size);
    }
    ctx.stroke();
    ctx.globalAlpha=1;
    ctx.strokeStyle=ink;ctx.lineWidth=1.6;
    ctx.strokeRect(left,top,size*grid,size*grid);
    label('28 × 28 pixels',146,425,muted,20);
    ctx.globalAlpha=.26;ctx.lineWidth=1.5;ctx.strokeStyle=muted;ctx.stroke(mesh);
    ctx.globalAlpha=1;

    const counts=layers[3].map(node=>node.times[scene].filter(s=>s<=t).length);
    const winner=t>=3.55 ? counts.indexOf(Math.max(...counts)) : -1;
    for(const {start,points} of routes){
      // Outline the source just before launch and throughout the first hop.
      if(t>=start-.09 && t<start+step){
        const {x,y}=points[0];
        ctx.strokeStyle=paper;ctx.lineWidth=4.5;
        ctx.strokeRect(x-size/2,y-size/2,size,size);
        ctx.strokeStyle=red;ctx.lineWidth=2.8;
        ctx.strokeRect(x-size/2,y-size/2,size,size);
      }
      const phase=(t-start)/step;
      if(phase<0 || phase>=4) continue;
      const i=Math.floor(phase), a=points[i], b=points[i+1], f=phase-i;
      const x=a.x+(b.x-a.x)*f,y=a.y+(b.y-a.y)*f;
      if(i===0){
        ctx.strokeStyle=blue;ctx.lineWidth=1.4;ctx.globalAlpha=.42;
        ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
        ctx.globalAlpha=1;
      }
      // Keep the square visible inside the image. Moving dots begin at the frame.
      if(i!==0 || x>left+grid*size) circle(x,y,5.6,red,paper);
    }
    layers.forEach((layer,l)=>layer.forEach(({x,y,times},i)=>{
      const events=times[scene];
      const firing=events.some(s=>t>=s && t-s<.105);
      const next=Math.min(...events.filter(s=>s>t));
      const radius=l===3?12:10;
      circle(x,y,radius,firing?red:paper,firing?red:blue);
      if(!firing && l<3 && next-t<step){
        ctx.save();ctx.clip();ctx.fillStyle=blue;
        const height=2*radius*(1-(next-t)/step);
        ctx.fillRect(x-radius,y+radius-height,2*radius,height);ctx.restore();
      }
      if(l!==3) return;
      const selected=i===winner;
      if(selected){
        ctx.lineWidth=2;ctx.strokeStyle=red;
        ctx.strokeRect(970,y-16,337,32);
      }
      label(i,990,y+7,selected?red:ink,22);
      ctx.fillStyle=rule;ctx.fillRect(1018,y-1,236,2);
      ctx.fillStyle=selected?red:blue;
      ctx.fillRect(1018,y-6,counts[i]*15,12);
      label(counts[i],1292,y+7,selected?red:ink,22,'right');
    }));
    label('Scripted example',893,479,muted,19);
    label('Prediction',1094,480,ink,25);
    label(winner<0?'–':winner,1212,489,winner<0?muted:red,58);
    ctx.restore();
  };
})();
