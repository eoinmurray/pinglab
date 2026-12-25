// Illustrative weight schedule, not a simulation of a plasticity rule.
const drawLearning=(()=>{
  const style=getComputedStyle(document.documentElement);
  const [ink,blue,red,paper,muted,rule]=['ink','blue','red','paper','muted','rule']
    .map(name=>style.getPropertyValue('--'+name).trim());
  const input={x:65,y:306};
  const middle=[171,306,441].map(y=>({x:300,y}));
  const targets=[0,0,1,2,2].map((parent,i)=>({x:552,y:126+i*90,parent}));
  const repeats=10, threshold=6, relay=.28, arrival=.56;

  return function draw(ctx,p){
    const iteration=Math.min(repeats,Math.floor(p*repeats)+1);
    const time=p*repeats-(iteration-1);
    const weights=[11-iteration,2,3,2,iteration];
    ctx.clearRect(0,0,868,548);
    ctx.save();
    ctx.lineJoin=ctx.lineCap='round';
    function label(text,x,y,size=23,color=ink,align='center'){
      ctx.font=size+'px "IBM Plex Sans", sans-serif';
      ctx.textAlign=align;ctx.fillStyle=color;ctx.fillText(text,x,y);
    }
    function circle(x,y,r,fill,border,width=2){
      ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);
      if(fill){ctx.fillStyle=fill;ctx.fill()}
      if(border){ctx.lineWidth=width;ctx.strokeStyle=border;ctx.stroke()}
    }
    function branch(a,b,width,start,end){
      const dx=b.x-a.x;
      ctx.beginPath();ctx.moveTo(a.x,a.y);
      ctx.bezierCurveTo(a.x+dx/3,a.y,b.x-dx/3,b.y,b.x,b.y);
      ctx.lineWidth=width;ctx.strokeStyle=blue;ctx.stroke();
      const f=(time-start)/(end-start);
      if(f>=0 && f<1){
        circle(a.x+dx*f,a.y+(b.y-a.y)*f*f*(3-2*f),8,red,paper,1.5);
      }
    }
    function neuron({x,y},active){
      circle(x,y,25,active?red:paper,active?red:blue,3);
      circle(x,y,9,active?paper:blue);
    }

    label('Iteration '+iteration+' of '+repeats,434,31,27);
    label('Input',input.x,78);
    label('Intermediate neurons',middle[0].x,78);
    label('Targets',targets[0].x,78);
    label('Relative weight',751,78);
    for(const cell of middle) branch(input,cell,4,0,relay);
    targets.forEach((cell,i)=>{
      branch(middle[cell.parent],cell,1.2+.7*weights[i],relay,arrival);
    });
    neuron(input,time<.19);
    for(const cell of middle) neuron(cell,time>=relay && time<relay+.19);

    // Every target receives the pulse. Only a full cell emits a spike.
    targets.forEach(({x,y},i)=>{
      const weight=weights[i],r=28;
      const age=time-arrival;
      const fires=age>=0 && weight>=threshold;
      const level=age<0 ? 0 : Math.min(1,weight/threshold);
      circle(x,y,r,paper);
      ctx.save();ctx.clip();
      label(i+1,x,y+8);
      ctx.beginPath();
      ctx.rect(x-r,y+r-2*r*level,2*r,2*r*level);
      ctx.clip();
      ctx.fillStyle=muted;
      ctx.fill();
      label(i+1,x,y+8,23,paper);
      ctx.restore();
      circle(x,y,r,null,fires?red:blue,fires?4:3);
      if(fires){
        circle(x,y,r+7,null,red);
        label('Spike',x+45,y+8,21,red,'left');
      }
      ctx.fillStyle=rule;ctx.fillRect(670,y-6,116,12);
      ctx.fillStyle=blue;ctx.fillRect(670,y-6,116*weight/10,12);
      label(weight+'/10',862,y+8,22,ink,'right');
    });
    ctx.restore();
  };
})();
