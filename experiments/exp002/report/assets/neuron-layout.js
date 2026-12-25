// Layout randomness is independent of the spike trains. Keep the geometry fixed
// while scrubbing, and use the same curves for fibres and travelling pulses.
function neuronLayout(count,cx,cy,rx,ry,spacing,radius){
  let seed=739;
  const random=()=>(seed=seed*16807%2147483647)/2147483647;
  const cells=[{x:cx,y:cy}];
  const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
  while(cells.length<count){
    let best,clearance=0;
    for(let i=0;i<120;i++){
      const u=random()*2-1,v=random()*2-1;
      if(Math.abs(u)**2.7+Math.abs(v)**2.7>1) continue;
      const candidate={x:cx+rx*u,y:cy+ry*v};
      const gap=Math.min(...cells.map(c=>distance(c,candidate)));
      if(gap>clearance){best=candidate;clearance=gap}
      if(gap>=spacing) break;
    }
    cells.push(best);
  }

  const branches=new Path2D();
  for(const {x,y} of cells){
    const phase=random()*Math.PI;
    for(let j=0;j<5;j++){
      const a=phase+j*2*Math.PI/5+random()*.5;
      const r=radius*(1.34+.42*random());
      const u=x+r*Math.cos(a),v=y+r*Math.sin(a);
      branches.moveTo(x,y);branches.lineTo(u,v);
      for(const sign of [-1,1]){
        const end=a+sign*(.28+random()*.55), length=radius*(.3+.44*random());
        branches.moveTo(u,v);
        branches.lineTo(u+length*Math.cos(end),v+length*Math.sin(end));
      }
    }
  }

  const fibres=new Path2D();
  function connect(a,b){
    const dx=b.x-a.x,dy=b.y-a.y,length=distance(a,b);
    // Prefer a small bend, routing around intervening cell bodies when needed.
    const bend=(random()<.5?-1:1)*Math.min(.26*length,24);
    let point,u,v;
    for(const offset of [bend,-bend,2*bend,-2*bend]){
      u=(a.x+b.x)/2-offset*dy/length;
      v=(a.y+b.y)/2+offset*dx/length;
      point=t=>({
        x:(1-t)**2*a.x+2*t*(1-t)*u+t*t*b.x,
        y:(1-t)**2*a.y+2*t*(1-t)*v+t*t*b.y
      });
      if(!cells.some(c=>c!==a && c!==b &&
        [.2,.35,.5,.65,.8].some(t=>distance(c,point(t))<radius+3))) break;
    }
    fibres.moveTo(a.x,a.y);
    fibres.quadraticCurveTo(u,v,b.x,b.y);
    return point;
  }
  function draw(ctx,color,width){
    ctx.save();
    ctx.strokeStyle=color;
    ctx.lineWidth=width;ctx.stroke(fibres);
    ctx.lineWidth=width*.8;ctx.stroke(branches);
    ctx.restore();
  }
  return {cells,connect,draw,distance};
}
