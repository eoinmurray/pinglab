// Both views use identical neuron geometry and spike times.
const drawBrain = (() => {
  const style = getComputedStyle(document.documentElement);
  const [ink, blue, red, paper] = ['ink','blue','red','paper'].map(k => style.getPropertyValue('--'+k).trim());
  const tau = 2*Math.PI;
  const clamp = t => Math.max(0, Math.min(1,t));
  const smooth = t => clamp(t)**2 * (3-2*clamp(t));
  let seed = 3921;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;

  const cortex = new Path2D(`M411 323
    C379 327 357 308 356 281 Q330 252 352 217
    Q345 187 371 165 Q372 131 408 115 Q419 82 456 81
    Q476 49 514 55 Q541 26 578 38 Q611 9 652 27
    Q686 12 716 33 Q757 22 779 47 Q815 40 839 70
    Q875 72 887 106 Q925 118 925 155 Q956 174 951 209
    Q985 241 968 271 Q977 306 951 322 Q943 357 902 354
    Q875 359 845 337 Q806 323 771 342 Q737 371 690 372
    C640 379 599 412 553 396 Q518 384 512 351
    Q505 324 529 295 Q492 323 462 315 Q436 333 411 323Z`);
  const hind = new Path2D('M730 362 Q791 305 872 343 C944 373 903 443 836 435 Q773 434 730 362Z');
  const stem = new Path2D('M648 365 Q673 382 684 405 Q677 423 707 435 L735 485 L770 478 Q747 427 751 400 L773 339Z');
  const folds = new Path2D(`
    M529 295 C550 275 583 285 607 254 S683 236 715 203 Q745 176 783 187
    M607 254 C563 245 588 201 552 190 S517 171 524 136
    M652 27 Q623 54 645 90 T629 155 Q605 180 625 212
    M716 33 Q676 64 690 96 T665 149 Q641 166 660 189
    M408 115 C444 121 454 91 478 115 S534 79 551 104 Q574 135 606 116
    M371 165 Q416 140 451 163 T493 149
    M352 217 Q388 198 411 219 T471 206 Q499 191 523 218
    M411 323 C443 300 413 268 458 259 S528 276 546 246
    M578 38 Q547 74 588 81 M779 47 Q733 80 757 120 T734 159
    M887 106 Q844 89 820 130 T792 161
    M951 209 Q918 218 898 183 T836 180 Q821 202 844 219
    M968 271 Q939 247 907 265 T848 247 Q819 215 785 241
    M553 396 Q569 347 617 349 T700 315 Q728 289 758 307
    M568 317 C608 279 641 316 676 277 S748 270 763 248
    M845 337 Q814 311 842 284 M902 354 Q914 321 890 305`);
  for(let i=0;i<6;i++){
    folds.moveTo(767+i*8,362+i*9);
    folds.bezierCurveTo(813,342+i*15,851,392+i*9,894,365+i*9);
  }

  const probe = document.createElement('canvas').getContext('2d');
  const inside = (x,y) => [cortex,hind,stem].some(path=>probe.isPointInPath(path,x,y));
  const cells = [], wires = [];
  const focus = [840,180], zoom = 8;
  const fieldRadius = 360;
  for(let y=21;y<480;y+=13) for(let x=342;x<978;x+=13) {
    const a=x+random()*11, b=y+random()*11;
    if(!inside(a,b) || Math.hypot(a-focus[0],b-focus[1]) < fieldRadius/zoom) continue;
    const near=cells.filter(([u,v])=>Math.hypot(u-a,v-b)<33);
    for(let i=0;i<3 && near.length;i++){
      const [u,v]=near.splice(Math.floor(random()*near.length),1)[0];
      wires.push([a,b,u,v,random()]);
    }
    cells.push([a,b,1.3+random()*1.5]);
  }
  const mesh = new Path2D();
  for(const [x,y,u,v] of wires){mesh.moveTo(x,y);mesh.lineTo(u,v)}
  const nodes = new Path2D();
  for(const [x,y,r] of cells){nodes.moveTo(x+r,y);nodes.arc(x,y,r,0,tau)}

  // Forked dendrites around each cell body.
  // Eight peripheral cells clockwise from the top, and a ninth near the centre.
  const positions = [
    [624,21], [815,69], [903,229], [833,413],
    [651,490], [469,397], [415,202], [479,78], [675,231]
  ];
  const neurons = positions.map(([x,y])=>{
    const branches = new Path2D();
    function grow(a,b,angle,length,level){
      const u=a+length*Math.cos(angle), v=b+length*Math.sin(angle);
      const path=branches;
      path.moveTo(a,b);
      path.quadraticCurveTo((a+u)/2+random()*13-6,(b+v)/2+random()*13-6,u,v);
      if(level>0) for(const sign of [-1,1]){
        if(level<3 && random()<.19) continue;
        grow(u,v,angle+sign*(.16+.68*random()),length*(.6+.3*random()),level-1);
      }
    }
    for(let j=0;j<8;j++) grow(x,y,j*tau/8+random()*.48,22+random()*10,3);
    return {x,y,branches};
  });
  // Directed, recurrent connections. All branches from a cell share its spike times.
  const targets = [[1,8], [2,3], [8,3], [4], [8,5], [6,8], [7,0], [8], [1,3,6]];
  const axons = targets.flatMap((destinations,source) => destinations.map(target => {
    const {x,y}=neurons[source], next=neurons[target];
    const dx=next.x-x, dy=next.y-y, distance=Math.hypot(dx,dy);
    const ux=dx/distance, uy=dy/distance;
    const end=distance-27;
    const bend=source===6 && target===0 ? 36 : (source%2 ? 1 : -1)*distance*.085;
    function point(t){
      const offset=4*bend*t*(1-t);
      return [x+ux*end*t-uy*offset, y+uy*end*t+ux*offset];
    }
    const path=new Path2D();
    path.moveTo(x,y);
    path.quadraticCurveTo(x+ux*end/2-uy*2*bend,y+uy*end/2+ux*2*bend,...point(1));
    next.branches.moveTo(next.x,next.y);
    next.branches.lineTo(next.x-ux*21,next.y-uy*21);
    return {source,path,point,transit:end/920};
  }));


  // Whole cycles per loop keep both views continuous across the replay boundary.
  const trains = neurons.map((_,i)=>({
    cycles:9+Math.floor(random()*3),
    offset:(i*5 % 9)*.067
  }));

  return function draw(ctx,p,duration){
    const fraction=p%1;
    const ages=trains.map(({cycles,offset})=>((fraction*cycles+offset)%1)*duration/(1000*cycles));
    function stroke(path,color,width,alpha=1){
      ctx.globalAlpha=alpha;ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke(path);
    }
    function fill(path,color,alpha=1){
      ctx.globalAlpha=alpha;ctx.fillStyle=color;ctx.fill(path);
    }
    function dot(x,y,r,color,alpha=1){
      const path=new Path2D();path.arc(x,y,r,0,tau);fill(path,color,alpha);
    }

    function field(x,y,scale,detail){
      ctx.save();
      ctx.translate(x,y);
      const boundary = new Path2D();
      boundary.arc(0,0,fieldRadius*scale,0,tau);
      fill(boundary,paper,1);
      stroke(boundary,paper,6);
      stroke(boundary,ink,2);
      ctx.clip(boundary);
      ctx.scale(scale,scale);
      ctx.translate(-656,-250);
      const unit=1/scale;
      const fibreWidth=Math.max(2.8,unit);
      for(const {path,point} of axons){
        stroke(path,blue,fibreWidth);
        dot(...point(1),5,blue);
      }
      neurons.forEach(({x,y,branches},i)=>{
        if(detail) stroke(branches,blue,fibreWidth,.62);
        const r=Math.max(17,2.7*unit);
        dot(x,y,r,blue);
        dot(x,y,9,paper,detail);dot(x,y,6,blue,detail);
        const age=ages[i];
        const flash=age/(i===0 && fraction<.05 ? .27 : .115);
        if(flash<1){
          dot(x,y,r*(i===0 && fraction<.05?2.3:1.2+flash*.8),red,.2*(1-flash));
          dot(x,y,r,red,1-flash);
        }
      });
      for(const {point,source,transit} of axons){
        const age=ages[source];
        if(age<transit){
          const f=age/transit;
          const trail=new Path2D();
          for(let j=0;j<=12;j++) trail.lineTo(...point(Math.max(0,f-.15+j*.0125)));
          stroke(trail,red,fibreWidth);
          const [u,v]=point(f);
          const radius = Math.max(6.6,2.3*unit);
          dot(u,v,2*radius,red,.16);dot(u,v,radius,red);
        }
      }
      ctx.restore();
    }

    ctx.clearRect(0,0,1312,500);
    ctx.save();
    ctx.lineJoin=ctx.lineCap='round';
    ctx.translate(-321,0);
    for(const path of [stem,hind,cortex]){
      fill(path,paper);fill(path,blue,.055);stroke(path,ink,2.4);
    }
    stroke(mesh,blue,.87,.39);
    fill(nodes,blue,.92);
    stroke(folds,paper,7);stroke(folds,ink,1.8,.42);
    stroke(cortex,ink,2.4);
    const radius = 2.7;
    for(const [x,y,u,v,phase] of wires){
      const f=((fraction*2+phase)%1)*duration/(2*160);
      if(f>=1) continue;
      const alpha=Math.sin(Math.PI*f)**.5;
      const a=x+(u-x)*f,b=y+(v-y)*f;
      dot(a,b,radius*2,red,.16*alpha);dot(a,b,radius,red,alpha);
    }

    // Common external tangents connect the selected region to the magnified view.
    const inset = [1320,250], insetScale = .64;
    const dx=inset[0]-focus[0], dy=inset[1]-focus[1];
    const small=fieldRadius/zoom, large=fieldRadius*insetScale;
    const angle=Math.acos((small-large)/Math.hypot(dx,dy));
    const guides=new Path2D();
    for(const sign of [-1,1]){
      const a=Math.atan2(dy,dx)+sign*angle;
      guides.moveTo(focus[0]+small*Math.cos(a),focus[1]+small*Math.sin(a));
      guides.lineTo(inset[0]+large*Math.cos(a),inset[1]+large*Math.sin(a));
    }
    stroke(guides,paper,4);
    stroke(guides,ink,1.3,.75);
    field(...focus,1/zoom,false);
    field(...inset,insetScale,true);
    ctx.restore();
  };
})();
