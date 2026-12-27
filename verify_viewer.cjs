// Optional offline consistency check. Pass an experiment directory.
const fs=require('fs'),z=require('zlib')
const html=fs.readFileSync(process.argv[2]+'/inspect.html','utf8')
const src=html.split('<script>')[1].split('</script>')[0]
new Function(src)
const data=JSON.parse(src.split('const data=')[1].split(';')[0])
let count=0
for(const f of data.frames){
 const bytes=z.inflateSync(Buffer.from(f.depth,'base64'))
 const depth=new Uint16Array(bytes.buffer,bytes.byteOffset,f.w*f.h)
 for(let j=0;j<f.rows.length;j++){
  let r=f.rows[j],m=new Uint8Array(f.w*f.h)
  const runs=new Uint32Array(Uint8Array.from(Buffer.from(f.runs[j],'base64')).buffer)
  for(let i=0;i<runs.length;i+=2)m.fill(1,runs[i],runs[i+1])
  let [x,y,a,b]=r.xyxy,n=0,p=0
  for(let v=Math.floor(y);v<b;v++)for(let u=Math.floor(x);u<a;u++)
   if(depth[v*f.w+u]){p++;n+=m[v*f.w+u]}
  if(n!==r.points||p!==f.plain[j].points)throw Error(r.id)
  count++
 }
}
console.log(count,'validated')
