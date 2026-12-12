const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const path=require("node:path");
const html=fs.readFileSync(path.join(__dirname,"../dist/ShiftSight-Demo.html"),"utf8");
const nodes=new Map();
const make=()=>({children:[],events:{},attrs:{},append(...x){this.children.push(...x)}, addEventListener(k,f){this.events[k]=f},setAttribute(k,v){this.attrs[k]=v}});
const document={getElementById(id){if(!nodes.has(id))nodes.set(id,make()); return nodes.get(id)},
  createElement:make,createTextNode:text=>text};
const context={module:{exports:{}},atob,document};
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],context);
const {DATA,score}=context.module.exports;
const get=id=>document.getElementById(id);
assert.equal(get("metrics").children.length,4);
get("gallery").children.forEach((button,i)=>{
  const specimen=DATA.gallery[i];
  assert.ok(Math.abs(specimen.score-score(specimen))<1e-10);
  button.events.click();
  assert.equal(button.attrs["aria-pressed"],"true");
  assert.equal(get("score").textContent,score(specimen).toFixed(3));
});
get("cut").value="1"; get("cut").events.input();
assert.equal(get("decision").textContent,"Not flagged");
get("cut").value="0"; get("cut").events.input();
assert.equal(get("decision").textContent,"Flag for inspection");
assert.equal(get("errors").textContent,undefined);
console.log("PASS: Python–JavaScript parity, gallery selection and threshold slider");
