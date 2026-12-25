import {createHash} from 'node:crypto'
import {mkdir,writeFile} from 'node:fs/promises'
await mkdir('model',{recursive:true})
for(const [path,file,sha] of [
 ['tokenizer.json','t.json','da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0'],
 ['onnx/model_quantized.onnx','m.onnx','afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1']
]){
 const res=await fetch('https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/'+path)
 const data=Buffer.from(await res.arrayBuffer())
 if(!res.ok||createHash('sha256').update(data).digest('hex')!==sha)throw Error('Model verification failed: '+path)
 await writeFile('model/'+file,data)
}

import {copyFile} from 'node:fs/promises'
await mkdir('public',{recursive:true})
for(const name of ['index.html','data.json'])await copyFile(name,'public/'+name)
