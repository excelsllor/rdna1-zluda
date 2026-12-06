const pack = 'C:\\Users\\doman\\.lmstudio\\extensions\\backends\\llama.cpp-win-x86_64-cuda-zluda-avx2-2.17.0';
process.env.PATH = pack + ';' + process.env.PATH;
process.env.ZLUDA_HIP_PATH = 'D:\\Ai_Progs\\rocm-sdk';
process.env.HIP_PATH = 'D:\\Ai_Progs\\rocm-sdk';
const b = require(pack + '\\liblmstudio_bindings_cuda.node');
try {
  const inst = new b.LMSCore();
  console.log('instance keys:', Object.keys(inst).join(', ') || '(none)');
  const proto = Object.getPrototypeOf(inst);
  console.log('proto methods:', Object.getOwnPropertyNames(proto).join(', '));
} catch (e) { console.log('ctor failed:', e.message); }
console.log('module keys:', Object.keys(b).join(', '));
