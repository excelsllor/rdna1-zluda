// Drive LM Studio's own hardware survey through its NAPI bindings, to see whether ZLUDA makes the
// RX 5700 XT show up as a CUDA device — the same call the app makes right before it decides whether
// a runtime is compatible.
const pack = 'C:\\Users\\doman\\.lmstudio\\extensions\\backends\\llama.cpp-win-x86_64-cuda-zluda-avx2-2.17.0';
process.env.PATH = pack + ';' + process.env.PATH;
process.env.ZLUDA_HIP_PATH = 'D:\\Ai_Progs\\rocm-sdk';
process.env.HIP_PATH = 'D:\\Ai_Progs\\rocm-sdk';

const bindings = require(pack + '\\liblmstudio_bindings_cuda.node');
const core = bindings.LMSCore;
console.log('LMSCore type:', typeof core);
if (core && typeof core === 'object') {
  console.log('members:', Object.keys(core).join(', '));
  for (const k of Object.keys(core)) {
    const t = typeof core[k];
    if (t === 'function') console.log('  fn ' + k + ' (arity ' + core[k].length + ')');
  }
} else if (typeof core === 'function') {
  console.log('LMSCore is a constructor; prototype methods:', Object.getOwnPropertyNames(core.prototype || {}).join(', '));
}
