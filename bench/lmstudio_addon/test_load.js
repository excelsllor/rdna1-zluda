// Load LM Studio's CUDA NAPI bindings outside the app to get the real loader error.
const pack = 'C:\\Users\\doman\\.lmstudio\\extensions\\backends\\llama.cpp-win-x86_64-cuda-zluda-avx2-2.17.0';
process.env.PATH = pack + ';' + process.env.PATH;
process.env.ZLUDA_HIP_PATH = 'D:\\Ai_Progs\\rocm-sdk';
process.env.HIP_PATH = 'D:\\Ai_Progs\\rocm-sdk';

for (const file of ['liblmstudio_bindings_cuda.node', 'llm_engine_cuda.node']) {
  const p = pack + '\\' + file;
  try {
    const m = require(p);
    const keys = Object.keys(m || {});
    console.log(file + ': LOADED OK, exports = [' + keys.slice(0, 15).join(', ') + ']');
  } catch (e) {
    console.log(file + ': LOAD FAILED: ' + (e && e.message));
    if (e && e.code) console.log('  code: ' + e.code);
    if (e && e.stack) console.log('  stack: ' + String(e.stack).split('\n').slice(0, 4).join(' | '));
  }
}
