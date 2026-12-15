// WASM loader -- loads the LightGBM WASM module (singleton, lazy init)

let wasmModule = null
let loading = null

async function loadLGB(options = {}) {
  if (wasmModule) return wasmModule
  if (loading) return loading

  loading = (async () => {
    const createLightGBM = require('../wasm/lightgbm.js')
    const { wasmModule: compiled, ...rest } = options
    let instantiateFailed = null
    if (compiled) {
      // Instantiate a precompiled WebAssembly.Module instead of the embedded bytes
      instantiateFailed = new Promise((resolve, reject) => {
        rest.instantiateWasm = (imports, receiveInstance) => {
          WebAssembly.instantiate(compiled, imports)
            .then((instance) => receiveInstance(instance, compiled))
            .catch(reject)
          return {}
        }
      })
    }
    // Emscripten never settles its promise when instantiateWasm fails, so race it
    const created = createLightGBM(rest)
    wasmModule = await (instantiateFailed ? Promise.race([created, instantiateFailed]) : created)
    return wasmModule
  })().catch((err) => {
    // Let a later call retry instead of returning the same rejection forever
    loading = null
    throw err
  })

  return loading
}

function getWasm() {
  if (!wasmModule) throw new Error('WASM not loaded -- call loadLGB() first')
  return wasmModule
}

module.exports = { loadLGB, getWasm }
