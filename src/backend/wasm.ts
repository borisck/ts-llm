/**
 * Phase 10 stub: a WASM (or later WebGPU) backend with the same `gemv`
 * signature as `MathBackend`. Bodies throw until a real port lands.
 */

import type { MathBackend } from "../math/backend.ts";

function notImplemented(name: string): never {
  throw new Error(`wasm backend: ${name} is not implemented`);
}

export const wasmBackend: MathBackend = {
  gemv(_A, _rows, _cols, _x, _y) {
    notImplemented("gemv");
  },
  rmsNorm(_x, _weight, _eps, _out) {
    notImplemented("rmsNorm");
  },
  siluInPlace(_x) {
    notImplemented("siluInPlace");
  },
  softmaxInPlace(_x) {
    notImplemented("softmaxInPlace");
  },
  ropeNeoX(_qOrK, _nHeads, _headDim, _pos, _theta) {
    notImplemented("ropeNeoX");
  },
};
