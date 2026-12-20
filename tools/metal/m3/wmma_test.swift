// wmma_test: simdgroup_matrix 8x8 GEMM (C = A@B) through the translator's air.simdgroup_matrix_8x8_*
// lowering (tools/metal/m3/air2amdgpu.cpp), whichever path it takes (AIR2AMDGPU_S8=1 fuses tiles of four
// multiplies into v_wmma; a lone multiply is the shuffle lowering).
// Sizes 8/32/256/1024; combos FP16->FP32, BF16->FP32, FP16->FP16. Every case is
// checked against a CPU reference (max error reported) and timed (TFLOP/s).
//
//   swiftc -O tools/metal/m3/wmma_test.swift -o Build/m3/wmma_test
//   RDNA4_NATIVE_MTL=1 RDNA4_AIR2AMDGPU=<pfad>/air2amdgpu RDNA4_TRANSLATE_CACHE=0 ./wmma_test
//   ./wmma_test --dump-src <dir>    # write the kernel sources (metal2air/air2amdgpu check)
//   ./wmma_test <combo>/<size> ...  # run only the given cases (e.g. f16-f32/1024)
//
// Output: "# wmma_test ..." header + one "CASE <combo>/<size> ok|fehler <detail>" per
// case + "PASS n/12"/"FAIL"; exit 0 iff every case passed. Tolerances (vs a Float
// reference over the SAME quantized bit patterns the GPU sees): rel 1e-3 of
// max(1,|C|) for the f32 accumulators (a wrong lane layout errs O(1)); rel 5e-2
// for the f16 accumulator (f16 accumulation noise over K=1024 is ~5e-3).
import Foundation
import Metal

let sizes = [8, 32, 256, 1024]
let combos = ["f16-f32", "bf16-f32", "f16-f16"]
let kPrefix = "#include <metal_stdlib>\nusing namespace metal;\n"

// ---------------------------------------------------------------- MSL kernel source
// One simdgroup per 8x8 output tile; M/N/K baked in; A (MxK) and B (KxN) row-major,
// C (MxN). The simdgroup forms are the ones verified in tools/metal/m3/tests/
// simdgroup-matrix-*.ll (load -> multiply_accumulate -> store).
func gemmSource(_ combo: String, _ n: Int, _ name: String) -> String {
    let at = combo == "bf16-f32" ? "bfloat" : "half"   // A/B element type
    let ct = combo == "f16-f16" ? "half" : "float"     // accumulator + C type
    return """
    kernel void \(name)(device const \(at) *A [[buffer(0)]],
                        device const \(at) *B [[buffer(1)]],
                        device \(ct) *C [[buffer(2)]],
                        uint t [[threadgroup_position_in_grid]]) {
        constexpr uint NT = \(n / 8)u;                 // tiles per C row (and K/8)
        const uint tr = t / NT, tc = t % NT;
        simdgroup_matrix<\(at), 8, 8> a, b;
        simdgroup_matrix<\(ct), 8, 8> c = simdgroup_matrix<\(ct), 8, 8>(0);   // explicit zero: a bare declaration is undefined (AIR phi undef; the card showed garbage in element 1)
        for (uint k = 0u; k < NT; k++) {
            simdgroup_load(a, A + tr * \(8 * n)u + k * 8u, \(n)u);
            simdgroup_load(b, B + k * \(8 * n)u + tc * 8u, \(n)u);
            simdgroup_multiply_accumulate(c, a, b, c);    // c = a*b + c
        }
        simdgroup_store(c, C + tr * \(8 * n)u + tc * 8u, \(n)u);
    }
    """
}

// ---------------------------------------------------------------- f16/bf16 bit math
// No Half/BFloat16 dependency: f16 and bf16 live as raw UInt16 bit patterns, which
// is exactly what the device buffers hold. f16ToF32/bf16->f32 (shift) are exact, so
// the CPU reference and the GPU consume the SAME values — input rounding cancels.
func f32ToF16(_ x: Float) -> UInt16 {
    let u = x.bitPattern
    let s = UInt16(truncatingIfNeeded: (u >> 16) & 0x8000)
    let e = Int(Int32(bitPattern: (u >> 23) & 0xFF) - 127 + 15)   // f16 exponent
    let m = u & 0x7F_FFFF
    if e >= 31 { return s | 0x7C00 }                               // overflow -> inf
    if e <= 0 {
        // f16 subnormal (or zero): H = rne(value * 2^24), value = V * 2^(E-150)
        let v = UInt64((u >> 23) == 0 ? m : (m | 0x80_0000))       // significand
        let shift = 14 - e                                         // >= 14 here
        let r = (v + (UInt64(1) << UInt64(shift - 1))) >> UInt64(shift)
        return s | UInt16(truncatingIfNeeded: r)
    }
    let mm = (m + 0x1FFF + ((m >> 13) & 1)) >> 13                  // RNE 23->10 bits
    if mm == 0x400 { return s | (UInt16(e + 1) << 10) }            // mantissa carry
    return s | (UInt16(e) << 10) | UInt16(mm)
}

func f16ToF32(_ h: UInt16) -> Float {
    let s = UInt32(h & 0x8000) << 16
    let e = Int(h >> 10) & 0x1F
    let m = UInt32(h & 0x3FF)
    if e == 0 {
        if m == 0 { return Float(bitPattern: s) }
        var t = 9
        while (m >> UInt32(t)) & 1 == 0 { t -= 1 }                 // top-bit position
        let f = s | (UInt32(103 + t) << 23) | ((m << UInt32(23 - t)) & 0x7F_FFFF)
        return Float(bitPattern: f)
    }
    if e == 31 { return Float(bitPattern: s | 0x7F80_0000 | (m << 13)) }
    return Float(bitPattern: s | (UInt32(e + 112) << 23) | (m << 13))
}

// ---------------------------------------------------------------- data generation
// Deterministic pseudo-random inputs in [-0.5, 0.5] (LCG), quantized per combo.
struct Inputs {
    var aF: [Float]                                    // quantized, for the reference
    var bF: [Float]
    var aBytes: [UInt8]                                // device buffer contents
    var bBytes: [UInt8]
}

func fillAB(_ n: Int, _ combo: String) -> Inputs {
    var s: UInt64 = 0x243F6A8885A308D3
    let cnt = n * n
    var aF = [Float](repeating: 0, count: cnt)
    var bF = [Float](repeating: 0, count: cnt)
    var aBits = [UInt16](repeating: 0, count: cnt)
    var bBits = [UInt16](repeating: 0, count: cnt)
    for i in 0..<cnt {
        s = s &* 6364136223846793005 &+ 1442695040888963407
        let x = Float(Double(s >> 11) / Double(1 << 53) - 0.5)
        s = s &* 6364136223846793005 &+ 1442695040888963407
        let y = Float(Double(s >> 11) / Double(1 << 53) - 0.5)
        if combo == "bf16-f32" {
            aBits[i] = UInt16(truncatingIfNeeded: (x.bitPattern &+ 0x7FFF &+ ((x.bitPattern >> 16) & 1)) >> 16)
            bBits[i] = UInt16(truncatingIfNeeded: (y.bitPattern &+ 0x7FFF &+ ((y.bitPattern >> 16) & 1)) >> 16)
            aF[i] = Float(bitPattern: UInt32(aBits[i]) << 16)
            bF[i] = Float(bitPattern: UInt32(bBits[i]) << 16)
        } else {
            aBits[i] = f32ToF16(x)
            bBits[i] = f32ToF16(y)
            aF[i] = f16ToF32(aBits[i])
            bF[i] = f16ToF32(bBits[i])
        }
    }
    var aBytes = [UInt8](); aBytes.reserveCapacity(cnt * 2)
    var bBytes = [UInt8](); bBytes.reserveCapacity(cnt * 2)
    for i in 0..<cnt {                                  // explicit little-endian
        aBytes.append(UInt8(truncatingIfNeeded: aBits[i] & 0xFF))
        aBytes.append(UInt8(truncatingIfNeeded: aBits[i] >> 8))
        bBytes.append(UInt8(truncatingIfNeeded: bBits[i] & 0xFF))
        bBytes.append(UInt8(truncatingIfNeeded: bBits[i] >> 8))
    }
    return Inputs(aF: aF, bF: bF, aBytes: aBytes, bBytes: bBytes)
}

// C = A@B in Float (cache-friendly loop order); ~1.07e9 FMA at 1024^3.
func reference(_ aF: [Float], _ bF: [Float], _ n: Int) -> [Float] {
    var c = [Float](repeating: 0, count: n * n)
    for i in 0..<n {
        for k in 0..<n {
            let av = aF[i * n + k]
            let bRow = k * n
            for j in 0..<n {
                c[i * n + j] += av * bF[bRow + j]
            }
        }
    }
    return c
}

// ---------------------------------------------------------------- case runner
func runCase(_ dev: MTLDevice, _ queue: MTLCommandQueue, _ combo: String, _ n: Int) -> Bool {
    let name = "\(combo)/\(n)"
    let inp = fillAB(n, combo)
    let src = kPrefix + gemmSource(combo, n, "k")
    guard let lib = try? dev.makeLibrary(source: src, options: nil),
          let fn = lib.makeFunction(name: "k"),
          let pso = try? dev.makeComputePipelineState(function: fn) else {
        print("CASE \(name) fehler compile/link failed")
        return false
    }
    func mkbuf<T>(_ arr: [T], shared: Bool) -> MTLBuffer {
        return arr.withUnsafeBytes {
            dev.makeBuffer(bytes: $0.baseAddress!, length: $0.count,
                           options: shared ? .storageModeShared : [])!
        }
    }
    let aBuf = mkbuf(inp.aBytes, shared: false)
    let bBuf = mkbuf(inp.bBytes, shared: false)
    let cBuf = mkbuf([UInt8](repeating: 0, count: n * n * (combo == "f16-f16" ? 2 : 4)),
                     shared: true)

    let grid = MTLSize(width: (n / 8) * (n / 8), height: 1, depth: 1)
    let tpg = MTLSize(width: pso.threadExecutionWidth, height: 1, depth: 1)
    func dispatch(_ enc: MTLComputeCommandEncoder) {
        enc.setComputePipelineState(pso)
        enc.setBuffer(aBuf, offset: 0, index: 0)
        enc.setBuffer(bBuf, offset: 0, index: 1)
        enc.setBuffer(cBuf, offset: 0, index: 2)
        enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tpg)
    }

    // correctness: one dispatch, compare against the Float reference
    let cb0 = queue.makeCommandBuffer()!
    let e0 = cb0.makeComputeCommandEncoder()!
    dispatch(e0)
    e0.endEncoding()
    cb0.commit()
    cb0.waitUntilCompleted()
    guard cb0.status == .completed else {
        print("CASE \(name) fehler dispatch \(cb0.status.rawValue)")
        return false
    }
    let ref = reference(inp.aF, inp.bF, n)
    var maxAbs: Float = 0
    var maxRel: Float = 0
    if combo == "f16-f16" {
        let c = cBuf.contents().bindMemory(to: UInt16.self, capacity: n * n)
        for i in 0..<(n * n) {
            let d = abs(f16ToF32(c[i]) - ref[i])
            maxAbs = max(maxAbs, d)
            maxRel = max(maxRel, d / max(1.0, abs(ref[i])))
        }
    } else {
        let c = cBuf.contents().bindMemory(to: Float.self, capacity: n * n)
        for i in 0..<(n * n) {
            let d = abs(c[i] - ref[i])
            maxAbs = max(maxAbs, d)
            maxRel = max(maxRel, d / max(1.0, abs(ref[i])))
        }
    }
    let tol: Float = combo == "f16-f16" ? 0.05 : 0.001
    guard maxRel <= tol else {
        print("CASE \(name) fehler maxabs=\(String(format: "%.2e", maxAbs))"
            + " maxrel=\(String(format: "%.2e", maxRel)) > \(tol)")
        return false
    }

    // throughput: one warmup, then `reps` dispatches in one command buffer
    let reps = max(8, min(1024, Int(2e9 / Double(2 * n * n * n))))
    let cbw = queue.makeCommandBuffer()!
    let ew = cbw.makeComputeCommandEncoder()!
    dispatch(ew)
    ew.endEncoding()
    cbw.commit()
    cbw.waitUntilCompleted()
    let t0 = ProcessInfo.processInfo.systemUptime
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    for _ in 0..<reps { dispatch(enc) }
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    let dt = ProcessInfo.processInfo.systemUptime - t0
    let tflops = Double(reps) * 2.0 * Double(n) * Double(n) * Double(n) / dt / 1e12
    print("CASE \(name) ok maxabs=\(String(format: "%.1e", maxAbs))"
        + " \(String(format: "%.1f", tflops)) TFLOP/s")
    return true
}

// ---------------------------------------------------------------- main
let args = Array(CommandLine.arguments.dropFirst())
if let di = args.firstIndex(of: "--dump-src") {
    let dir = di + 1 < args.count ? args[di + 1] : "."
    try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
    for combo in combos {
        var src = kPrefix
        for n in sizes { src += gemmSource(combo, n, "k\(n)") + "\n" }
        try? src.write(toFile: "\(dir)/wmma_\(combo).metal", atomically: true, encoding: .utf8)
    }
    print("dumped \(combos.count) kernel sources to \(dir)")
    exit(0)
}

let all = MTLCopyAllDevices()
guard let dev = all.first(where: { NSStringFromClass(type(of: $0)) == "RDNA4MTLDevice" }) else {
    print("CASE device fehler kein RDNA4MTLDevice (gefunden: \(all.count)"
        + " — RDNA4_NATIVE_MTL=1? Bundle installiert?)")
    exit(1)
}
guard let queue = dev.makeCommandQueue() else {
    print("CASE queue fehler makeCommandQueue")
    exit(1)
}
let tpath = ProcessInfo.processInfo.environment["RDNA4_AIR2AMDGPU"] ?? "(installed)"
print("# wmma_test RDNA4MTLDevice translator=\(tpath)")

var cases: [(String, Int)] = []
for combo in combos { for n in sizes { cases.append((combo, n)) } }
if !args.isEmpty {
    cases = cases.filter { combo, n in
        args.contains("\(combo)/\(n)") || args.contains(combo) || args.contains("\(n)")
    }
}

var failed = 0
for (combo, n) in cases {
    if !runCase(dev, queue, combo, n) { failed += 1 }
}
let total = cases.count
print(failed == 0 ? "PASS \(total)/\(total)" : "FAIL \(total - failed)/\(total)")
exit(failed == 0 ? 0 : 1)