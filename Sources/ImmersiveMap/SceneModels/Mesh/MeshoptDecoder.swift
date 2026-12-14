// Copyright (c) 2025-2026 Endure / ImmersiveMap.
// SPDX-License-Identifier: MIT
//
// Pure-Swift, zero-C-dependency port of meshoptimizer's `EXT_meshopt_compression`
// decoder (`vertexcodec.cpp`, `indexcodec.cpp`, `vertexfilter.cpp`, MIT license,
// Copyright (c) 2016-2025 Arseny Kapoulkine), ported 1:1 from
// `ImmersiveMapCore/crates/map-render/src/scene_models/meshopt.rs`.
//
// Supports all three glTF `EXT_meshopt_compression` modes (`ATTRIBUTES`,
// `TRIANGLES`, `INDICES`, codec versions v0 and v1) and all filters
// (`NONE`, `OCTAHEDRAL` 4/8, `QUATERNION` 8, `EXPONENTIAL`, `COLOR` 4/8).

import Foundation

enum MeshoptDecodeError: Error, Equatable, CustomStringConvertible {
    case invalidInput(String)

    var description: String {
        switch self {
        case .invalidInput(let message):
            return message
        }
    }
}

enum MeshoptDecoder {
    private static let vertexHeader: UInt8 = 0xa0
    private static let decodeVertexVersion: UInt8 = 1
    private static let vertexBlockSizeBytes = 8192
    private static let vertexBlockMaxSize = 256
    private static let byteGroupSize = 16
    private static let byteGroupDecodeLimit = 24
    private static let tailMinSizeV0 = 32
    private static let tailMinSizeV1 = 24

    private static let bitsV0: [UInt8] = [0, 2, 4, 8]
    private static let bitsV1: [UInt8] = [0, 1, 2, 4, 8]

    private static let indexHeader: UInt8 = 0xe0
    private static let sequenceHeader: UInt8 = 0xd0
    private static let decodeIndexVersion: UInt8 = 1

    /// Decodes one `EXT_meshopt_compression` glTF bufferView payload into `count * byteStride` bytes.
    static func decodeGLTFBuffer(
        count: Int,
        byteStride: Int,
        encoded: Data,
        mode: String,
        filter: String?
    ) throws -> Data {
        guard count >= 0, byteStride >= 0 else {
            throw MeshoptDecodeError.invalidInput("meshopt negative count or byteStride")
        }
        let (totalBytes, overflow) = count.multipliedReportingOverflow(by: byteStride)
        guard !overflow else {
            throw MeshoptDecodeError.invalidInput("meshopt buffer size overflow")
        }

        var output = [UInt8](repeating: 0, count: totalBytes)
        let encodedBytes = [UInt8](encoded)

        switch mode {
        case "ATTRIBUTES":
            try decodeVertexBuffer(
                destination: &output,
                vertexCount: count,
                vertexSize: byteStride,
                encoded: encodedBytes
            )
            switch filter ?? "NONE" {
            case "NONE":
                break
            case "OCTAHEDRAL":
                try decodeFilterOct(buffer: &output, count: count, stride: byteStride)
            case "QUATERNION":
                try decodeFilterQuat(buffer: &output, count: count, stride: byteStride)
            case "EXPONENTIAL":
                try decodeFilterExp(buffer: &output, count: count, stride: byteStride)
            case "COLOR":
                try decodeFilterColor(buffer: &output, count: count, stride: byteStride)
            case let other:
                throw MeshoptDecodeError.invalidInput("unsupported EXT_meshopt_compression filter '\(other)'")
            }
        case "TRIANGLES":
            try decodeIndexBuffer(
                destination: &output,
                indexCount: count,
                indexSize: byteStride,
                encoded: encodedBytes
            )
        case "INDICES":
            try decodeIndexSequence(
                destination: &output,
                indexCount: count,
                indexSize: byteStride,
                encoded: encodedBytes
            )
        default:
            throw MeshoptDecodeError.invalidInput("unsupported EXT_meshopt_compression mode '\(mode)'")
        }

        return Data(output)
    }

    // MARK: - Vertex Buffer Decoder (ATTRIBUTES)

    @inline(__always)
    private static func getVertexBlockSize(_ vertexSize: Int) -> Int {
        let result = (vertexBlockSizeBytes / vertexSize) & ~(byteGroupSize - 1)
        return min(result, vertexBlockMaxSize)
    }

    @inline(__always)
    private static func unzigzagU8(_ v: UInt8) -> UInt8 {
        ((0 as UInt8) &- (v & 1)) ^ (v >> 1)
    }

    @inline(__always)
    private static func unzigzagU16(_ v: UInt16) -> UInt16 {
        ((0 as UInt16) &- (v & 1)) ^ (v >> 1)
    }

    @inline(__always)
    private static func reverseBits(_ x: UInt8) -> UInt8 {
        var b = x
        b = ((b & 0xf0) >> 4) | ((b & 0x0f) << 4)
        b = ((b & 0xcc) >> 2) | ((b & 0x33) << 2)
        b = ((b & 0xaa) >> 1) | ((b & 0x55) << 1)
        return b
    }

    @inline(__always)
    private static func rotateLeft32(_ v: UInt32, by rot: UInt32) -> UInt32 {
        let r = rot & 31
        return r == 0 ? v : ((v << r) | (v >> (32 - r)))
    }

    @inline(__always)
    private static func readU16LE(_ data: [UInt8], _ offset: Int) -> UInt16 {
        UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
    }

    @inline(__always)
    private static func readU32LE(_ data: [UInt8], _ offset: Int) -> UInt32 {
        UInt32(data[offset])
            | (UInt32(data[offset + 1]) << 8)
            | (UInt32(data[offset + 2]) << 16)
            | (UInt32(data[offset + 3]) << 24)
    }

    @inline(__always)
    private static func writeU16LE(_ dst: inout [UInt8], _ offset: Int, _ value: UInt16) {
        dst[offset] = UInt8(truncatingIfNeeded: value)
        dst[offset + 1] = UInt8(truncatingIfNeeded: value >> 8)
    }

    @inline(__always)
    private static func writeU32LE(_ dst: inout [UInt8], _ offset: Int, _ value: UInt32) {
        dst[offset] = UInt8(truncatingIfNeeded: value)
        dst[offset + 1] = UInt8(truncatingIfNeeded: value >> 8)
        dst[offset + 2] = UInt8(truncatingIfNeeded: value >> 16)
        dst[offset + 3] = UInt8(truncatingIfNeeded: value >> 24)
    }

    private static func decodeBytesGroup(
        data: [UInt8],
        pos initialPos: Int,
        out: inout [UInt8],
        outOffset: Int,
        bits: UInt8
    ) throws -> Int {
        var pos = initialPos
        switch bits {
        case 0:
            for k in 0 ..< byteGroupSize {
                out[outOffset + k] = 0
            }
            return pos
        case 1:
            var varPos = pos + 2
            var outIdx = outOffset
            for _ in 0 ..< 2 {
                var byte = reverseBits(data[pos])
                pos += 1
                for _ in 0 ..< 8 {
                    let enc = byte >> 7
                    byte <<= 1
                    if enc == 1 {
                        guard varPos < data.count else {
                            throw MeshoptDecodeError.invalidInput("meshopt vertex stream truncated in 1-bit group")
                        }
                        out[outIdx] = data[varPos]
                        varPos += 1
                    } else {
                        out[outIdx] = 0
                    }
                    outIdx += 1
                }
            }
            return varPos
        case 2:
            var varPos = pos + 4
            var outIdx = outOffset
            for _ in 0 ..< 4 {
                var byte = data[pos]
                pos += 1
                for _ in 0 ..< 4 {
                    let enc = byte >> 6
                    byte <<= 2
                    if enc == 3 {
                        guard varPos < data.count else {
                            throw MeshoptDecodeError.invalidInput("meshopt vertex stream truncated in 2-bit group")
                        }
                        out[outIdx] = data[varPos]
                        varPos += 1
                    } else {
                        out[outIdx] = enc
                    }
                    outIdx += 1
                }
            }
            return varPos
        case 4:
            var varPos = pos + 8
            var outIdx = outOffset
            for _ in 0 ..< 8 {
                var byte = data[pos]
                pos += 1
                for _ in 0 ..< 2 {
                    let enc = byte >> 4
                    byte <<= 4
                    if enc == 15 {
                        guard varPos < data.count else {
                            throw MeshoptDecodeError.invalidInput("meshopt vertex stream truncated in 4-bit group")
                        }
                        out[outIdx] = data[varPos]
                        varPos += 1
                    } else {
                        out[outIdx] = enc
                    }
                    outIdx += 1
                }
            }
            return varPos
        case 8:
            guard pos + byteGroupSize <= data.count else {
                throw MeshoptDecodeError.invalidInput("meshopt vertex stream truncated in 8-bit group")
            }
            for k in 0 ..< byteGroupSize {
                out[outOffset + k] = data[pos + k]
            }
            return pos + byteGroupSize
        default:
            throw MeshoptDecodeError.invalidInput("meshopt unexpected bit width \(bits)")
        }
    }

    private static func decodeBytes(
        data: [UInt8],
        pos initialPos: Int,
        out: inout [UInt8],
        bufferSize: Int,
        bits: ArraySlice<UInt8>
    ) throws -> Int {
        var pos = initialPos
        let groups = bufferSize / byteGroupSize
        let headerSize = (groups + 3) / 4
        guard data.count - pos >= headerSize else {
            throw MeshoptDecodeError.invalidInput("meshopt vertex stream truncated before group headers")
        }
        let headerStart = pos
        pos += headerSize

        let bitsBase = bits.startIndex
        var i = 0
        while i < bufferSize {
            guard data.count - pos >= byteGroupDecodeLimit else {
                throw MeshoptDecodeError.invalidInput("meshopt vertex stream truncated inside byte group")
            }
            let headerOffset = i / byteGroupSize
            let bitsk = Int((data[headerStart + headerOffset / 4] >> ((headerOffset % 4) * 2)) & 3)
            pos = try decodeBytesGroup(
                data: data,
                pos: pos,
                out: &out,
                outOffset: i,
                bits: bits[bitsBase + bitsk]
            )
            i += byteGroupSize
        }
        return pos
    }

    private static func decodeVertexBlock(
        data: [UInt8],
        pos initialPos: Int,
        vertexData: inout [UInt8],
        dstStart: Int,
        vertexCount: Int,
        vertexSize: Int,
        lastVertex: inout [UInt8],
        channels: ArraySlice<UInt8>?,
        version: UInt8
    ) throws -> Int {
        var pos = initialPos
        let vertexCountAligned = (vertexCount + byteGroupSize - 1) & ~(byteGroupSize - 1)
        let controlSize = version == 0 ? 0 : vertexSize / 4
        guard data.count - pos >= controlSize else {
            throw MeshoptDecodeError.invalidInput("meshopt vertex block truncated before control bytes")
        }
        let controlStart = pos
        pos += controlSize

        var stream0 = [UInt8](repeating: 0, count: vertexBlockMaxSize)
        var stream1 = [UInt8](repeating: 0, count: vertexBlockMaxSize)
        var stream2 = [UInt8](repeating: 0, count: vertexBlockMaxSize)
        var stream3 = [UInt8](repeating: 0, count: vertexBlockMaxSize)

        var k = 0
        while k < vertexSize {
            let ctrlByte: UInt8 = version == 0 ? 0 : data[controlStart + k / 4]

            @inline(__always)
            func decodeOneStream(_ j: Int, _ stream: inout [UInt8]) throws {
                let ctrl = (ctrlByte >> (j * 2)) & 3
                switch ctrl {
                case 3:
                    guard data.count - pos >= vertexCount else {
                        throw MeshoptDecodeError.invalidInput("meshopt vertex block truncated in literal stream")
                    }
                    for i in 0 ..< vertexCount {
                        stream[i] = data[pos + i]
                    }
                    pos += vertexCount
                case 2:
                    for i in 0 ..< vertexCount {
                        stream[i] = 0
                    }
                default:
                    let bitsSlice: ArraySlice<UInt8>
                    if version == 0 {
                        bitsSlice = bitsV0[0 ..< 4]
                    } else {
                        let c = Int(ctrl)
                        bitsSlice = bitsV1[c ..< (c + 4)]
                    }
                    pos = try decodeBytes(
                        data: data,
                        pos: pos,
                        out: &stream,
                        bufferSize: vertexCountAligned,
                        bits: bitsSlice
                    )
                }
            }

            try decodeOneStream(0, &stream0)
            try decodeOneStream(1, &stream1)
            try decodeOneStream(2, &stream2)
            try decodeOneStream(3, &stream3)

            let channel: UInt8
            if let channels {
                channel = channels[channels.startIndex + k / 4]
            } else {
                channel = 0
            }

            switch channel & 3 {
            case 0:
                // 4x u8 additive zigzag deltas
                for lane in 0 ..< 4 {
                    var p = lastVertex[k + lane]
                    var vOff = dstStart + k + lane
                    for i in 0 ..< vertexCount {
                        let sVal: UInt8
                        switch lane {
                        case 0: sVal = stream0[i]
                        case 1: sVal = stream1[i]
                        case 2: sVal = stream2[i]
                        default: sVal = stream3[i]
                        }
                        let v = unzigzagU8(sVal) &+ p
                        vertexData[vOff] = v
                        p = v
                        vOff += vertexSize
                    }
                }
            case 1:
                // 2x u16 additive zigzag deltas
                for pair in 0 ..< 2 {
                    let lane = pair * 2
                    var p = readU16LE(lastVertex, k + lane)
                    var vOff = dstStart + k + lane
                    for i in 0 ..< vertexCount {
                        let lo: UInt8 = pair == 0 ? stream0[i] : stream2[i]
                        let hi: UInt8 = pair == 0 ? stream1[i] : stream3[i]
                        let raw = UInt16(lo) | (UInt16(hi) << 8)
                        let v = unzigzagU16(raw) &+ p
                        writeU16LE(&vertexData, vOff, v)
                        p = v
                        vOff += vertexSize
                    }
                }
            case 2:
                // 1x u32 rotated XOR delta
                let rot = (32 &- UInt32(channel >> 4)) & 31
                var p = readU32LE(lastVertex, k)
                var vOff = dstStart + k
                for i in 0 ..< vertexCount {
                    let raw = UInt32(stream0[i])
                        | (UInt32(stream1[i]) << 8)
                        | (UInt32(stream2[i]) << 16)
                        | (UInt32(stream3[i]) << 24)
                    let v = rotateLeft32(raw, by: rot) ^ p
                    writeU32LE(&vertexData, vOff, v)
                    p = v
                    vOff += vertexSize
                }
            default:
                throw MeshoptDecodeError.invalidInput("meshopt invalid vertex channel type \(channel & 3)")
            }

            k += 4
        }

        let lastStart = dstStart + vertexSize * (vertexCount - 1)
        for i in 0 ..< vertexSize {
            lastVertex[i] = vertexData[lastStart + i]
        }

        return pos
    }

    static func decodeVertexBuffer(
        destination: inout [UInt8],
        vertexCount: Int,
        vertexSize: Int,
        encoded: [UInt8]
    ) throws {
        guard vertexSize > 0, vertexSize <= 256, vertexSize % 4 == 0 else {
            throw MeshoptDecodeError.invalidInput(
                "meshopt invalid vertex byteStride \(vertexSize) (must be multiple of 4 in 4...256)"
            )
        }
        guard destination.count == vertexCount * vertexSize else {
            throw MeshoptDecodeError.invalidInput("meshopt vertex destination length mismatch")
        }
        guard !encoded.isEmpty else {
            throw MeshoptDecodeError.invalidInput("meshopt vertex buffer is empty")
        }

        let header = encoded[0]
        guard (header & 0xf0) == vertexHeader else {
            throw MeshoptDecodeError.invalidInput(String(format: "meshopt invalid vertex header 0x%02x", header))
        }
        let version = header & 0x0f
        guard version <= decodeVertexVersion else {
            throw MeshoptDecodeError.invalidInput("meshopt unsupported vertex codec version \(version)")
        }

        let tailSize = vertexSize + (version == 0 ? 0 : vertexSize / 4)
        let tailSizeMin = version == 0 ? tailMinSizeV0 : tailMinSizeV1
        let tailSizePad = max(tailSize, tailSizeMin)
        guard encoded.count - 1 >= tailSizePad else {
            throw MeshoptDecodeError.invalidInput("meshopt vertex buffer shorter than tail")
        }

        let tailStart = encoded.count - tailSize
        var lastVertex = [UInt8](repeating: 0, count: 256)
        for i in 0 ..< vertexSize {
            lastVertex[i] = encoded[tailStart + i]
        }
        let channels: ArraySlice<UInt8>? = version == 0 ? nil : encoded[(tailStart + vertexSize) ..< encoded.count]

        let blockCapacity = getVertexBlockSize(vertexSize)
        var pos = 1
        var vertexOffset = 0

        while vertexOffset < vertexCount {
            let blockSize = min(vertexCount - vertexOffset, blockCapacity)
            let dstStart = vertexOffset * vertexSize
            pos = try decodeVertexBlock(
                data: encoded,
                pos: pos,
                vertexData: &destination,
                dstStart: dstStart,
                vertexCount: blockSize,
                vertexSize: vertexSize,
                lastVertex: &lastVertex,
                channels: channels,
                version: version
            )
            vertexOffset += blockSize
        }

        let remaining = encoded.count >= pos ? (encoded.count - pos) : -1
        guard remaining == tailSizePad else {
            throw MeshoptDecodeError.invalidInput(
                "meshopt vertex buffer trailing bytes mismatch (remaining=\(remaining), expected=\(tailSizePad))"
            )
        }
    }

    // MARK: - Index Buffer (TRIANGLES) & Index Sequence (INDICES)

    @inline(__always)
    private static func decodeVByte(_ data: [UInt8], _ pos: inout Int) throws -> UInt32 {
        guard pos < data.count else {
            throw MeshoptDecodeError.invalidInput("meshopt vbyte truncated")
        }
        let lead = data[pos]
        pos += 1
        if lead < 128 {
            return UInt32(lead)
        }
        var result = UInt32(lead & 127)
        var shift: UInt32 = 7
        for _ in 0 ..< 4 {
            guard pos < data.count else {
                throw MeshoptDecodeError.invalidInput("meshopt vbyte continuation truncated")
            }
            let group = data[pos]
            pos += 1
            result |= UInt32(group & 127) << shift
            shift += 7
            if group < 128 {
                break
            }
        }
        return result
    }

    @inline(__always)
    private static func decodeIndexDelta(_ data: [UInt8], _ pos: inout Int, last: UInt32) throws -> UInt32 {
        let v = try decodeVByte(data, &pos)
        let d = (v >> 1) ^ ((0 as UInt32) &- (v & 1))
        return last &+ d
    }

    @inline(__always)
    private static func pushEdgeFifo(
        _ fifo: inout [(UInt32, UInt32)],
        _ a: UInt32,
        _ b: UInt32,
        _ offset: inout Int
    ) {
        fifo[offset] = (a, b)
        offset = (offset + 1) & 15
    }

    @inline(__always)
    private static func pushVertexFifo(
        _ fifo: inout [UInt32],
        _ v: UInt32,
        _ offset: inout Int,
        _ cond: Bool
    ) {
        fifo[offset] = v
        if cond {
            offset = (offset + 1) & 15
        }
    }

    @inline(__always)
    private static func writeIndex(_ dst: inout [UInt8], idxPos: Int, indexSize: Int, value: UInt32) {
        let off = idxPos * indexSize
        if indexSize == 2 {
            writeU16LE(&dst, off, UInt16(truncatingIfNeeded: value))
        } else {
            writeU32LE(&dst, off, value)
        }
    }

    static func decodeIndexBuffer(
        destination: inout [UInt8],
        indexCount: Int,
        indexSize: Int,
        encoded: [UInt8]
    ) throws {
        guard indexCount % 3 == 0 else {
            throw MeshoptDecodeError.invalidInput("meshopt TRIANGLES count \(indexCount) is not a multiple of 3")
        }
        guard indexSize == 2 || indexSize == 4 else {
            throw MeshoptDecodeError.invalidInput("meshopt TRIANGLES byteStride \(indexSize) must be 2 or 4")
        }
        guard destination.count == indexCount * indexSize else {
            throw MeshoptDecodeError.invalidInput("meshopt TRIANGLES destination length mismatch")
        }
        let triCount = indexCount / 3
        guard encoded.count >= 1 + triCount + 16 else {
            throw MeshoptDecodeError.invalidInput("meshopt TRIANGLES buffer shorter than minimum framing")
        }
        let header = encoded[0]
        guard (header & 0xf0) == indexHeader else {
            throw MeshoptDecodeError.invalidInput(String(format: "meshopt invalid TRIANGLES header 0x%02x", header))
        }
        let version = header & 0x0f
        guard version <= decodeIndexVersion else {
            throw MeshoptDecodeError.invalidInput("meshopt unsupported TRIANGLES codec version \(version)")
        }

        var edgeFifo = [(UInt32, UInt32)](repeating: (UInt32.max, UInt32.max), count: 16)
        var vertexFifo = [UInt32](repeating: UInt32.max, count: 16)
        var edgeOffset = 0
        var vertexOffset = 0
        var next: UInt32 = 0
        var last: UInt32 = 0
        let fecmax: UInt8 = version >= 1 ? 13 : 15

        let codeStart = 1
        let codeEnd = codeStart + triCount
        var dataPos = codeEnd
        let dataSafeEnd = encoded.count - 16

        for triIdx in 0 ..< triCount {
            let codetri = encoded[codeStart + triIdx]
            let a: UInt32
            let b: UInt32
            let c: UInt32

            if codetri < 0xf0 {
                let fe = Int(codetri >> 4)
                let edge = edgeFifo[(edgeOffset &- (1 + fe)) & 15]
                a = edge.0
                b = edge.1
                let fec = codetri & 15
                if fec < fecmax {
                    let cf = vertexFifo[(vertexOffset &- (1 + Int(fec))) & 15]
                    let fec0 = fec == 0
                    let cVal = fec0 ? next : cf
                    if fec0 {
                        next = next &+ 1
                    }
                    pushVertexFifo(&vertexFifo, cVal, &vertexOffset, fec0)
                    c = cVal
                } else {
                    guard dataPos <= dataSafeEnd else {
                        throw MeshoptDecodeError.invalidInput("meshopt TRIANGLES data overflow")
                    }
                    let cVal: UInt32
                    if fec != 15 {
                        cVal = last &+ UInt32(bitPattern: Int32(fec) * 2 - 27)
                    } else {
                        cVal = try decodeIndexDelta(encoded, &dataPos, last: last)
                    }
                    last = cVal
                    pushVertexFifo(&vertexFifo, cVal, &vertexOffset, true)
                    c = cVal
                }
                pushEdgeFifo(&edgeFifo, c, b, &edgeOffset)
                pushEdgeFifo(&edgeFifo, a, c, &edgeOffset)
            } else if codetri < 0xfe {
                let codeaux = encoded[dataSafeEnd + Int(codetri & 15)]
                let feb = Int(codeaux >> 4)
                let fec = Int(codeaux & 15)

                a = next
                next = next &+ 1

                let feb0 = feb == 0
                if feb0 {
                    b = next
                    next = next &+ 1
                } else {
                    b = vertexFifo[(vertexOffset &- feb) & 15]
                }

                let fec0 = fec == 0
                if fec0 {
                    c = next
                    next = next &+ 1
                } else {
                    c = vertexFifo[(vertexOffset &- fec) & 15]
                }

                pushVertexFifo(&vertexFifo, a, &vertexOffset, true)
                pushVertexFifo(&vertexFifo, b, &vertexOffset, feb0)
                pushVertexFifo(&vertexFifo, c, &vertexOffset, fec0)

                pushEdgeFifo(&edgeFifo, b, a, &edgeOffset)
                pushEdgeFifo(&edgeFifo, c, b, &edgeOffset)
                pushEdgeFifo(&edgeFifo, a, c, &edgeOffset)
            } else {
                guard dataPos <= dataSafeEnd else {
                    throw MeshoptDecodeError.invalidInput("meshopt TRIANGLES slow-path data overflow")
                }
                let codeaux = encoded[dataPos]
                dataPos += 1

                let fea = codetri == 0xfe ? 0 : 15
                let feb = Int(codeaux >> 4)
                let fec = Int(codeaux & 15)

                if codeaux == 0 {
                    next = 0
                }

                var av: UInt32
                if fea == 0 {
                    av = next
                    next = next &+ 1
                } else {
                    av = 0
                }
                var bv: UInt32
                if feb == 0 {
                    bv = next
                    next = next &+ 1
                } else {
                    bv = vertexFifo[(vertexOffset &- feb) & 15]
                }
                var cv: UInt32
                if fec == 0 {
                    cv = next
                    next = next &+ 1
                } else {
                    cv = vertexFifo[(vertexOffset &- fec) & 15]
                }

                if fea == 15 {
                    av = try decodeIndexDelta(encoded, &dataPos, last: last)
                    last = av
                }
                if feb == 15 {
                    bv = try decodeIndexDelta(encoded, &dataPos, last: last)
                    last = bv
                }
                if fec == 15 {
                    cv = try decodeIndexDelta(encoded, &dataPos, last: last)
                    last = cv
                }

                pushVertexFifo(&vertexFifo, av, &vertexOffset, true)
                pushVertexFifo(&vertexFifo, bv, &vertexOffset, feb == 0 || feb == 15)
                pushVertexFifo(&vertexFifo, cv, &vertexOffset, fec == 0 || fec == 15)

                pushEdgeFifo(&edgeFifo, bv, av, &edgeOffset)
                pushEdgeFifo(&edgeFifo, cv, bv, &edgeOffset)
                pushEdgeFifo(&edgeFifo, av, cv, &edgeOffset)

                a = av
                b = bv
                c = cv
            }

            let outBase = triIdx * 3
            writeIndex(&destination, idxPos: outBase, indexSize: indexSize, value: a)
            writeIndex(&destination, idxPos: outBase + 1, indexSize: indexSize, value: b)
            writeIndex(&destination, idxPos: outBase + 2, indexSize: indexSize, value: c)
        }

        guard dataPos == dataSafeEnd else {
            throw MeshoptDecodeError.invalidInput(
                "meshopt TRIANGLES trailing data mismatch (pos=\(dataPos), expected=\(dataSafeEnd))"
            )
        }
    }

    static func decodeIndexSequence(
        destination: inout [UInt8],
        indexCount: Int,
        indexSize: Int,
        encoded: [UInt8]
    ) throws {
        guard indexSize == 2 || indexSize == 4 else {
            throw MeshoptDecodeError.invalidInput("meshopt INDICES byteStride \(indexSize) must be 2 or 4")
        }
        guard destination.count == indexCount * indexSize else {
            throw MeshoptDecodeError.invalidInput("meshopt INDICES destination length mismatch")
        }
        guard encoded.count >= 1 + indexCount + 4 else {
            throw MeshoptDecodeError.invalidInput("meshopt INDICES buffer shorter than minimum framing")
        }
        let header = encoded[0]
        guard (header & 0xf0) == sequenceHeader else {
            throw MeshoptDecodeError.invalidInput(String(format: "meshopt invalid INDICES header 0x%02x", header))
        }
        let version = header & 0x0f
        guard version <= decodeIndexVersion else {
            throw MeshoptDecodeError.invalidInput("meshopt unsupported INDICES codec version \(version)")
        }

        var pos = 1
        let dataSafeEnd = encoded.count - 4
        var last0: UInt32 = 0
        var last1: UInt32 = 0

        for i in 0 ..< indexCount {
            guard pos < dataSafeEnd else {
                throw MeshoptDecodeError.invalidInput("meshopt INDICES data overflow")
            }
            var v = try decodeVByte(encoded, &pos)
            let current = v & 1
            v >>= 1
            let d = (v >> 1) ^ ((0 as UInt32) &- (v & 1))
            let index: UInt32
            if current == 0 {
                index = last0 &+ d
                last0 = index
            } else {
                index = last1 &+ d
                last1 = index
            }
            writeIndex(&destination, idxPos: i, indexSize: indexSize, value: index)
        }

        guard pos == dataSafeEnd else {
            throw MeshoptDecodeError.invalidInput(
                "meshopt INDICES trailing data mismatch (pos=\(pos), expected=\(dataSafeEnd))"
            )
        }
    }

    // MARK: - Attribute Filters (OCTAHEDRAL, QUATERNION, EXPONENTIAL, COLOR)

    static func decodeFilterOct(buffer: inout [UInt8], count: Int, stride: Int) throws {
        switch stride {
        case 4:
            let maxVal: Float = 127.0
            for i in 0 ..< count {
                let off = i * 4
                var x = Float(Int8(bitPattern: buffer[off]))
                var y = Float(Int8(bitPattern: buffer[off + 1]))
                let z = Float(Int8(bitPattern: buffer[off + 2])) - abs(x) - abs(y)
                let t: Float = z >= 0.0 ? 0.0 : z
                x += x >= 0.0 ? t : -t
                y += y >= 0.0 ? t : -t
                let l = (x * x + y * y + z * z).squareRoot()
                let s: Float = l > 0.0 ? (maxVal / l) : 0.0
                let xf = Int32(x * s + (x >= 0.0 ? 0.5 : -0.5))
                let yf = Int32(y * s + (y >= 0.0 ? 0.5 : -0.5))
                let zf = Int32(z * s + (z >= 0.0 ? 0.5 : -0.5))
                buffer[off] = UInt8(bitPattern: Int8(truncatingIfNeeded: xf))
                buffer[off + 1] = UInt8(bitPattern: Int8(truncatingIfNeeded: yf))
                buffer[off + 2] = UInt8(bitPattern: Int8(truncatingIfNeeded: zf))
            }
        case 8:
            let maxVal: Float = 32767.0
            for i in 0 ..< count {
                let off = i * 8
                var x = Float(Int16(bitPattern: readU16LE(buffer, off)))
                var y = Float(Int16(bitPattern: readU16LE(buffer, off + 2)))
                let z = Float(Int16(bitPattern: readU16LE(buffer, off + 4))) - abs(x) - abs(y)
                let t: Float = z >= 0.0 ? 0.0 : z
                x += x >= 0.0 ? t : -t
                y += y >= 0.0 ? t : -t
                let l = (x * x + y * y + z * z).squareRoot()
                let s: Float = l > 0.0 ? (maxVal / l) : 0.0
                let xf = Int32(x * s + (x >= 0.0 ? 0.5 : -0.5))
                let yf = Int32(y * s + (y >= 0.0 ? 0.5 : -0.5))
                let zf = Int32(z * s + (z >= 0.0 ? 0.5 : -0.5))
                writeU16LE(&buffer, off, UInt16(bitPattern: Int16(truncatingIfNeeded: xf)))
                writeU16LE(&buffer, off + 2, UInt16(bitPattern: Int16(truncatingIfNeeded: yf)))
                writeU16LE(&buffer, off + 4, UInt16(bitPattern: Int16(truncatingIfNeeded: zf)))
            }
        default:
            throw MeshoptDecodeError.invalidInput("meshopt OCTAHEDRAL filter requires byteStride 4 or 8, got \(stride)")
        }
    }

    static func decodeFilterQuat(buffer: inout [UInt8], count: Int, stride: Int) throws {
        guard stride == 8 else {
            throw MeshoptDecodeError.invalidInput("meshopt QUATERNION filter requires byteStride 8, got \(stride)")
        }
        let scale: Float = 32767.0 / Float(2.0).squareRoot()
        for i in 0 ..< count {
            let off = i * 8
            let d0 = Int16(bitPattern: readU16LE(buffer, off))
            let d1 = Int16(bitPattern: readU16LE(buffer, off + 2))
            let d2 = Int16(bitPattern: readU16LE(buffer, off + 4))
            let d3 = Int16(bitPattern: readU16LE(buffer, off + 6))

            let sf = Int32(d3) | 3
            let s = Float(sf)
            let x = Float(d0)
            let y = Float(d1)
            let z = Float(d2)

            let ws = s * s
            let ww = ws * 2.0 - x * x - y * y - z * z
            let w: Float = ww >= 0.0 ? ww.squareRoot() : 0.0
            let ss = scale / s

            let xf = Int16(truncatingIfNeeded: Int32(x * ss + (x >= 0.0 ? 0.5 : -0.5)))
            let yf = Int16(truncatingIfNeeded: Int32(y * ss + (y >= 0.0 ? 0.5 : -0.5)))
            let zf = Int16(truncatingIfNeeded: Int32(z * ss + (z >= 0.0 ? 0.5 : -0.5)))
            let wf = Int16(truncatingIfNeeded: Int32(w * ss + 0.5))

            let qc = Int(d3 & 3)
            var out: (Int16, Int16, Int16, Int16) = (0, 0, 0, 0)
            func setLane(_ idx: Int, _ val: Int16) {
                switch idx {
                case 0: out.0 = val
                case 1: out.1 = val
                case 2: out.2 = val
                default: out.3 = val
                }
            }
            setLane((qc + 1) & 3, xf)
            setLane((qc + 2) & 3, yf)
            setLane((qc + 3) & 3, zf)
            setLane(qc & 3, wf)

            writeU16LE(&buffer, off, UInt16(bitPattern: out.0))
            writeU16LE(&buffer, off + 2, UInt16(bitPattern: out.1))
            writeU16LE(&buffer, off + 4, UInt16(bitPattern: out.2))
            writeU16LE(&buffer, off + 6, UInt16(bitPattern: out.3))
        }
    }

    static func decodeFilterExp(buffer: inout [UInt8], count: Int, stride: Int) throws {
        guard stride > 0, stride % 4 == 0 else {
            throw MeshoptDecodeError.invalidInput("meshopt EXPONENTIAL filter requires byteStride multiple of 4, got \(stride)")
        }
        let words = count * (stride / 4)
        for i in 0 ..< words {
            let off = i * 4
            let v = readU32LE(buffer, off)
            let vi = Int32(bitPattern: v)
            let m = (vi << 8) >> 8
            let e = vi >> 24
            let expBits = UInt32(bitPattern: e &+ 127) &<< 23
            let expF = Float(bitPattern: expBits)
            let f = expF * Float(m)
            writeU32LE(&buffer, off, f.bitPattern)
        }
    }

    static func decodeFilterColor(buffer: inout [UInt8], count: Int, stride: Int) throws {
        switch stride {
        case 4:
            let maxVal: Float = 255.0
            for i in 0 ..< count {
                let off = i * 4
                var aS = Int32(buffer[off + 3])
                aS |= aS >> 1
                aS |= aS >> 2
                aS |= aS >> 4
                let y = Int32(buffer[off])
                let co = Int32(Int8(bitPattern: buffer[off + 1]))
                let cg = Int32(Int8(bitPattern: buffer[off + 2]))
                let r = y + co - cg
                let g = y + cg
                let b = y - co - cg
                let rawA = Int32(buffer[off + 3])
                let a = ((rawA << 1) & aS) | (rawA & 1)
                let ss: Float = aS > 0 ? (maxVal / Float(aS)) : 0.0
                buffer[off] = UInt8(truncatingIfNeeded: Int32(Float(r) * ss + 0.5))
                buffer[off + 1] = UInt8(truncatingIfNeeded: Int32(Float(g) * ss + 0.5))
                buffer[off + 2] = UInt8(truncatingIfNeeded: Int32(Float(b) * ss + 0.5))
                buffer[off + 3] = UInt8(truncatingIfNeeded: Int32(Float(a) * ss + 0.5))
            }
        case 8:
            let maxVal: Float = 65535.0
            for i in 0 ..< count {
                let off = i * 8
                let c0 = readU16LE(buffer, off)
                let c1 = readU16LE(buffer, off + 2)
                let c2 = readU16LE(buffer, off + 4)
                let c3 = readU16LE(buffer, off + 6)
                var aS = Int32(c3)
                aS |= aS >> 1
                aS |= aS >> 2
                aS |= aS >> 4
                aS |= aS >> 8
                let y = Int32(c0)
                let co = Int32(Int16(bitPattern: c1))
                let cg = Int32(Int16(bitPattern: c2))
                let r = y + co - cg
                let g = y + cg
                let b = y - co - cg
                let rawA = Int32(c3)
                let a = ((rawA << 1) & aS) | (rawA & 1)
                let ss: Float = aS > 0 ? (maxVal / Float(aS)) : 0.0
                writeU16LE(&buffer, off, UInt16(truncatingIfNeeded: Int32(Float(r) * ss + 0.5)))
                writeU16LE(&buffer, off + 2, UInt16(truncatingIfNeeded: Int32(Float(g) * ss + 0.5)))
                writeU16LE(&buffer, off + 4, UInt16(truncatingIfNeeded: Int32(Float(b) * ss + 0.5)))
                writeU16LE(&buffer, off + 6, UInt16(truncatingIfNeeded: Int32(Float(a) * ss + 0.5)))
            }
        default:
            throw MeshoptDecodeError.invalidInput("meshopt COLOR filter requires byteStride 4 or 8, got \(stride)")
        }
    }
}
