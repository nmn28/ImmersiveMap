// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import Compression
import Foundation
import simd

/// Errors thrown while decoding or validating a binary `.immkit` pack.
public enum ImmKitError: Error, Equatable, Sendable {
    case malformed(String)
}

/// Computes the 64-bit FNV-1a hash (`basis = 0xcbf29ce484222325`,
/// `prime = 0x100000001b3`) over the UTF-8 bytes of `string`.
public func fnv1a64(_ string: String) -> UInt64 {
    fnv1a64(string.utf8)
}

/// Computes the 64-bit FNV-1a hash over an arbitrary byte sequence.
public func fnv1a64<S: Sequence>(_ bytes: S) -> UInt64 where S.Element == UInt8 {
    var hash: UInt64 = 0xcbf29ce484222325
    for byte in bytes {
        hash ^= UInt64(byte)
        hash &*= 0x100000001b3
    }
    return hash
}

/// One validated module entry from a `.immkit` pack's module table (64 bytes on disk).
public struct ImmKitModuleEntry: Sendable, Equatable {
    public let id: String
    public let idHash: UInt64
    public let nameOffset: UInt32
    public let nameLen: UInt32
    public let vertexOffset: Int
    public let vertexCount: Int
    public let stdIndexOffset: Int
    public let stdIndexCount: Int
    public let nightIndexOffset: Int
    public let nightIndexCount: Int
    public let aabbMin: SIMD3<Float>
    public let aabbMax: SIMD3<Float>

    public init(id: String,
                idHash: UInt64,
                nameOffset: UInt32,
                nameLen: UInt32,
                vertexOffset: Int,
                vertexCount: Int,
                stdIndexOffset: Int,
                stdIndexCount: Int,
                nightIndexOffset: Int,
                nightIndexCount: Int,
                aabbMin: SIMD3<Float>,
                aabbMax: SIMD3<Float>) {
        self.id = id
        self.idHash = idHash
        self.nameOffset = nameOffset
        self.nameLen = nameLen
        self.vertexOffset = vertexOffset
        self.vertexCount = vertexCount
        self.stdIndexOffset = stdIndexOffset
        self.stdIndexCount = stdIndexCount
        self.nightIndexOffset = nightIndexOffset
        self.nightIndexCount = nightIndexCount
        self.aabbMin = aabbMin
        self.aabbMax = aabbMax
    }

    public var vertexByteCount: Int { vertexCount * ImmKitContents.vertexStride }
    public var stdIndexByteCount: Int { stdIndexCount * ImmKitContents.indexStride }
    public var nightIndexByteCount: Int { nightIndexCount * ImmKitContents.indexStride }
}

/// Input module descriptor used by `writeImmKit(modules:)` to construct `.immkit` binaries.
public struct ImmKitModuleInput: Sendable, Equatable {
    public let id: String
    public let vertices: [EndureKitVertex]
    public let stdIndices: [UInt32]
    public let nightIndices: [UInt32]
    public let aabbMin: SIMD3<Float>?
    public let aabbMax: SIMD3<Float>?

    public init(id: String,
                vertices: [EndureKitVertex],
                stdIndices: [UInt32],
                nightIndices: [UInt32] = [],
                aabbMin: SIMD3<Float>? = nil,
                aabbMax: SIMD3<Float>? = nil) {
        self.id = id
        self.vertices = vertices
        self.stdIndices = stdIndices
        self.nightIndices = nightIndices
        self.aabbMin = aabbMin
        self.aabbMax = aabbMax
    }
}

/// Validated table of contents for a binary `.immkit` v1 kit-pack file.
///
/// Binary layout (v1, Little-Endian):
/// - Header (24 bytes, offset 0):
///   - `0..4`: magic `"IMKT"` (`0x49, 0x4D, 0x4B, 0x54`)
///   - `4..8`: version `UInt32 = 1`
///   - `8..12`: `moduleCount: UInt32` (`>= 1`)
///   - `12..16`: `stringTableOffset: UInt32` (`== 24 + moduleCount * 64`)
///   - `16..20`: `stringTableBytes: UInt32`
///   - `20..24`: `reserved: UInt32 = 0`
/// - Module Table (`moduleCount * 64` bytes at offset 24):
///   - `0..8`: `idHash: UInt64` (FNV-1a 64-bit over UTF-8 `moduleId`)
///   - `8..12`: `nameOffset: UInt32` (byte offset inside string table)
///   - `12..16`: `nameLen: UInt32` (UTF-8 byte length)
///   - `16..20`: `vertexOffset: UInt32` (256-byte aligned offset from file start)
///   - `20..24`: `vertexCount: UInt32` (`> 0`; stride = 32 bytes)
///   - `24..28`: `stdIndexOffset: UInt32` (256-byte aligned; `0` if `stdIndexCount == 0`)
///   - `28..32`: `stdIndexCount: UInt32` (multiple of 3; `UInt32` LE indices)
///   - `32..36`: `nightIndexOffset: UInt32` (256-byte aligned; `0` if `nightIndexCount == 0`)
///   - `36..40`: `nightIndexCount: UInt32` (multiple of 3; `UInt32` LE indices)
///   - `40..52`: `aabbMin: SIMD3<Float>`
///   - `52..64`: `aabbMax: SIMD3<Float>`
/// - String Table at `stringTableOffset`, length `stringTableBytes`.
/// - Geometry Data Blocks: every non-empty block starts at a 256-byte aligned offset.
public struct ImmKitContents: Sendable, Equatable {
    public static let magic: [UInt8] = [0x49, 0x4D, 0x4B, 0x54] // "IMKT"
    public static let formatVersion: UInt32 = 1
    public static let headerByteCount = 24
    public static let moduleEntryByteCount = 64
    public static let vertexStride = 32
    public static let indexStride = MemoryLayout<UInt32>.stride
    public static let blockAlignment = 256

    public let modules: [ImmKitModuleEntry]
    public let modulesById: [String: ImmKitModuleEntry]
    public let byteCount: Int

    public func module(id: String) -> ImmKitModuleEntry? {
        modulesById[id]
    }

    /// Reads and validates a binary `.immkit` v1 buffer without copying geometry bytes.
    public static func read(_ data: Data) throws -> ImmKitContents {
        let totalBytes = data.count
        guard totalBytes >= headerByteCount else {
            throw ImmKitError.malformed("the file is shorter than its 24-byte header")
        }

        return try data.withUnsafeBytes { raw -> ImmKitContents in
            func u32(_ offset: Int) -> UInt32 {
                UInt32(raw[offset])
                    | (UInt32(raw[offset + 1]) << 8)
                    | (UInt32(raw[offset + 2]) << 16)
                    | (UInt32(raw[offset + 3]) << 24)
            }

            func u64(_ offset: Int) -> UInt64 {
                let lo = UInt64(u32(offset))
                let hi = UInt64(u32(offset + 4))
                return lo | (hi << 32)
            }

            func f32(_ offset: Int) -> Float {
                Float(bitPattern: u32(offset))
            }

            guard raw[0] == magic[0],
                  raw[1] == magic[1],
                  raw[2] == magic[2],
                  raw[3] == magic[3] else {
                throw ImmKitError.malformed("the file does not start with the IMKT magic")
            }

            let version = u32(4)
            guard version == formatVersion else {
                throw ImmKitError.malformed("unsupported format version \(version), expected \(formatVersion)")
            }

            let moduleCountU32 = u32(8)
            guard moduleCountU32 >= 1 else {
                throw ImmKitError.malformed("moduleCount must be >= 1")
            }

            let stringTableOffsetU32 = u32(12)
            let stringTableBytesU32 = u32(16)
            let reserved = u32(20)
            guard reserved == 0 else {
                throw ImmKitError.malformed("reserved header word must be 0, got \(reserved)")
            }

            let expectedStringTableOffset = UInt64(headerByteCount) + UInt64(moduleCountU32) * UInt64(moduleEntryByteCount)
            guard UInt64(stringTableOffsetU32) == expectedStringTableOffset else {
                throw ImmKitError.malformed("stringTableOffset \(stringTableOffsetU32) does not match \(expectedStringTableOffset)")
            }

            let stringTableEnd = UInt64(stringTableOffsetU32) + UInt64(stringTableBytesU32)
            guard stringTableEnd <= UInt64(totalBytes) else {
                throw ImmKitError.malformed("string table lies outside the file")
            }

            let moduleCount = Int(moduleCountU32)
            let stringTableOffset = Int(stringTableOffsetU32)
            let stringTableBytes = Int(stringTableBytesU32)

            var modules: [ImmKitModuleEntry] = []
            modules.reserveCapacity(moduleCount)
            var modulesById: [String: ImmKitModuleEntry] = [:]
            modulesById.reserveCapacity(moduleCount)

            for index in 0 ..< moduleCount {
                let entryOffset = headerByteCount + index * moduleEntryByteCount
                let idHash = u64(entryOffset)
                let nameOffset = u32(entryOffset + 8)
                let nameLen = u32(entryOffset + 12)
                let vertexOffsetU32 = u32(entryOffset + 16)
                let vertexCountU32 = u32(entryOffset + 20)
                let stdIndexOffsetU32 = u32(entryOffset + 24)
                let stdIndexCountU32 = u32(entryOffset + 28)
                let nightIndexOffsetU32 = u32(entryOffset + 32)
                let nightIndexCountU32 = u32(entryOffset + 36)
                let aabbMin = SIMD3<Float>(f32(entryOffset + 40), f32(entryOffset + 44), f32(entryOffset + 48))
                let aabbMax = SIMD3<Float>(f32(entryOffset + 52), f32(entryOffset + 56), f32(entryOffset + 60))

                // Validate UTF-8 module name and hash.
                guard nameLen > 0,
                      UInt64(nameOffset) + UInt64(nameLen) <= UInt64(stringTableBytes) else {
                    throw ImmKitError.malformed("module \(index) name lies outside the string table")
                }
                let nameStart = stringTableOffset + Int(nameOffset)
                let nameEnd = nameStart + Int(nameLen)
                let nameSlice = UnsafeBufferPointer(
                    start: raw.baseAddress?.assumingMemoryBound(to: UInt8.self).advanced(by: nameStart),
                    count: nameEnd - nameStart
                )
                guard let moduleId = String(bytes: nameSlice, encoding: .utf8) else {
                    throw ImmKitError.malformed("module \(index) name is not valid UTF-8")
                }
                let computedHash = fnv1a64(moduleId)
                guard computedHash == idHash else {
                    throw ImmKitError.malformed("module \(index) ('\(moduleId)') hash mismatch")
                }
                guard modulesById[moduleId] == nil else {
                    throw ImmKitError.malformed("duplicate module id '\(moduleId)'")
                }

                // Validate AABB is finite and well-ordered.
                guard aabbMin.x.isFinite, aabbMin.y.isFinite, aabbMin.z.isFinite,
                      aabbMax.x.isFinite, aabbMax.y.isFinite, aabbMax.z.isFinite,
                      aabbMin.x <= aabbMax.x, aabbMin.y <= aabbMax.y, aabbMin.z <= aabbMax.z else {
                    throw ImmKitError.malformed("module '\(moduleId)' has invalid or non-finite AABB")
                }

                // Validate vertices block.
                guard vertexCountU32 > 0 else {
                    throw ImmKitError.malformed("module '\(moduleId)' has zero vertices")
                }
                guard Int(vertexOffsetU32) % blockAlignment == 0 else {
                    throw ImmKitError.malformed("module '\(moduleId)' vertexOffset is not 256-byte aligned")
                }
                let vertexBytes = UInt64(vertexCountU32) * UInt64(vertexStride)
                guard UInt64(vertexOffsetU32) >= stringTableEnd,
                      UInt64(vertexOffsetU32) + vertexBytes <= UInt64(totalBytes) else {
                    throw ImmKitError.malformed("module '\(moduleId)' vertices lie outside the geometry region")
                }

                // Validate standard and night index blocks.
                guard stdIndexCountU32 > 0 || nightIndexCountU32 > 0 else {
                    throw ImmKitError.malformed("module '\(moduleId)' has no standard or night indices")
                }

                func validateIndexBlock(offset: UInt32, count: UInt32, label: String) throws {
                    guard count % 3 == 0 else {
                        throw ImmKitError.malformed("module '\(moduleId)' \(label) count \(count) is not a multiple of 3")
                    }
                    if count == 0 {
                        guard offset == 0 else {
                            throw ImmKitError.malformed("module '\(moduleId)' has non-zero \(label) offset with zero count")
                        }
                        return
                    }
                    guard Int(offset) % blockAlignment == 0 else {
                        throw ImmKitError.malformed("module '\(moduleId)' \(label) offset is not 256-byte aligned")
                    }
                    let byteLen = UInt64(count) * UInt64(indexStride)
                    guard UInt64(offset) >= stringTableEnd,
                          UInt64(offset) + byteLen <= UInt64(totalBytes) else {
                        throw ImmKitError.malformed("module '\(moduleId)' \(label) block lies outside the geometry region")
                    }
                    let baseOffset = Int(offset)
                    let countInt = Int(count)
                    for i in 0 ..< countInt {
                        let vertexIdx = u32(baseOffset + i * indexStride)
                        guard vertexIdx < vertexCountU32 else {
                            throw ImmKitError.malformed("module '\(moduleId)' \(label)[\(i)] = \(vertexIdx) >= vertexCount \(vertexCountU32)")
                        }
                    }
                }

                try validateIndexBlock(offset: stdIndexOffsetU32, count: stdIndexCountU32, label: "stdIndices")
                try validateIndexBlock(offset: nightIndexOffsetU32, count: nightIndexCountU32, label: "nightIndices")

                let entry = ImmKitModuleEntry(
                    id: moduleId,
                    idHash: idHash,
                    nameOffset: nameOffset,
                    nameLen: nameLen,
                    vertexOffset: Int(vertexOffsetU32),
                    vertexCount: Int(vertexCountU32),
                    stdIndexOffset: Int(stdIndexOffsetU32),
                    stdIndexCount: Int(stdIndexCountU32),
                    nightIndexOffset: Int(nightIndexOffsetU32),
                    nightIndexCount: Int(nightIndexCountU32),
                    aabbMin: aabbMin,
                    aabbMax: aabbMax
                )
                modules.append(entry)
                modulesById[moduleId] = entry
            }

            return ImmKitContents(modules: modules, modulesById: modulesById, byteCount: totalBytes)
        }
    }
}

/// Encodes an array of kit modules into a valid binary `.immkit` v1 `Data` buffer.
public func writeImmKit(modules: [ImmKitModuleInput]) -> Data {
    func appendU32(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
    func appendU64(_ value: UInt64, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
    func appendF32(_ value: Float, to data: inout Data) {
        appendU32(value.bitPattern, to: &data)
    }
    func alignUp(_ value: Int, to alignment: Int) -> Int {
        let rem = value % alignment
        return rem == 0 ? value : value + (alignment - rem)
    }

    // 1. Build string table.
    var stringTable = Data()
    var nameSpans: [(offset: UInt32, len: UInt32)] = []
    nameSpans.reserveCapacity(modules.count)
    for mod in modules {
        let utf8 = Array(mod.id.utf8)
        let offset = UInt32(stringTable.count)
        let len = UInt32(utf8.count)
        stringTable.append(contentsOf: utf8)
        nameSpans.append((offset, len))
    }

    let stringTableOffset = ImmKitContents.headerByteCount + modules.count * ImmKitContents.moduleEntryByteCount
    let stringTableBytes = stringTable.count
    var cursor = alignUp(stringTableOffset + stringTableBytes, to: ImmKitContents.blockAlignment)

    // 2. Plan aligned geometry block offsets.
    struct BlockPlan {
        let vertexOffset: Int
        let stdIndexOffset: Int
        let nightIndexOffset: Int
        let aabbMin: SIMD3<Float>
        let aabbMax: SIMD3<Float>
    }
    var plans: [BlockPlan] = []
    plans.reserveCapacity(modules.count)

    for mod in modules {
        let vOffset = cursor
        cursor = alignUp(vOffset + mod.vertices.count * ImmKitContents.vertexStride, to: ImmKitContents.blockAlignment)

        let stdOffset: Int
        if mod.stdIndices.isEmpty {
            stdOffset = 0
        } else {
            stdOffset = cursor
            cursor = alignUp(stdOffset + mod.stdIndices.count * ImmKitContents.indexStride, to: ImmKitContents.blockAlignment)
        }

        let nightOffset: Int
        if mod.nightIndices.isEmpty {
            nightOffset = 0
        } else {
            nightOffset = cursor
            cursor = alignUp(nightOffset + mod.nightIndices.count * ImmKitContents.indexStride, to: ImmKitContents.blockAlignment)
        }

        let computedMin: SIMD3<Float>
        let computedMax: SIMD3<Float>
        if let explicitMin = mod.aabbMin, let explicitMax = mod.aabbMax {
            computedMin = explicitMin
            computedMax = explicitMax
        } else if mod.vertices.isEmpty {
            computedMin = .zero
            computedMax = .zero
        } else {
            var lo = SIMD3<Float>(repeating: .infinity)
            var hi = SIMD3<Float>(repeating: -.infinity)
            for v in mod.vertices {
                let p = SIMD3<Float>(v.px, v.py, v.pz)
                lo = simd_min(lo, p)
                hi = simd_max(hi, p)
            }
            computedMin = lo
            computedMax = hi
        }

        plans.append(BlockPlan(
            vertexOffset: vOffset,
            stdIndexOffset: stdOffset,
            nightIndexOffset: nightOffset,
            aabbMin: computedMin,
            aabbMax: computedMax
        ))
    }

    // 3. Serialize header, module table, string table, and aligned geometry blocks.
    var out = Data()
    out.reserveCapacity(cursor)

    out.append(contentsOf: ImmKitContents.magic)
    appendU32(ImmKitContents.formatVersion, to: &out)
    appendU32(UInt32(modules.count), to: &out)
    appendU32(UInt32(stringTableOffset), to: &out)
    appendU32(UInt32(stringTableBytes), to: &out)
    appendU32(0, to: &out) // reserved

    for (idx, mod) in modules.enumerated() {
        let span = nameSpans[idx]
        let plan = plans[idx]
        appendU64(fnv1a64(mod.id), to: &out)
        appendU32(span.offset, to: &out)
        appendU32(span.len, to: &out)
        appendU32(UInt32(plan.vertexOffset), to: &out)
        appendU32(UInt32(mod.vertices.count), to: &out)
        appendU32(UInt32(plan.stdIndexOffset), to: &out)
        appendU32(UInt32(mod.stdIndices.count), to: &out)
        appendU32(UInt32(plan.nightIndexOffset), to: &out)
        appendU32(UInt32(mod.nightIndices.count), to: &out)
        appendF32(plan.aabbMin.x, to: &out)
        appendF32(plan.aabbMin.y, to: &out)
        appendF32(plan.aabbMin.z, to: &out)
        appendF32(plan.aabbMax.x, to: &out)
        appendF32(plan.aabbMax.y, to: &out)
        appendF32(plan.aabbMax.z, to: &out)
    }

    out.append(stringTable)

    func padTo(_ targetOffset: Int) {
        if targetOffset > out.count {
            out.append(Data(count: targetOffset - out.count))
        }
    }

    for (idx, mod) in modules.enumerated() {
        let plan = plans[idx]
        padTo(plan.vertexOffset)
        for v in mod.vertices {
            appendF32(v.px, to: &out)
            appendF32(v.py, to: &out)
            appendF32(v.pz, to: &out)
            appendF32(v.nx, to: &out)
            appendF32(v.ny, to: &out)
            appendF32(v.nz, to: &out)
            appendF32(v.u, to: &out)
            appendF32(v.v, to: &out)
        }
        if mod.stdIndices.isEmpty == false {
            padTo(plan.stdIndexOffset)
            for idxVal in mod.stdIndices {
                appendU32(idxVal, to: &out)
            }
        }
        if mod.nightIndices.isEmpty == false {
            padTo(plan.nightIndexOffset)
            for idxVal in mod.nightIndices {
                appendU32(idxVal, to: &out)
            }
        }
    }

    return out
}

// MARK: - IMKT v2 (PMTiles-Style Range-Friendly + RFC 1951 Raw Deflate)

/// Compression codec used by an `.immkit` v2 directory block or per-module payload chunk.
public enum ImmKitV2Codec: UInt32, Sendable, Equatable {
    case raw = 0
    /// RFC 1951 raw deflate (`COMPRESSION_ZLIB` in Apple's `Compression` framework).
    case deflateRaw = 1
}

/// Compresses `data` using RFC 1951 raw deflate (`COMPRESSION_ZLIB`).
func immKitDeflateRawEncode(_ data: Data) throws -> Data {
    guard data.isEmpty == false else {
        throw ImmKitError.malformed("cannot deflate-raw encode empty buffer")
    }
    let scratchSize = max(1, compression_encode_scratch_buffer_size(COMPRESSION_ZLIB))
    let scratch = UnsafeMutableRawPointer.allocate(byteCount: scratchSize,
                                                   alignment: MemoryLayout<UInt64>.alignment)
    defer { scratch.deallocate() }

    var capacity = max(data.count + 64, 256)
    let maxCapacity = max(data.count * 4 + 4096, 64 * 1024 * 1024)
    while capacity <= maxCapacity {
        var encoded = Data(count: capacity)
        let written: Int = encoded.withUnsafeMutableBytes { dstRaw in
            data.withUnsafeBytes { srcRaw in
                guard let dstBase = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let srcBase = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    return 0
                }
                return compression_encode_buffer(
                    dstBase,
                    dstRaw.count,
                    srcBase,
                    srcRaw.count,
                    scratch,
                    COMPRESSION_ZLIB
                )
            }
        }
        if written > 0 {
            encoded.count = written
            return encoded
        }
        capacity *= 2
    }
    throw ImmKitError.malformed("deflate-raw compression failed")
}

/// Inflates RFC 1951 raw deflate (`COMPRESSION_ZLIB`) `data`, requiring an exact output length.
func immKitDeflateRawDecode(_ data: Data, expectedByteCount: Int) throws -> Data {
    guard expectedByteCount > 0 else {
        throw ImmKitError.malformed("expectedByteCount must be > 0, got \(expectedByteCount)")
    }
    guard data.isEmpty == false else {
        throw ImmKitError.malformed("cannot deflate-raw decode empty buffer")
    }
    let scratchSize = max(1, compression_decode_scratch_buffer_size(COMPRESSION_ZLIB))
    let scratch = UnsafeMutableRawPointer.allocate(byteCount: scratchSize,
                                                   alignment: MemoryLayout<UInt64>.alignment)
    defer { scratch.deallocate() }

    // Allocate +1 guard byte so streams expanding past expectedByteCount are caught
    // instead of silently truncated by compression_decode_buffer.
    var decoded = Data(count: expectedByteCount + 1)
    let actualByteCount: Int = decoded.withUnsafeMutableBytes { dstRaw in
        data.withUnsafeBytes { srcRaw in
            guard let dstBase = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                  let srcBase = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                return 0
            }
            return compression_decode_buffer(
                dstBase,
                dstRaw.count,
                srcBase,
                srcRaw.count,
                scratch,
                COMPRESSION_ZLIB
            )
        }
    }
    guard actualByteCount == expectedByteCount else {
        throw ImmKitError.malformed(
            "deflate-raw decode produced \(actualByteCount) bytes, expected \(expectedByteCount)"
        )
    }
    decoded.count = expectedByteCount
    return decoded
}

/// Validated 32-byte header of a binary `.immkit` v2 range-friendly archive.
///
/// Binary layout (v2, Little-Endian, offset 0):
/// - `0..4`: magic `"IMKT"` (`0x49, 0x4D, 0x4B, 0x54`)
/// - `4..8`: `version: UInt32 = 2`
/// - `8..12`: `moduleCount: UInt32` (`>= 1`)
/// - `12..16`: `dirCodec: UInt32` (`0 = raw`, `1 = deflate-raw`)
/// - `16..20`: `dirOffset: UInt32` (`== 32`)
/// - `20..24`: `dirCompressedBytes: UInt32`
/// - `24..28`: `dirUncompressedBytes: UInt32`
/// - `28..32`: `reserved: UInt32 = 0`
public struct ImmKitV2Header: Sendable, Equatable {
    public static let magic: [UInt8] = ImmKitContents.magic
    public static let formatVersion: UInt32 = 2
    public static let byteCount: Int = 32

    public let moduleCount: Int
    public let dirCodec: ImmKitV2Codec
    public let dirOffset: Int
    public let dirCompressedBytes: Int
    public let dirUncompressedBytes: Int

    /// Byte offset immediately past the directory block (`dirOffset + dirCompressedBytes`).
    public var dirEndOffset: Int {
        dirOffset + dirCompressedBytes
    }

    public init(moduleCount: Int,
                dirCodec: ImmKitV2Codec,
                dirOffset: Int = ImmKitV2Header.byteCount,
                dirCompressedBytes: Int,
                dirUncompressedBytes: Int) {
        self.moduleCount = moduleCount
        self.dirCodec = dirCodec
        self.dirOffset = dirOffset
        self.dirCompressedBytes = dirCompressedBytes
        self.dirUncompressedBytes = dirUncompressedBytes
    }

    /// Reads and validates the 32-byte `.immkit` v2 header from `data` (works on a 32-byte range prefix).
    public static func read(_ data: Data) throws -> ImmKitV2Header {
        guard data.count >= byteCount else {
            throw ImmKitError.malformed("the IMKT v2 header is shorter than \(byteCount) bytes")
        }
        return try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> ImmKitV2Header in
            func u32(_ offset: Int) -> UInt32 {
                UInt32(raw[offset])
                    | (UInt32(raw[offset + 1]) << 8)
                    | (UInt32(raw[offset + 2]) << 16)
                    | (UInt32(raw[offset + 3]) << 24)
            }

            guard raw[0] == magic[0],
                  raw[1] == magic[1],
                  raw[2] == magic[2],
                  raw[3] == magic[3] else {
                throw ImmKitError.malformed("the file does not start with the IMKT magic")
            }

            let version = u32(4)
            guard version == formatVersion else {
                throw ImmKitError.malformed("unsupported IMKT v2 format version \(version), expected \(formatVersion)")
            }

            let moduleCountU32 = u32(8)
            guard moduleCountU32 >= 1 else {
                throw ImmKitError.malformed("IMKT v2 moduleCount must be >= 1")
            }

            let dirCodecRaw = u32(12)
            guard let dirCodec = ImmKitV2Codec(rawValue: dirCodecRaw) else {
                throw ImmKitError.malformed("unsupported IMKT v2 dirCodec \(dirCodecRaw)")
            }

            let dirOffsetU32 = u32(16)
            guard dirOffsetU32 == UInt32(byteCount) else {
                throw ImmKitError.malformed("IMKT v2 dirOffset \(dirOffsetU32) does not match \(byteCount)")
            }

            let dirCompressedU32 = u32(20)
            let dirUncompressedU32 = u32(24)
            let reserved = u32(28)
            guard reserved == 0 else {
                throw ImmKitError.malformed("IMKT v2 reserved header word must be 0, got \(reserved)")
            }

            guard dirCompressedU32 > 0 else {
                throw ImmKitError.malformed("IMKT v2 dirCompressedBytes must be > 0")
            }

            let minDirBytes = UInt64(8) + UInt64(moduleCountU32) * UInt64(ImmKitV2DirEntry.byteCount)
            guard UInt64(dirUncompressedU32) >= minDirBytes else {
                throw ImmKitError.malformed(
                    "IMKT v2 dirUncompressedBytes \(dirUncompressedU32) is smaller than minimum \(minDirBytes)"
                )
            }

            if dirCodec == .raw {
                guard dirCompressedU32 == dirUncompressedU32 else {
                    throw ImmKitError.malformed(
                        "IMKT v2 raw directory compressedBytes \(dirCompressedU32) != uncompressedBytes \(dirUncompressedU32)"
                    )
                }
            }

            return ImmKitV2Header(
                moduleCount: Int(moduleCountU32),
                dirCodec: dirCodec,
                dirOffset: Int(dirOffsetU32),
                dirCompressedBytes: Int(dirCompressedU32),
                dirUncompressedBytes: Int(dirUncompressedU32)
            )
        }
    }
}

/// One validated 72-byte module directory entry inside an `.immkit` v2 directory block.
public struct ImmKitV2DirEntry: Sendable, Equatable {
    public static let byteCount: Int = 72

    public let id: String
    public let idHash: UInt64
    public let nameOffset: UInt32
    public let nameLen: UInt32
    public let payloadOffset: UInt64
    public let compressedBytes: Int
    public let uncompressedBytes: Int
    public let vertexCount: Int
    public let stdIndexCount: Int
    public let nightIndexCount: Int
    public let moduleCodec: ImmKitV2Codec
    public let aabbMin: SIMD3<Float>
    public let aabbMax: SIMD3<Float>

    public init(id: String,
                idHash: UInt64,
                nameOffset: UInt32,
                nameLen: UInt32,
                payloadOffset: UInt64,
                compressedBytes: Int,
                uncompressedBytes: Int,
                vertexCount: Int,
                stdIndexCount: Int,
                nightIndexCount: Int,
                moduleCodec: ImmKitV2Codec,
                aabbMin: SIMD3<Float>,
                aabbMax: SIMD3<Float>) {
        self.id = id
        self.idHash = idHash
        self.nameOffset = nameOffset
        self.nameLen = nameLen
        self.payloadOffset = payloadOffset
        self.compressedBytes = compressedBytes
        self.uncompressedBytes = uncompressedBytes
        self.vertexCount = vertexCount
        self.stdIndexCount = stdIndexCount
        self.nightIndexCount = nightIndexCount
        self.moduleCodec = moduleCodec
        self.aabbMin = aabbMin
        self.aabbMax = aabbMax
    }

    public var payloadEndOffset: UInt64 {
        payloadOffset &+ UInt64(compressedBytes)
    }

    public var vertexByteCount: Int { vertexCount * ImmKitContents.vertexStride }
    public var stdIndexByteCount: Int { stdIndexCount * ImmKitContents.indexStride }
    public var nightIndexByteCount: Int { nightIndexCount * ImmKitContents.indexStride }
}

/// Validated directory of a binary `.immkit` v2 archive, mapping `moduleId` to its
/// 256-byte-aligned compressed payload byte range for PMTiles-style HTTP Range fetching.
public struct ImmKitV2Directory: Sendable, Equatable {
    public static let directoryHeaderByteCount: Int = 8

    public let header: ImmKitV2Header
    public let entries: [ImmKitV2DirEntry]
    public let entriesById: [String: ImmKitV2DirEntry]

    public func entry(for moduleId: String) -> ImmKitV2DirEntry? {
        entriesById[moduleId]
    }

    /// Reads and validates an `.immkit` v2 header + directory from a buffer containing
    /// at least `[0 .. header.dirEndOffset]` (e.g., an initial range fetch or full file).
    public static func read(_ data: Data) throws -> ImmKitV2Directory {
        let header = try ImmKitV2Header.read(data)
        guard data.count >= header.dirEndOffset else {
            throw ImmKitError.malformed(
                "IMKT v2 directory truncated: have \(data.count) bytes, need \(header.dirEndOffset)"
            )
        }
        let dirStart = data.startIndex + header.dirOffset
        let dirEnd = data.startIndex + header.dirEndOffset
        return try read(data[dirStart ..< dirEnd], header: header)
    }

    /// Reads and validates an `.immkit` v2 directory block `[header.dirOffset .. header.dirEndOffset]`
    /// using an already-parsed `ImmKitV2Header`.
    public static func read(_ directoryBlock: Data, header: ImmKitV2Header) throws -> ImmKitV2Directory {
        guard directoryBlock.count == header.dirCompressedBytes else {
            throw ImmKitError.malformed(
                "IMKT v2 directory block length \(directoryBlock.count) != header.dirCompressedBytes \(header.dirCompressedBytes)"
            )
        }

        let rawDir: Data
        switch header.dirCodec {
        case .raw:
            guard directoryBlock.count == header.dirUncompressedBytes else {
                throw ImmKitError.malformed(
                    "IMKT v2 raw directory length \(directoryBlock.count) != \(header.dirUncompressedBytes)"
                )
            }
            rawDir = directoryBlock
        case .deflateRaw:
            rawDir = try immKitDeflateRawDecode(directoryBlock, expectedByteCount: header.dirUncompressedBytes)
        }

        let dirTotalBytes = rawDir.count
        guard dirTotalBytes >= directoryHeaderByteCount else {
            throw ImmKitError.malformed("IMKT v2 uncompressed directory shorter than 8 bytes")
        }

        return try rawDir.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> ImmKitV2Directory in
            func u32(_ offset: Int) -> UInt32 {
                UInt32(raw[offset])
                    | (UInt32(raw[offset + 1]) << 8)
                    | (UInt32(raw[offset + 2]) << 16)
                    | (UInt32(raw[offset + 3]) << 24)
            }

            func u64(_ offset: Int) -> UInt64 {
                let lo = UInt64(u32(offset))
                let hi = UInt64(u32(offset + 4))
                return lo | (hi << 32)
            }

            func f32(_ offset: Int) -> Float {
                Float(bitPattern: u32(offset))
            }

            let stringTableOffsetU32 = u32(0)
            let stringTableBytesU32 = u32(4)
            let expectedStringTableOffset = UInt64(directoryHeaderByteCount)
                + UInt64(header.moduleCount) * UInt64(ImmKitV2DirEntry.byteCount)
            guard UInt64(stringTableOffsetU32) == expectedStringTableOffset else {
                throw ImmKitError.malformed(
                    "IMKT v2 stringTableOffset \(stringTableOffsetU32) != \(expectedStringTableOffset)"
                )
            }
            let stringTableEnd = UInt64(stringTableOffsetU32) + UInt64(stringTableBytesU32)
            guard stringTableEnd <= UInt64(dirTotalBytes) else {
                throw ImmKitError.malformed("IMKT v2 string table lies outside the directory block")
            }

            let stringTableOffset = Int(stringTableOffsetU32)
            let stringTableBytes = Int(stringTableBytesU32)

            var entries: [ImmKitV2DirEntry] = []
            entries.reserveCapacity(header.moduleCount)
            var entriesById: [String: ImmKitV2DirEntry] = [:]
            entriesById.reserveCapacity(header.moduleCount)

            for index in 0 ..< header.moduleCount {
                let entryOffset = directoryHeaderByteCount + index * ImmKitV2DirEntry.byteCount
                let idHash = u64(entryOffset)
                let nameOffset = u32(entryOffset + 8)
                let nameLen = u32(entryOffset + 12)
                let payloadOffset = u64(entryOffset + 16)
                let compressedBytesU32 = u32(entryOffset + 24)
                let uncompressedBytesU32 = u32(entryOffset + 28)
                let vertexCountU32 = u32(entryOffset + 32)
                let stdIndexCountU32 = u32(entryOffset + 36)
                let nightIndexCountU32 = u32(entryOffset + 40)
                let moduleCodecRaw = u32(entryOffset + 44)
                let aabbMin = SIMD3<Float>(f32(entryOffset + 48), f32(entryOffset + 52), f32(entryOffset + 56))
                let aabbMax = SIMD3<Float>(f32(entryOffset + 60), f32(entryOffset + 64), f32(entryOffset + 68))

                guard nameLen > 0,
                      UInt64(nameOffset) + UInt64(nameLen) <= UInt64(stringTableBytes) else {
                    throw ImmKitError.malformed("IMKT v2 module \(index) name lies outside the string table")
                }
                let nameStart = stringTableOffset + Int(nameOffset)
                let nameSlice = UnsafeBufferPointer(
                    start: raw.baseAddress?.assumingMemoryBound(to: UInt8.self).advanced(by: nameStart),
                    count: Int(nameLen)
                )
                guard let moduleId = String(bytes: nameSlice, encoding: .utf8) else {
                    throw ImmKitError.malformed("IMKT v2 module \(index) name is not valid UTF-8")
                }
                guard fnv1a64(moduleId) == idHash else {
                    throw ImmKitError.malformed("IMKT v2 module \(index) ('\(moduleId)') hash mismatch")
                }
                guard entriesById[moduleId] == nil else {
                    throw ImmKitError.malformed("IMKT v2 duplicate module id '\(moduleId)'")
                }

                guard payloadOffset >= UInt64(header.dirEndOffset) else {
                    throw ImmKitError.malformed(
                        "IMKT v2 module '\(moduleId)' payloadOffset \(payloadOffset) overlaps directory end \(header.dirEndOffset)"
                    )
                }
                guard payloadOffset % UInt64(ImmKitContents.blockAlignment) == 0 else {
                    throw ImmKitError.malformed(
                        "IMKT v2 module '\(moduleId)' payloadOffset \(payloadOffset) is not 256-byte aligned"
                    )
                }
                guard compressedBytesU32 > 0 else {
                    throw ImmKitError.malformed("IMKT v2 module '\(moduleId)' has zero compressedBytes")
                }
                guard let moduleCodec = ImmKitV2Codec(rawValue: moduleCodecRaw) else {
                    throw ImmKitError.malformed(
                        "IMKT v2 module '\(moduleId)' has unsupported moduleCodec \(moduleCodecRaw)"
                    )
                }
                if moduleCodec == .raw {
                    guard compressedBytesU32 == uncompressedBytesU32 else {
                        throw ImmKitError.malformed(
                            "IMKT v2 raw module '\(moduleId)' compressedBytes \(compressedBytesU32) != uncompressedBytes \(uncompressedBytesU32)"
                        )
                    }
                }

                guard vertexCountU32 > 0 else {
                    throw ImmKitError.malformed("IMKT v2 module '\(moduleId)' has zero vertices")
                }
                guard stdIndexCountU32 > 0 || nightIndexCountU32 > 0 else {
                    throw ImmKitError.malformed("IMKT v2 module '\(moduleId)' has no standard or night indices")
                }
                guard stdIndexCountU32 % 3 == 0 else {
                    throw ImmKitError.malformed(
                        "IMKT v2 module '\(moduleId)' stdIndexCount \(stdIndexCountU32) is not a multiple of 3"
                    )
                }
                guard nightIndexCountU32 % 3 == 0 else {
                    throw ImmKitError.malformed(
                        "IMKT v2 module '\(moduleId)' nightIndexCount \(nightIndexCountU32) is not a multiple of 3"
                    )
                }

                let expectedUncompressed = UInt64(vertexCountU32) * UInt64(ImmKitContents.vertexStride)
                    + UInt64(stdIndexCountU32) * UInt64(ImmKitContents.indexStride)
                    + UInt64(nightIndexCountU32) * UInt64(ImmKitContents.indexStride)
                guard UInt64(uncompressedBytesU32) == expectedUncompressed else {
                    throw ImmKitError.malformed(
                        "IMKT v2 module '\(moduleId)' uncompressedBytes \(uncompressedBytesU32) != expected \(expectedUncompressed)"
                    )
                }

                guard aabbMin.x.isFinite, aabbMin.y.isFinite, aabbMin.z.isFinite,
                      aabbMax.x.isFinite, aabbMax.y.isFinite, aabbMax.z.isFinite,
                      aabbMin.x <= aabbMax.x, aabbMin.y <= aabbMax.y, aabbMin.z <= aabbMax.z else {
                    throw ImmKitError.malformed("IMKT v2 module '\(moduleId)' has invalid or non-finite AABB")
                }

                let entry = ImmKitV2DirEntry(
                    id: moduleId,
                    idHash: idHash,
                    nameOffset: nameOffset,
                    nameLen: nameLen,
                    payloadOffset: payloadOffset,
                    compressedBytes: Int(compressedBytesU32),
                    uncompressedBytes: Int(uncompressedBytesU32),
                    vertexCount: Int(vertexCountU32),
                    stdIndexCount: Int(stdIndexCountU32),
                    nightIndexCount: Int(nightIndexCountU32),
                    moduleCodec: moduleCodec,
                    aabbMin: aabbMin,
                    aabbMax: aabbMax
                )
                entries.append(entry)
                entriesById[moduleId] = entry
            }

            return ImmKitV2Directory(header: header, entries: entries, entriesById: entriesById)
        }
    }
}

/// Decodes and validates a single `.immkit` v2 module payload chunk.
///
/// Inflates via RFC 1951 raw deflate (`COMPRESSION_ZLIB`) when `codec == .deflateRaw`,
/// verifies exact uncompressed byte length (`vertexCount * 32 + stdIndexCount * 4 + nightIndexCount * 4`),
/// validates triangle-list multiples of 3, and checks every `UInt32` index `< vertexCount`.
public func decodeImmKitV2Chunk(vertexCount: Int,
                                stdIndexCount: Int,
                                nightIndexCount: Int,
                                codec: ImmKitV2Codec,
                                chunkData: Data) throws -> Data {
    guard vertexCount > 0 else {
        throw ImmKitError.malformed("IMKT v2 chunk vertexCount must be > 0, got \(vertexCount)")
    }
    guard stdIndexCount >= 0, nightIndexCount >= 0 else {
        throw ImmKitError.malformed("IMKT v2 chunk index counts must be >= 0")
    }
    guard stdIndexCount > 0 || nightIndexCount > 0 else {
        throw ImmKitError.malformed("IMKT v2 chunk has no standard or night indices")
    }
    guard stdIndexCount % 3 == 0 else {
        throw ImmKitError.malformed("IMKT v2 chunk stdIndexCount \(stdIndexCount) is not a multiple of 3")
    }
    guard nightIndexCount % 3 == 0 else {
        throw ImmKitError.malformed("IMKT v2 chunk nightIndexCount \(nightIndexCount) is not a multiple of 3")
    }

    let (vertexBytes, vOv) = vertexCount.multipliedReportingOverflow(by: ImmKitContents.vertexStride)
    let (stdBytes, sOv) = stdIndexCount.multipliedReportingOverflow(by: ImmKitContents.indexStride)
    let (nightBytes, nOv) = nightIndexCount.multipliedReportingOverflow(by: ImmKitContents.indexStride)
    let (vsBytes, sumOv1) = vertexBytes.addingReportingOverflow(stdBytes)
    let (expectedBytes, sumOv2) = vsBytes.addingReportingOverflow(nightBytes)
    guard !vOv, !sOv, !nOv, !sumOv1, !sumOv2, expectedBytes > 0 else {
        throw ImmKitError.malformed("IMKT v2 chunk byte size overflow")
    }

    let rawPayload: Data
    switch codec {
    case .raw:
        guard chunkData.count == expectedBytes else {
            throw ImmKitError.malformed(
                "IMKT v2 raw chunk length \(chunkData.count) != expected \(expectedBytes)"
            )
        }
        rawPayload = chunkData
    case .deflateRaw:
        rawPayload = try immKitDeflateRawDecode(chunkData, expectedByteCount: expectedBytes)
    }

    // Validate every standard and night index is < vertexCount.
    let vertexCountU32 = UInt32(clamping: vertexCount)
    try rawPayload.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
        func u32(_ offset: Int) -> UInt32 {
            UInt32(raw[offset])
                | (UInt32(raw[offset + 1]) << 8)
                | (UInt32(raw[offset + 2]) << 16)
                | (UInt32(raw[offset + 3]) << 24)
        }

        let stdBase = vertexBytes
        for i in 0 ..< stdIndexCount {
            let idx = u32(stdBase + i * ImmKitContents.indexStride)
            guard idx < vertexCountU32 else {
                throw ImmKitError.malformed(
                    "IMKT v2 chunk stdIndices[\(i)] = \(idx) >= vertexCount \(vertexCount)"
                )
            }
        }

        let nightBase = vertexBytes + stdBytes
        for i in 0 ..< nightIndexCount {
            let idx = u32(nightBase + i * ImmKitContents.indexStride)
            guard idx < vertexCountU32 else {
                throw ImmKitError.malformed(
                    "IMKT v2 chunk nightIndices[\(i)] = \(idx) >= vertexCount \(vertexCount)"
                )
            }
        }
    }

    return rawPayload
}

/// Encodes an array of kit modules into a valid binary `.immkit` v2 `Data` archive
/// (32-byte header, optional deflate-raw directory, and 256-byte-aligned per-module chunks).
public func writeImmKitV2(modules: [ImmKitModuleInput],
                          dirCodec: ImmKitV2Codec = .deflateRaw,
                          moduleCodec: ImmKitV2Codec = .deflateRaw) throws -> Data {
    func appendU32(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
    func appendU64(_ value: UInt64, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
    func appendF32(_ value: Float, to data: inout Data) {
        appendU32(value.bitPattern, to: &data)
    }
    func alignUp(_ value: Int, to alignment: Int) -> Int {
        let rem = value % alignment
        return rem == 0 ? value : value + (alignment - rem)
    }

    // 1. Build string table & encode per-module payloads.
    var stringTable = Data()
    struct EncodedModule {
        let idHash: UInt64
        let nameOffset: UInt32
        let nameLen: UInt32
        let vertexCount: UInt32
        let stdIndexCount: UInt32
        let nightIndexCount: UInt32
        let uncompressedBytes: UInt32
        let payload: Data
        let aabbMin: SIMD3<Float>
        let aabbMax: SIMD3<Float>
    }

    var encodedModules: [EncodedModule] = []
    encodedModules.reserveCapacity(modules.count)

    for mod in modules {
        let utf8 = Array(mod.id.utf8)
        let nameOffset = UInt32(stringTable.count)
        let nameLen = UInt32(utf8.count)
        stringTable.append(contentsOf: utf8)

        let rawByteCount = mod.vertices.count * ImmKitContents.vertexStride
            + mod.stdIndices.count * ImmKitContents.indexStride
            + mod.nightIndices.count * ImmKitContents.indexStride
        var rawPayload = Data()
        rawPayload.reserveCapacity(rawByteCount)
        for v in mod.vertices {
            appendF32(v.px, to: &rawPayload)
            appendF32(v.py, to: &rawPayload)
            appendF32(v.pz, to: &rawPayload)
            appendF32(v.nx, to: &rawPayload)
            appendF32(v.ny, to: &rawPayload)
            appendF32(v.nz, to: &rawPayload)
            appendF32(v.u, to: &rawPayload)
            appendF32(v.v, to: &rawPayload)
        }
        for idxVal in mod.stdIndices {
            appendU32(idxVal, to: &rawPayload)
        }
        for idxVal in mod.nightIndices {
            appendU32(idxVal, to: &rawPayload)
        }

        let storedPayload: Data
        switch moduleCodec {
        case .raw:
            storedPayload = rawPayload
        case .deflateRaw:
            storedPayload = try immKitDeflateRawEncode(rawPayload)
        }

        let computedMin: SIMD3<Float>
        let computedMax: SIMD3<Float>
        if let explicitMin = mod.aabbMin, let explicitMax = mod.aabbMax {
            computedMin = explicitMin
            computedMax = explicitMax
        } else if mod.vertices.isEmpty {
            computedMin = .zero
            computedMax = .zero
        } else {
            var lo = SIMD3<Float>(repeating: .infinity)
            var hi = SIMD3<Float>(repeating: -.infinity)
            for v in mod.vertices {
                let p = SIMD3<Float>(v.px, v.py, v.pz)
                lo = simd_min(lo, p)
                hi = simd_max(hi, p)
            }
            computedMin = lo
            computedMax = hi
        }

        encodedModules.append(EncodedModule(
            idHash: fnv1a64(mod.id),
            nameOffset: nameOffset,
            nameLen: nameLen,
            vertexCount: UInt32(mod.vertices.count),
            stdIndexCount: UInt32(mod.stdIndices.count),
            nightIndexCount: UInt32(mod.nightIndices.count),
            uncompressedBytes: UInt32(rawPayload.count),
            payload: storedPayload,
            aabbMin: computedMin,
            aabbMax: computedMax
        ))
    }

    // 2. Build directory block and settle 256-byte-aligned payload offsets.
    let stringTableOffset = ImmKitV2Directory.directoryHeaderByteCount
        + encodedModules.count * ImmKitV2DirEntry.byteCount
    let uncompressedDirByteCount = stringTableOffset + stringTable.count

    func buildDirectory(firstPayloadOffset: Int) throws -> (uncompressed: Data, stored: Data, offsets: [Int]) {
        var cursor = firstPayloadOffset
        var offsets: [Int] = []
        offsets.reserveCapacity(encodedModules.count)
        for mod in encodedModules {
            offsets.append(cursor)
            cursor = alignUp(cursor + mod.payload.count, to: ImmKitContents.blockAlignment)
        }

        var rawDir = Data()
        rawDir.reserveCapacity(uncompressedDirByteCount)
        appendU32(UInt32(stringTableOffset), to: &rawDir)
        appendU32(UInt32(stringTable.count), to: &rawDir)

        for (idx, mod) in encodedModules.enumerated() {
            appendU64(mod.idHash, to: &rawDir)
            appendU32(mod.nameOffset, to: &rawDir)
            appendU32(mod.nameLen, to: &rawDir)
            appendU64(UInt64(offsets[idx]), to: &rawDir)
            appendU32(UInt32(mod.payload.count), to: &rawDir)
            appendU32(mod.uncompressedBytes, to: &rawDir)
            appendU32(mod.vertexCount, to: &rawDir)
            appendU32(mod.stdIndexCount, to: &rawDir)
            appendU32(mod.nightIndexCount, to: &rawDir)
            appendU32(moduleCodec.rawValue, to: &rawDir)
            appendF32(mod.aabbMin.x, to: &rawDir)
            appendF32(mod.aabbMin.y, to: &rawDir)
            appendF32(mod.aabbMin.z, to: &rawDir)
            appendF32(mod.aabbMax.x, to: &rawDir)
            appendF32(mod.aabbMax.y, to: &rawDir)
            appendF32(mod.aabbMax.z, to: &rawDir)
        }
        rawDir.append(stringTable)

        let storedDir: Data
        switch dirCodec {
        case .raw:
            storedDir = rawDir
        case .deflateRaw:
            storedDir = try immKitDeflateRawEncode(rawDir)
        }
        return (rawDir, storedDir, offsets)
    }

    var firstPayloadOffset = alignUp(
        ImmKitV2Header.byteCount + uncompressedDirByteCount,
        to: ImmKitContents.blockAlignment
    )
    var dirResult = try buildDirectory(firstPayloadOffset: firstPayloadOffset)
    for _ in 0 ..< 4 {
        let needed = alignUp(
            ImmKitV2Header.byteCount + dirResult.stored.count,
            to: ImmKitContents.blockAlignment
        )
        if needed == firstPayloadOffset {
            break
        }
        if needed > firstPayloadOffset {
            firstPayloadOffset = needed
            dirResult = try buildDirectory(firstPayloadOffset: firstPayloadOffset)
        } else {
            // Try tighter 256B alignment; fall back to previous valid layout if compressed dir grows.
            let tighter = try buildDirectory(firstPayloadOffset: needed)
            if ImmKitV2Header.byteCount + tighter.stored.count <= needed {
                firstPayloadOffset = needed
                dirResult = tighter
            }
            break
        }
    }
    guard ImmKitV2Header.byteCount + dirResult.stored.count <= firstPayloadOffset else {
        throw ImmKitError.malformed("IMKT v2 directory layout failed to converge")
    }

    // 3. Serialize 32-byte header, directory block, and 256-byte-aligned module payloads.
    var out = Data()
    out.append(contentsOf: ImmKitV2Header.magic)
    appendU32(ImmKitV2Header.formatVersion, to: &out)
    appendU32(UInt32(encodedModules.count), to: &out)
    appendU32(dirCodec.rawValue, to: &out)
    appendU32(UInt32(ImmKitV2Header.byteCount), to: &out)
    appendU32(UInt32(dirResult.stored.count), to: &out)
    appendU32(UInt32(dirResult.uncompressed.count), to: &out)
    appendU32(0, to: &out) // reserved

    out.append(dirResult.stored)

    for (idx, mod) in encodedModules.enumerated() {
        let targetOffset = dirResult.offsets[idx]
        if targetOffset > out.count {
            out.append(Data(count: targetOffset - out.count))
        }
        out.append(mod.payload)
    }

    return out
}
