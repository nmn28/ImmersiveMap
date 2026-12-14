// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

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
