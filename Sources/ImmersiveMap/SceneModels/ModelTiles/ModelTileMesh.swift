// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import Foundation
import Metal
import ModelTileFormat
import simd

enum ModelTileMeshError: Error, Equatable {
    case allocationFailed
}

/// Lightweight per-model picking metadata retained on `ModelTileMesh` and
/// copied into frame pick state when the tile is drawn.
struct ModelTilePickableModel: Equatable, Sendable {
    let id: String
    let isLandmark: Bool
    let latitude: Double
    let longitude: Double
    let altitudeMeters: Float
    /// Model bounding box in tile space (`0...4096`, Z up in tile units).
    let boundsMin: SIMD3<Float>
    let boundsMax: SIMD3<Float>
    /// Raw OSM element id: first z15 `replacedBuildings` entry, else first
    /// any-zoom entry, else parsed from `photo_osm_{way|relation|node}_(\d+)`.
    let primaryOsmId: UInt64?
}

/// A model tile on the GPU: one vertex buffer, one index buffer and one
/// texture array for every model of the tile. The vertices are in the
/// tile's space, so the frame binds each once, sets the tile's matrix, and
/// draws the tile in one call.
///
/// Immutable after creation, so it is shared between the load that makes it
/// and the frames that draw it (`@unchecked Sendable`: Metal objects are
/// safe to use from any thread, and nothing here changes).
final class ModelTileMesh: @unchecked Sendable {
    let tile: Tile
    /// Every index of the tile: what one draw of the tile takes.
    let indexCount: Int
    /// Coalesced index ranges of non-landmark models (photo buildings, CC0
    /// models, etc.) in `indexBuffer`.
    let regularIndexRanges: [Range<Int>]
    /// Coalesced index ranges of Endure landmark models (`id.hasPrefix("lmk_")`)
    /// in `indexBuffer`.
    let landmarkIndexRanges: [Range<Int>]
    /// The ids of the tile's models: a building tile names the model that
    /// stands in for a building by its id.
    let modelIDs: Set<String>
    /// The ids of landmark models (`id.hasPrefix("lmk_")`) in this tile.
    let landmarkModelIDs: Set<String>
    /// The tile feature ids (or raw OSM ids when no schema is supplied) of the
    /// map buildings the tile's models stand in for, by map tile zoom.
    let replacedBuildingIDs: [Int: Set<UInt64>]
    /// The tile feature ids replaced exclusively by landmark models in this
    /// tile, keyed by map tile zoom (used when the tile draws in
    /// `landmarksOnly` horizon mode).
    let landmarkReplacedBuildingIDs: [Int: Set<UInt64>]
    /// The bounds of the whole tile, in tile space.
    let boundsMinimum: SIMD3<Float>
    let boundsMaximum: SIMD3<Float>
    /// Lightweight per-model bounds and identifiers for 3D ray-picking.
    let pickableModels: [ModelTilePickableModel]
    /// The vertices' stored positions into tile space
    /// (`ModelTileContents.positionMatrix`): the first matrix a vertex of
    /// the tile takes.
    let positionMatrix: matrix_float4x4
    let vertexBuffer: MTLBuffer
    let indexBuffer: MTLBuffer
    /// Per-vertex 32-bit deterministic hash of each model's `id`, used in
    /// `ModelTile.metal` for deterministic per-model window cell lighting.
    let modelIdBuffer: MTLBuffer
    /// The array of the tile's textures, one layer per source atlas.
    let texture: MTLTexture
    /// What the tile holds on the GPU, the cost the store budgets by.
    let costInBytes: Int

    /// Whether a model id in the archive identifies an Endure landmark
    /// (100% of baked archive landmarks use the `"lmk_"` prefix; photo
    /// buildings use `"photo_"`).
    static func isLandmarkModelID(_ id: String) -> Bool {
        id.hasPrefix("lmk_")
    }

    /// Deterministic 32-bit FNV-1a hash of a model identifier string, used
    /// for stable per-model window cell hashing in `ModelTile.metal`.
    static func stableModelIdHash(_ id: String) -> UInt32 {
        var hash: UInt32 = 2_166_136_261
        for byte in id.utf8 {
            hash ^= UInt32(byte)
            hash &*= 16_777_619
        }
        return hash
    }

    /// Resolves the primary raw OSM element id for a decoded archive model:
    /// 1. First non-zero `replacedBuildings` entry at map tile zoom 15 (`element.id`).
    /// 2. Else first non-zero `replacedBuildings` entry at any zoom (`element.id`).
    /// 3. Else parses an embedded OSM id from `model.id` (`photo_osm_*`, `bm_*`,
    ///    `osm_{way|relation|node}_*`, `{way|relation|node}[_/]*`).
    static func resolvePrimaryOsmId(for model: ModelTileContents.Model) -> UInt64? {
        if let z15 = model.replacedBuildings.first(where: { $0.mapTileZoom == 15 && $0.element.id != 0 }) {
            return z15.element.id
        }
        if let anyZoom = model.replacedBuildings.first(where: { $0.element.id != 0 }) {
            return anyZoom.element.id
        }
        return parseModelOsmId(from: model.id)
    }

    /// Parses raw numeric OSM id from `"photo_osm_{way|relation|node}_(\d+)"`.
    static func parsePhotoOsmId(from modelId: String) -> UInt64? {
        let prefixes = ["photo_osm_way_", "photo_osm_relation_", "photo_osm_node_"]
        for prefix in prefixes where modelId.hasPrefix(prefix) {
            return parseLeadingNonZeroUInt64(modelId.dropFirst(prefix.count))
        }
        return nil
    }

    /// Parses raw numeric OSM id from archive model IDs across photo models,
    /// Barrelman models (`bm_*`), and ImmersiveMap OSM model IDs.
    static func parseModelOsmId(from modelId: String) -> UInt64? {
        if let photoId = parsePhotoOsmId(from: modelId) {
            return photoId
        }
        let prefixes = [
            "bm_osm_way_", "bm_osm_relation_", "bm_osm_node_",
            "bm_way_", "bm_relation_", "bm_node_",
            "osm_way_", "osm_relation_", "osm_node_",
            "way_", "relation_", "node_",
            "way/", "relation/", "node/",
            "bm_",
        ]
        for prefix in prefixes where modelId.hasPrefix(prefix) {
            let suffix = modelId.dropFirst(prefix.count)
            if let value = parseLeadingNonZeroUInt64(suffix) {
                return value
            }
        }
        return nil
    }

    private static func parseLeadingNonZeroUInt64(_ suffix: Substring) -> UInt64? {
        let digits = suffix.prefix(while: { $0 >= "0" && $0 <= "9" })
        guard digits.isEmpty == false else { return nil }
        // Reject partial alphanumeric prefixes like "bm_30stMary" while allowing
        // exact ids ("bm_12345") or delimited suffixes ("bm_12345_part1").
        let remainder = suffix.dropFirst(digits.count)
        if let next = remainder.first, next != "_" && next != "-" && next != "/" && next != "." {
            return nil
        }
        guard let value = UInt64(digits), value > 0 else { return nil }
        return value
    }

    /// Builds lightweight pickable model descriptors from decoded tile models.
    static func makePickableModels(from models: [ModelTileContents.Model]) -> [ModelTilePickableModel] {
        var result: [ModelTilePickableModel] = []
        result.reserveCapacity(models.count)
        for model in models where model.indexCount > 0 {
            result.append(ModelTilePickableModel(
                id: model.id,
                isLandmark: isLandmarkModelID(model.id),
                latitude: model.latitude,
                longitude: model.longitude,
                altitudeMeters: model.altitudeMeters,
                boundsMin: model.boundsMinimum,
                boundsMax: model.boundsMaximum,
                primaryOsmId: resolvePrimaryOsmId(for: model)
            ))
        }
        return result
    }

    /// Splits a tile's models (sorted by `firstIndex`) into coalesced index
    /// ranges for regular models vs. landmarks. Falls back to putting
    /// `0..<totalIndexCount` in `regular` if `models` is empty.
    static func partitionIndexRanges(models: [ModelTileContents.Model],
                                     totalIndexCount: Int) -> (regular: [Range<Int>], landmark: [Range<Int>]) {
        guard models.isEmpty == false else {
            return totalIndexCount > 0 ? ([0..<totalIndexCount], []) : ([], [])
        }
        var regular: [Range<Int>] = []
        var landmark: [Range<Int>] = []
        let sorted = models.sorted { $0.firstIndex < $1.firstIndex }
        for model in sorted {
            guard model.indexCount > 0 else { continue }
            let start = max(0, model.firstIndex)
            let end = min(totalIndexCount, start + model.indexCount)
            guard start < end else { continue }
            if isLandmarkModelID(model.id) {
                appendCoalesced(start..<end, to: &landmark)
            } else {
                appendCoalesced(start..<end, to: &regular)
            }
        }
        return (regular, landmark)
    }

    private static func appendCoalesced(_ range: Range<Int>, to ranges: inout [Range<Int>]) {
        if let last = ranges.last, last.upperBound >= range.lowerBound {
            ranges[ranges.count - 1] = last.lowerBound..<max(last.upperBound, range.upperBound)
        } else {
            ranges.append(range)
        }
    }

    /// Whether the device samples the textures a model tile carries. ASTC
    /// is on every Apple GPU, and absent from the Intel Macs' and from
    /// some simulators'.
    static func isSupported(device: MTLDevice) -> Bool {
        device.supportsFamily(.apple2)
    }

    /// How long a load from the tile's file may take before the bytes are
    /// copied from memory instead. A tile is a few megabytes and a healthy
    /// load ends in milliseconds, so this is reached only by a request the
    /// driver never answers.
    static let fileLoadTimeout: TimeInterval = 15

    /// Puts a decoded tile on the GPU and checks its geometry there.
    /// `data` is the bytes `contents` was decoded from.
    ///
    /// A tile from the disk cache comes with its file (`fileURL`): the
    /// vertex, index and texture blocks lie in it uncompressed and aligned,
    /// in the form the GPU takes, and the device's IO queue loads them from
    /// the file straight into the buffers and the texture, so the bulk of a
    /// tile never passes through the process's memory. `data` is then a
    /// mapping read only as far as the tables. A tile fresh from the
    /// archive is in memory already and is copied from there, as is a tile
    /// on a device without the IO queue (the simulator, a Mac without
    /// Metal 3), and one whose load from the file did not complete.
    static func make(contents: ModelTileContents,
                     data: Data,
                     fileURL: URL?,
                     device: MTLDevice,
                     schema: (any ImmersiveMapTileSchema)? = nil) async throws -> ModelTileMesh {
        guard let pixelFormat = Self.pixelFormat(blockEdge: contents.texture.blockEdge) else {
            throw ModelTileFormatError.malformed("the engine has no pixel format for ASTC \(contents.texture.blockEdge)x\(contents.texture.blockEdge)")
        }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = pixelFormat
        descriptor.width = contents.texture.width
        descriptor.height = contents.texture.height
        descriptor.arrayLength = contents.texture.layerCount
        descriptor.mipmapLevelCount = contents.texture.mipLevelCount
        descriptor.usage = [.shaderRead]
        // Shared memory is the GPU's own on the devices that have ASTC, so
        // the blocks are written once and no second copy is kept.
        descriptor.storageMode = .shared
        let modelIdByteCount = max(contents.vertexCount, 1) * MemoryLayout<UInt32>.stride
        guard contents.vertexRange.isEmpty == false,
              contents.indexRange.isEmpty == false,
              let vertexBuffer = device.makeBuffer(length: contents.vertexRange.count, options: .storageModeShared),
              let indexBuffer = device.makeBuffer(length: contents.indexRange.count, options: .storageModeShared),
              let modelIdBuffer = device.makeBuffer(length: modelIdByteCount, options: .storageModeShared),
              let texture = device.makeTexture(descriptor: descriptor) else {
            throw ModelTileMeshError.allocationFailed
        }
        let name = "ModelTile \(contents.tile.z)/\(contents.tile.x)/\(contents.tile.y)"
        vertexBuffer.label = "\(name) vertices"
        indexBuffer.label = "\(name) indices"
        modelIdBuffer.label = "\(name) modelIds"
        texture.label = "\(name) textures"

        var isLoaded = false
#if !targetEnvironment(simulator)
        if let fileURL, let queue = MetalIOCommandQueues.shared(for: device) {
            isLoaded = await load(contents: contents,
                                  from: fileURL,
                                  vertexBuffer: vertexBuffer,
                                  indexBuffer: indexBuffer,
                                  texture: texture,
                                  device: device,
                                  queue: queue)
        }
#endif
        if isLoaded == false {
            copy(contents: contents, from: data, vertexBuffer: vertexBuffer, indexBuffer: indexBuffer, texture: texture)
        }
        // Whichever way the blocks came, they are checked where the GPU
        // reads them.
        try contents.checkGeometry(vertices: UnsafeRawBufferPointer(start: vertexBuffer.contents(),
                                                                    count: contents.vertexRange.count),
                                   indices: UnsafeRawBufferPointer(start: indexBuffer.contents(),
                                                                   count: contents.indexRange.count))
        populateModelIdBuffer(modelIdBuffer, contents: contents, indexBuffer: indexBuffer)
        return ModelTileMesh(contents: contents,
                             vertexBuffer: vertexBuffer,
                             indexBuffer: indexBuffer,
                             modelIdBuffer: modelIdBuffer,
                             texture: texture,
                             schema: schema)
    }

    private static func populateModelIdBuffer(_ modelIdBuffer: MTLBuffer,
                                              contents: ModelTileContents,
                                              indexBuffer: MTLBuffer) {
        let vertexCount = contents.vertexCount
        guard vertexCount > 0 else { return }
        let dst = modelIdBuffer.contents().bindMemory(to: UInt32.self, capacity: vertexCount)
        let defaultHash = stableModelIdHash("\(contents.zoom)/\(contents.x)/\(contents.y)")
        for i in 0..<vertexCount {
            dst[i] = defaultHash
        }
        let indexPtr = indexBuffer.contents().bindMemory(to: UInt32.self, capacity: contents.indexCount)
        for model in contents.models {
            let hash = stableModelIdHash(model.id)
            if model.vertexCount > 0, model.firstVertex >= 0, model.firstVertex + model.vertexCount <= vertexCount {
                let end = model.firstVertex + model.vertexCount
                for v in model.firstVertex..<end {
                    dst[v] = hash
                }
            } else if model.indexCount > 0, model.firstIndex >= 0, model.firstIndex + model.indexCount <= contents.indexCount {
                let end = model.firstIndex + model.indexCount
                for idxPos in model.firstIndex..<end {
                    let v = Int(indexPtr[idxPos])
                    if v < vertexCount {
                        dst[v] = hash
                    }
                }
            }
        }
    }

    private init(contents: ModelTileContents,
                 vertexBuffer: MTLBuffer,
                 indexBuffer: MTLBuffer,
                 modelIdBuffer: MTLBuffer,
                 texture: MTLTexture,
                 schema: (any ImmersiveMapTileSchema)?) {
        self.tile = contents.tile
        self.vertexBuffer = vertexBuffer
        self.indexBuffer = indexBuffer
        self.modelIdBuffer = modelIdBuffer
        self.texture = texture
        self.costInBytes = contents.vertexRange.count + contents.indexRange.count + modelIdBuffer.length + contents.textureRange.count
        self.indexCount = contents.indexCount
        let partitioned = Self.partitionIndexRanges(models: contents.models, totalIndexCount: contents.indexCount)
        self.regularIndexRanges = partitioned.regular
        self.landmarkIndexRanges = partitioned.landmark
        self.boundsMinimum = contents.boundsMinimum
        self.boundsMaximum = contents.boundsMaximum
        self.pickableModels = Self.makePickableModels(from: contents.models)
        self.positionMatrix = contents.positionMatrix
        self.modelIDs = Set(contents.models.map(\.id))
        self.landmarkModelIDs = Set(contents.models.filter { Self.isLandmarkModelID($0.id) }.map(\.id))
        var replaced: [Int: Set<UInt64>] = [:]
        var landmarkReplaced: [Int: Set<UInt64>] = [:]
        for model in contents.models {
            let isLandmark = Self.isLandmarkModelID(model.id)
            for entry in model.replacedBuildings {
                let idValue: UInt64?
                if let schema {
                    let osmElement: ImmersiveMapOSMElement
                    switch entry.element {
                    case .node(let id): osmElement = .node(id)
                    case .way(let id): osmElement = .way(id)
                    case .relation(let id): osmElement = .relation(id)
                    }
                    idValue = schema.tileFeatureID(of: osmElement)
                } else {
                    idValue = entry.element.id != 0 ? entry.element.id : nil
                }
                if let idValue {
                    replaced[entry.mapTileZoom, default: []].insert(idValue)
                    if isLandmark {
                        landmarkReplaced[entry.mapTileZoom, default: []].insert(idValue)
                    }
                }
            }
        }
        self.replacedBuildingIDs = replaced
        self.landmarkReplacedBuildingIDs = landmarkReplaced
    }

    /// Each texture layer of each mip level with its place in the tile's
    /// bytes, in the order the texture block keeps them.
    private static func forEachTextureImage(of contents: ModelTileContents,
                                            _ body: (_ level: Int, _ layer: Int, _ size: MTLSize,
                                                     _ byteOffset: Int, _ bytesPerRow: Int, _ byteCount: Int) -> Void) {
        var offset = contents.textureRange.lowerBound
        for level in 0..<contents.texture.mipLevelCount {
            let layerByteCount = contents.texture.layerByteCount(level: level)
            let size = MTLSize(width: max(1, contents.texture.width >> level),
                               height: max(1, contents.texture.height >> level),
                               depth: 1)
            for layer in 0..<contents.texture.layerCount {
                body(level, layer, size, offset, contents.texture.bytesPerRow(level: level), layerByteCount)
                offset += layerByteCount
            }
        }
    }

    /// The blocks copied from the tile's bytes in memory.
    private static func copy(contents: ModelTileContents,
                             from data: Data,
                             vertexBuffer: MTLBuffer,
                             indexBuffer: MTLBuffer,
                             texture: MTLTexture) {
        data.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            vertexBuffer.contents().copyMemory(from: base + contents.vertexRange.lowerBound,
                                               byteCount: contents.vertexRange.count)
            indexBuffer.contents().copyMemory(from: base + contents.indexRange.lowerBound,
                                              byteCount: contents.indexRange.count)
            forEachTextureImage(of: contents) { level, layer, size, byteOffset, bytesPerRow, byteCount in
                texture.replace(region: MTLRegion(origin: MTLOrigin(x: 0, y: 0, z: 0), size: size),
                                mipmapLevel: level,
                                slice: layer,
                                withBytes: base + byteOffset,
                                bytesPerRow: bytesPerRow,
                                bytesPerImage: byteCount)
            }
        }
    }

#if !targetEnvironment(simulator)
    /// The blocks loaded from the tile's file by the device's IO queue, in
    /// one command buffer. False when the file could not be opened, the
    /// load ended in error, or the queue did not answer in time.
    private static func load(contents: ModelTileContents,
                             from fileURL: URL,
                             vertexBuffer: MTLBuffer,
                             indexBuffer: MTLBuffer,
                             texture: MTLTexture,
                             device: MTLDevice,
                             queue: MTLIOCommandQueue) async -> Bool {
        guard let fileHandle = try? device.makeIOFileHandle(url: fileURL) else {
            return false
        }
        let commandBuffer = queue.makeCommandBuffer()
        commandBuffer.load(vertexBuffer,
                           offset: 0,
                           size: contents.vertexRange.count,
                           sourceHandle: fileHandle,
                           sourceHandleOffset: contents.vertexRange.lowerBound)
        commandBuffer.load(indexBuffer,
                           offset: 0,
                           size: contents.indexRange.count,
                           sourceHandle: fileHandle,
                           sourceHandleOffset: contents.indexRange.lowerBound)
        forEachTextureImage(of: contents) { level, layer, size, byteOffset, bytesPerRow, byteCount in
            commandBuffer.load(texture,
                               slice: layer,
                               level: level,
                               size: size,
                               sourceBytesPerRow: bytesPerRow,
                               sourceBytesPerImage: byteCount,
                               destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                               sourceHandle: fileHandle,
                               sourceHandleOffset: byteOffset)
        }
        let completed: Bool? = await CallbackTimeout.await(seconds: fileLoadTimeout) { complete in
            commandBuffer.addCompletedHandler { completedBuffer in
                complete(completedBuffer.status == .complete)
            }
            commandBuffer.commit()
        }
        if completed == nil {
            // Best effort: the copy from memory that follows writes the
            // same bytes a late answer would.
            commandBuffer.tryCancel()
        }
        return completed == true
    }
#endif

    private static func pixelFormat(blockEdge: Int) -> MTLPixelFormat? {
        switch blockEdge {
        case 4: return .astc_4x4_ldr
        case 5: return .astc_5x5_ldr
        case 6: return .astc_6x6_ldr
        case 8: return .astc_8x8_ldr
        case 10: return .astc_10x10_ldr
        case 12: return .astc_12x12_ldr
        default: return nil
        }
    }
}
