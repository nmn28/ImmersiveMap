// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import CoreGraphics
import Foundation
import simd

// MARK: - Internal State Snapshots Read by EndureWorldRenderSubsystem

struct EndureProceduralBuildingTilePayload: Sendable {
    let key: String
    let tile: Tile
    let tileLat: Double
    let tileLng: Double
    let vertices: Data
    let opaqueIndices: Data
    let contactIndices: Data
    let buildingPickSpans: [EndureBuildingPickSpan]
    let buildingAnchors: [Float]
    let revision: UInt64

    init(key: String,
         tile: Tile,
         tileLat: Double,
         tileLng: Double,
         vertices: Data,
         opaqueIndices: Data,
         contactIndices: Data,
         buildingPickSpans: [EndureBuildingPickSpan],
         buildingAnchors: [Float] = [],
         revision: UInt64) {
        self.key = key
        self.tile = tile
        self.tileLat = tileLat
        self.tileLng = tileLng
        self.vertices = vertices
        self.opaqueIndices = opaqueIndices
        self.contactIndices = contactIndices
        self.buildingPickSpans = buildingPickSpans
        self.buildingAnchors = buildingAnchors
        self.revision = revision
    }
}

struct EndureWaterTilePayload: Sendable {
    let key: String
    let originLat: Double
    let originLng: Double
    let vertices: Data
    let indices: Data
    let bodyTypes: [String]
    let isDynamic: Bool
    let hasAnimatedWater: Bool
    let revision: UInt64

    init(key: String,
         originLat: Double,
         originLng: Double,
         vertices: Data,
         indices: Data,
         bodyTypes: [String],
         isDynamic: Bool,
         hasAnimatedWater: Bool = true,
         revision: UInt64) {
        self.key = key
        self.originLat = originLat
        self.originLng = originLng
        self.vertices = vertices
        self.indices = indices
        self.bodyTypes = bodyTypes
        self.isDynamic = isDynamic
        self.hasAnimatedWater = hasAnimatedWater
        self.revision = revision
    }
}

private func endureWaterTileHasAnimatedWater(vertices: Data, isDynamic: Bool) -> Bool {
    if isDynamic { return true }
    let stride = MemoryLayout<Float>.stride * 10
    guard vertices.count >= stride else { return false }
    return vertices.withUnsafeBytes { raw in
        let count = raw.count / stride
        for i in 0 ..< count {
            let matFloat = raw.loadUnaligned(fromByteOffset: i * stride + 36, as: Float.self)
            let matId = Int(max(matFloat, 0.0) + 0.5)
            if matId == 16 || matId == 17 || matId == 39 || matId == 40 || matId == 41 {
                return true
            }
        }
        return false
    }
}

struct EndureInstancedAssetPayload: Sendable {
    let assetId: String
    let vertices: Data
    let indices: Data
    let textureRGBA: Data?
    let textureSize: (Int, Int)?
    let revision: UInt64
}

struct EndureInstancedBatchPayload: Sendable {
    let batchKey: String
    let assetId: String
    let instances: [EndureInstanceInput]
    let revision: UInt64
}

struct EndureTextureUploadPayload: Sendable {
    let paletteRGBA: Data
    let paletteSize: (Int, Int)
    let facadeAtlasRGBA: Data
    let facadeSize: (Int, Int)
    let revision: UInt64
}

struct EndureKitPalettePayload: Sendable {
    let id: String
    let rgba: Data
    let width: Int
    let height: Int
    let revision: UInt64
}

struct EndureKitModulePayload: Sendable {
    enum Geometry: Sendable {
        case typed(vertices: [EndureKitVertex], stdIndices: [UInt32], nightIndices: [UInt32])
        case immKitPacked(data: Data, layout: EndureKitModuleBufferLayout)
        /// Validated uncompressed IMKT v2 module payload awaiting immediate GPU upload.
        /// Transitions to `.gpuResident` (0 retained CPU bytes) as soon as the render subsystem
        /// copies it into its 256-byte-aligned `MTLBuffer`.
        case immKitV2Raw(data: Data, vertexCount: Int, stdIndexCount: Int, nightIndexCount: Int)
        /// Module geometry is resident on the GPU `MTLBuffer`; zero CPU bytes retained here.
        case gpuResident
    }

    let key: String
    let paletteId: String
    let geometry: Geometry
    let revision: UInt64
}

struct LoadedImmKitPack: Sendable {
    let contents: ImmKitContents
    let data: Data
}

struct EndureKitTilePayload: Sendable {
    let tileKey: String
    let tileLat: Double
    let tileLng: Double
    let instances: [EndureKitTileInstance]
    let ranges: [EndureKitTileRange]
    let buildingPickSpans: [EndureBuildingPickSpan]
    let revision: UInt64

    init(tileKey: String,
         tileLat: Double,
         tileLng: Double,
         instances: [EndureKitTileInstance],
         ranges: [EndureKitTileRange],
         buildingPickSpans: [EndureBuildingPickSpan] = [],
         revision: UInt64) {
        self.tileKey = tileKey
        self.tileLat = tileLat
        self.tileLng = tileLng
        self.instances = instances
        self.ranges = ranges
        self.buildingPickSpans = buildingPickSpans
        self.revision = revision
    }
}

struct EndureUserLocationState: Equatable, Sendable {
    let coordinate: GeoCoordinate?
    let accuracyMeters: Double
    let headingDegrees: Double?
    let visible: Bool

    var isRenderable: Bool {
        visible && coordinate != nil
    }
}

/// Thread-safe snapshot of all Endure world content consumed by `EndureWorldRenderSubsystem`
/// and `EndureRasterOverlaySubsystem` on each frame.
struct EndureWorldSnapshot: Sendable {
    let environment: EndureEnvironmentSettings
    let weather: EndureWeatherSettings
    let textures: EndureTextureUploadPayload?
    let buildingTiles: [String: EndureProceduralBuildingTilePayload]
    let hiddenBuildingOsmIds: Set<UInt64>
    let highlightedBuildingSeed: Float
    let waterTiles: [String: EndureWaterTilePayload]
    let instancedAssets: [String: EndureInstancedAssetPayload]
    let instancedBatches: [String: EndureInstancedBatchPayload]
    let kitPalettes: [String: EndureKitPalettePayload]
    let kitModules: [String: EndureKitModulePayload]
    let kitTiles: [String: EndureKitTilePayload]
    let kitCpuPackBytes: UInt64
    let drapedRoutes: [EndureDrapedRoute]
    let drapedRoutesRevision: UInt64
    let overlayVolumes: [EndureOverlayVolume]
    let overlayVolumesRevision: UInt64
    let rasterOverlays: [EndureRasterOverlayConfig]
    let mvtRouteOverlays: [EndureMvtRouteOverlayConfig]
    let mvtRouteOverlaysRevision: UInt64
    let mvtRouteTileStore: EndureMvtRouteTileStore
    let userLocation: EndureUserLocationState?
    let isContinuousRenderingRequested: Bool
    let version: UInt64

    var hasRenderableContent: Bool {
        buildingTiles.isEmpty == false
            || waterTiles.isEmpty == false
            || instancedBatches.values.contains(where: { $0.instances.isEmpty == false })
            || kitTiles.values.contains(where: { $0.instances.isEmpty == false && $0.ranges.isEmpty == false })
            || drapedRoutes.isEmpty == false
            || overlayVolumes.isEmpty == false
            || weather.needsContinuousRendering
            || mvtRouteOverlays.contains(where: \.visible)
            || userLocation?.isRenderable == true
    }

    var hasAmbientAnimatedEffects: Bool {
        weather.needsContinuousRendering
            || environment.cloudCover > 0.01
            || waterTiles.values.contains(where: \.hasAnimatedWater)
            || instancedBatches.values.contains(where: { $0.instances.contains(where: \.hasWindFlex) })
    }

    var needsContinuousRendering: Bool {
        isContinuousRenderingRequested
    }
}

/// Separates full-rate continuous rendering (explicit avatar/replay animation)
/// from ambient animated effects (water tiles, clouds > 0.01, wind batches) that
/// tick at 20 fps while idle and auto-pause to 0 fps after 10 s idle.
struct EndureRenderPacingDemand: Equatable, Sendable {
    let wantsFullRateContinuous: Bool
    let wantsAmbientEffects: Bool
}

/// Internal protocol bridged by `ImmersiveMapEndureRuntime` into `RenderPersistentContext`.
protocol EndureRenderSource: AnyObject, Sendable {
    func currentEndureSnapshot() -> EndureWorldSnapshot?
    func currentNightFactor() -> Float
    func reportGpuMemoryBytes(_ bytes: Int)
    func reportGpuStats(_ stats: EndureGpuStats)
    func reportEvictedKitModuleKeys(_ evicted: [(key: String, revision: UInt64)])
    func reportUploadedKitModuleKeys(_ uploaded: [(key: String, revision: UInt64)])
    func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>)
    func recordPickFrameState(_ state: EndurePickFrameState)
    func requestOverlayFrame()
}

extension EndureRenderSource {
    func currentNightFactor() -> Float {
        currentEndureSnapshot()?.environment.nightFactor ?? 0
    }

    func reportGpuStats(_ stats: EndureGpuStats) {
        reportGpuMemoryBytes(stats.totalGpuBytes)
    }

    func reportEvictedKitModuleKeys(_ evicted: [(key: String, revision: UInt64)]) {}
    func reportUploadedKitModuleKeys(_ uploaded: [(key: String, revision: UInt64)]) {}
}

/// Empty fallback source used when no `ImmersiveMapEndureController` is attached.
final class EmptyEndureRenderSource: EndureRenderSource, @unchecked Sendable {
    func currentEndureSnapshot() -> EndureWorldSnapshot? { nil }
    func currentNightFactor() -> Float { 0 }
    func reportGpuMemoryBytes(_ bytes: Int) {}
    func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>) {}
    func recordPickFrameState(_ state: EndurePickFrameState) {}
    func requestOverlayFrame() {}
}

/// Per-frame camera + projection state recorded after each Endure update so
/// `ImmersiveMapEndureController.pick(at:viewportSize:)` resolves rays accurately.
struct EndurePickFrameState: Sendable {
    let projectionView: simd_float4x4
    let inverseProjectionView: simd_float4x4
    let cameraEyeWorld: SIMD3<Float>
    let flatRenderPan: SIMD2<Double>
    let renderMapSize: Double
    let isFlatMode: Bool
    let planningZoom: Double
    let reliefDatumMetres: Float
    let reliefStrength: Float
    let reliefUnitsPerMetre: Float
    let buildingUpperLiftsByTile: [String: [Float]]
    let kitLiftsByTile: [String: [Float]]
    let activeKitTileKeys: Set<String>?
    let propGroundMetersByBatch: [String: [Float]]
    let drawnArchiveModelTiles: [DrawnArchiveModelTile]
    let archiveModelFootprints: ArchiveModelFootprintIndex

    init(projectionView: simd_float4x4,
         inverseProjectionView: simd_float4x4,
         cameraEyeWorld: SIMD3<Float>,
         flatRenderPan: SIMD2<Double>,
         renderMapSize: Double,
         isFlatMode: Bool,
         planningZoom: Double = 16.0,
         reliefDatumMetres: Float,
         reliefStrength: Float,
         reliefUnitsPerMetre: Float,
         buildingUpperLiftsByTile: [String: [Float]] = [:],
         kitLiftsByTile: [String: [Float]] = [:],
         activeKitTileKeys: Set<String>? = nil,
         propGroundMetersByBatch: [String: [Float]] = [:],
         drawnArchiveModelTiles: [DrawnArchiveModelTile] = [],
         archiveModelFootprints: ArchiveModelFootprintIndex = .empty) {
        self.projectionView = projectionView
        self.inverseProjectionView = inverseProjectionView
        self.cameraEyeWorld = cameraEyeWorld
        self.flatRenderPan = flatRenderPan
        self.renderMapSize = renderMapSize
        self.isFlatMode = isFlatMode
        self.planningZoom = planningZoom
        self.reliefDatumMetres = reliefDatumMetres
        self.reliefStrength = reliefStrength
        self.reliefUnitsPerMetre = reliefUnitsPerMetre
        self.buildingUpperLiftsByTile = buildingUpperLiftsByTile
        self.kitLiftsByTile = kitLiftsByTile
        self.activeKitTileKeys = activeKitTileKeys
        self.propGroundMetersByBatch = propGroundMetersByBatch
        self.drawnArchiveModelTiles = drawnArchiveModelTiles
        self.archiveModelFootprints = archiveModelFootprints
    }
}

// MARK: - Public Controller

/// Thread-safe backing box for `ImmersiveMapEndureController` so render-thread
/// readers (`EndureRenderSource`) and `@MainActor` mutators share state cleanly
/// under Swift 6 strict concurrency.
private final class EndureControllerStateBox: @unchecked Sendable {
    private let lock = NSLock()
    private var environment: EndureEnvironmentSettings = .default
    private var weather: EndureWeatherSettings = .clear
    private var textures: EndureTextureUploadPayload?
    private var buildingTiles: [String: EndureProceduralBuildingTilePayload] = [:]
    private var hiddenBuildingOsmIds: Set<UInt64> = []
    private var highlightedBuildingSeed: Float = -1
    private var waterTiles: [String: EndureWaterTilePayload] = [:]
    private var instancedAssets: [String: EndureInstancedAssetPayload] = [:]
    private var instancedBatches: [String: EndureInstancedBatchPayload] = [:]
    private var kitPalettes: [String: EndureKitPalettePayload] = [:]
    private var kitModules: [String: EndureKitModulePayload] = [:]
    private var kitTiles: [String: EndureKitTilePayload] = [:]
    private var immKitPacks: [String: LoadedImmKitPack] = [:]
    private var drapedRoutes: [EndureDrapedRoute] = []
    private var drapedRoutesRevision: UInt64 = 0
    private var overlayVolumes: [EndureOverlayVolume] = []
    private var overlayVolumesRevision: UInt64 = 0
    private var rasterOverlays: [EndureRasterOverlayConfig] = []
    private var mvtRouteOverlays: [EndureMvtRouteOverlayConfig] = []
    private var mvtRouteOverlaysRevision: UInt64 = 0
    let mvtRouteTileStore = EndureMvtRouteTileStore()
    private var userLocation: EndureUserLocationState?
    private var continuousRenderingEnabled: Bool = false
    private var revisionCounter: UInt64 = 0
    private var snapshotVersion: UInt64 = 0
    private var cachedSnapshot: EndureWorldSnapshot?
    private var cachedSnapshotVersion: UInt64 = .max
    private var reportedGpuBytes: Int = 0
    private var reportedGpuStats: EndureGpuStats = .zero
    private var modelArchiveReplacedOsmIds: Set<UInt64> = []
    private var latestPickFrameState: EndurePickFrameState?

    func withLock<R>(_ body: (EndureControllerStateBox) -> R) -> R {
        lock.lock()
        defer { lock.unlock() }
        return body(self)
    }

    var currentGpuBytes: Int { lock.withLock { reportedGpuBytes } }
    var currentGpuStats: EndureGpuStats { lock.withLock { reportedGpuStats } }
    var currentReplacedOsmIds: Set<UInt64> { lock.withLock { modelArchiveReplacedOsmIds } }
    var currentNightFactor: Float { lock.withLock { environment.nightFactor } }

    private var hasWindBatchesLocked: Bool {
        instancedBatches.values.contains { batch in
            batch.instances.contains(where: \.hasWindFlex)
        }
    }

    private var hasAmbientEffectsLocked: Bool {
        waterTiles.values.contains(where: \.hasAnimatedWater)
            || weather.needsContinuousRendering
            || environment.cloudCover > 0.01
            || hasWindBatchesLocked
    }

    private var renderPacingDemandLocked: EndureRenderPacingDemand {
        EndureRenderPacingDemand(
            wantsFullRateContinuous: continuousRenderingEnabled,
            wantsAmbientEffects: hasAmbientEffectsLocked
        )
    }

    func setEnvironment(_ settings: EndureEnvironmentSettings) -> EndureRenderPacingDemand {
        lock.withLock {
            environment = settings
            if settings.highlightSeed >= 0 || settings.highlightSeed < -1.5 {
                highlightedBuildingSeed = settings.highlightSeed
            }
            snapshotVersion &+= 1
            return renderPacingDemandLocked
        }
    }

    func setWeather(_ settings: EndureWeatherSettings) -> EndureRenderPacingDemand {
        lock.withLock {
            weather = settings
            snapshotVersion &+= 1
            return renderPacingDemandLocked
        }
    }

    func setContinuousRendering(_ enabled: Bool) -> EndureRenderPacingDemand {
        lock.withLock {
            continuousRenderingEnabled = enabled
            snapshotVersion &+= 1
            return renderPacingDemandLocked
        }
    }

    func setTextures(paletteRGBA: Data, paletteSize: (Int, Int), facadeAtlasRGBA: Data, facadeSize: (Int, Int)) {
        lock.withLock {
            revisionCounter &+= 1
            textures = EndureTextureUploadPayload(paletteRGBA: paletteRGBA,
                                                  paletteSize: paletteSize,
                                                  facadeAtlasRGBA: facadeAtlasRGBA,
                                                  facadeSize: facadeSize,
                                                  revision: revisionCounter)
            snapshotVersion &+= 1
        }
    }

    func upsertBuildingTile(key: String,
                            tile: Tile,
                            tileLat: Double,
                            tileLng: Double,
                            vertices: Data,
                            opaqueIndices: Data,
                            contactIndices: Data,
                            buildingPickSpans: [EndureBuildingPickSpan],
                            buildingAnchors: [Float] = []) {
        lock.withLock {
            revisionCounter &+= 1
            buildingTiles[key] = EndureProceduralBuildingTilePayload(
                key: key,
                tile: tile,
                tileLat: tileLat,
                tileLng: tileLng,
                vertices: vertices,
                opaqueIndices: opaqueIndices,
                contactIndices: contactIndices,
                buildingPickSpans: buildingPickSpans,
                buildingAnchors: buildingAnchors,
                revision: revisionCounter
            )
            snapshotVersion &+= 1
        }
    }

    func removeBuildingTile(key: String) -> Bool {
        lock.withLock {
            let existed = buildingTiles.removeValue(forKey: key) != nil
            if existed { snapshotVersion &+= 1 }
            return existed
        }
    }

    func setHiddenBuildingOsmIds(_ ids: Set<UInt64>) -> Bool {
        lock.withLock {
            guard hiddenBuildingOsmIds != ids else { return false }
            hiddenBuildingOsmIds = ids
            snapshotVersion &+= 1
            return true
        }
    }

    func setHighlightedBuildingSeed(_ seed: Float) -> Bool {
        lock.withLock {
            guard highlightedBuildingSeed != seed else { return false }
            highlightedBuildingSeed = seed
            snapshotVersion &+= 1
            return true
        }
    }

    func upsertWaterTile(key: String,
                         originLat: Double,
                         originLng: Double,
                         vertices: Data,
                         indices: Data,
                         bodyTypes: [String],
                         isDynamic: Bool) -> EndureRenderPacingDemand {
        lock.withLock {
            revisionCounter &+= 1
            if isDynamic && (vertices.isEmpty || indices.isEmpty) {
                waterTiles.removeValue(forKey: key)
            } else {
                waterTiles[key] = EndureWaterTilePayload(
                    key: key,
                    originLat: originLat,
                    originLng: originLng,
                    vertices: vertices,
                    indices: indices,
                    bodyTypes: bodyTypes,
                    isDynamic: isDynamic,
                    hasAnimatedWater: endureWaterTileHasAnimatedWater(vertices: vertices, isDynamic: isDynamic),
                    revision: revisionCounter
                )
            }
            snapshotVersion &+= 1
            return renderPacingDemandLocked
        }
    }

    func removeWaterTile(key: String) -> (removed: Bool, pacingDemand: EndureRenderPacingDemand) {
        lock.withLock {
            let existed = waterTiles.removeValue(forKey: key) != nil
            if existed { snapshotVersion &+= 1 }
            return (existed, renderPacingDemandLocked)
        }
    }

    func registerInstancedAsset(assetId: String,
                                vertices: Data,
                                indices: Data,
                                textureRGBA: Data?,
                                textureSize: (Int, Int)?) {
        lock.withLock {
            revisionCounter &+= 1
            instancedAssets[assetId] = EndureInstancedAssetPayload(
                assetId: assetId,
                vertices: vertices,
                indices: indices,
                textureRGBA: textureRGBA,
                textureSize: textureSize,
                revision: revisionCounter
            )
            snapshotVersion &+= 1
        }
    }

    func setInstancedBatch(batchKey: String,
                           assetId: String,
                           instances: [EndureInstanceInput]) -> EndureRenderPacingDemand {
        lock.withLock {
            revisionCounter &+= 1
            instancedBatches[batchKey] = EndureInstancedBatchPayload(
                batchKey: batchKey,
                assetId: assetId,
                instances: instances,
                revision: revisionCounter
            )
            snapshotVersion &+= 1
            return renderPacingDemandLocked
        }
    }

    func removeInstancedBatch(batchKey: String) -> (removed: Bool, pacingDemand: EndureRenderPacingDemand) {
        lock.withLock {
            let existed = instancedBatches.removeValue(forKey: batchKey) != nil
            if existed { snapshotVersion &+= 1 }
            return (existed, renderPacingDemandLocked)
        }
    }

    // MARK: - Tree-Pattern Kit Palettes, Modules & Per-Tile Instances

    func setKitPalette(id: String, rgba: Data, width: Int, height: Int) {
        lock.withLock {
            revisionCounter &+= 1
            kitPalettes[id] = EndureKitPalettePayload(
                id: id,
                rgba: rgba,
                width: width,
                height: height,
                revision: revisionCounter
            )
            snapshotVersion &+= 1
        }
    }

    func registerKitModule(key: String,
                           paletteId: String,
                           vertices: [EndureKitVertex],
                           stdIndices: [UInt32],
                           nightIndices: [UInt32]) {
        lock.withLock {
            revisionCounter &+= 1
            kitModules[key] = EndureKitModulePayload(
                key: key,
                paletteId: paletteId,
                geometry: .typed(vertices: vertices, stdIndices: stdIndices, nightIndices: nightIndices),
                revision: revisionCounter
            )
            snapshotVersion &+= 1
        }
    }

    func loadKitPackImmKit(packName: String, data: Data) throws -> Int {
        let contents = try ImmKitContents.read(data)
        let count = contents.modules.count
        lock.withLock {
            immKitPacks[packName] = LoadedImmKitPack(contents: contents, data: data)
            cachedSnapshot = nil
            cachedSnapshotVersion = .max
        }
        return count
    }

    func hasKitPackImmKit(packName: String) -> Bool {
        lock.withLock { immKitPacks[packName] != nil }
    }

    func registerKitModuleFromImmKit(packName: String,
                                     moduleId: String,
                                     moduleKey: String,
                                     paletteId: String) -> Bool {
        let lookup: (Data, ImmKitModuleEntry)? = lock.withLock {
            guard let pack = immKitPacks[packName],
                  let entry = pack.contents.module(id: moduleId) else {
                return nil
            }
            return (pack.data, entry)
        }
        guard let (packData, entry) = lookup,
              let packed = EndureKitModuleBufferLayout.packRawBytes(immKitData: packData, entry: entry) else {
            return false
        }
        lock.withLock {
            revisionCounter &+= 1
            kitModules[moduleKey] = EndureKitModulePayload(
                key: moduleKey,
                paletteId: paletteId,
                geometry: .immKitPacked(data: packed.data, layout: packed.layout),
                revision: revisionCounter
            )
            snapshotVersion &+= 1
        }
        return true
    }

    func unloadKitPackImmKit(packName: String) {
        lock.withLock {
            _ = immKitPacks.removeValue(forKey: packName)
            cachedSnapshot = nil
            cachedSnapshotVersion = .max
        }
    }

    func registerKitModuleImmKitV2Chunk(moduleKey: String,
                                        paletteId: String,
                                        vertexCount: Int,
                                        stdIndexCount: Int,
                                        nightIndexCount: Int,
                                        codec: ImmKitV2Codec,
                                        chunkData: Data) throws -> Bool {
        let rawPayload = try decodeImmKitV2Chunk(
            vertexCount: vertexCount,
            stdIndexCount: stdIndexCount,
            nightIndexCount: nightIndexCount,
            codec: codec,
            chunkData: chunkData
        )
        lock.withLock {
            revisionCounter &+= 1
            kitModules[moduleKey] = EndureKitModulePayload(
                key: moduleKey,
                paletteId: paletteId,
                geometry: .immKitV2Raw(
                    data: rawPayload,
                    vertexCount: vertexCount,
                    stdIndexCount: stdIndexCount,
                    nightIndexCount: nightIndexCount
                ),
                revision: revisionCounter
            )
            snapshotVersion &+= 1
        }
        return true
    }

    func markKitModulesGpuResident(_ uploaded: [(key: String, revision: UInt64)]) {
        guard uploaded.isEmpty == false else { return }
        lock.withLock {
            var changed = false
            for item in uploaded {
                if let current = kitModules[item.key], current.revision == item.revision {
                    kitModules[item.key] = EndureKitModulePayload(
                        key: current.key,
                        paletteId: current.paletteId,
                        geometry: .gpuResident,
                        revision: current.revision
                    )
                    changed = true
                }
            }
            if changed {
                cachedSnapshot = nil
                cachedSnapshotVersion = .max
            }
        }
    }

    func hasKitModule(key: String) -> Bool {
        lock.withLock { kitModules[key] != nil }
    }

    func evictKitModules(_ evicted: [(key: String, revision: UInt64)]) {
        guard evicted.isEmpty == false else { return }
        lock.withLock {
            var changed = false
            for item in evicted {
                if let current = kitModules[item.key], current.revision == item.revision {
                    kitModules.removeValue(forKey: item.key)
                    changed = true
                }
            }
            if changed {
                cachedSnapshot = nil
                cachedSnapshotVersion = .max
            }
        }
    }

    func upsertKitTileInstances(tileKey: String,
                                tileLat: Double,
                                tileLng: Double,
                                instances: [EndureKitTileInstance],
                                ranges: [EndureKitTileRange],
                                buildingPickSpans: [EndureBuildingPickSpan] = []) {
        lock.withLock {
            revisionCounter &+= 1
            if instances.isEmpty || ranges.isEmpty {
                kitTiles.removeValue(forKey: tileKey)
            } else {
                kitTiles[tileKey] = EndureKitTilePayload(
                    tileKey: tileKey,
                    tileLat: tileLat,
                    tileLng: tileLng,
                    instances: instances,
                    ranges: ranges,
                    buildingPickSpans: buildingPickSpans,
                    revision: revisionCounter
                )
            }
            snapshotVersion &+= 1
        }
    }

    func removeKitTileInstances(tileKey: String) -> Bool {
        lock.withLock {
            let existed = kitTiles.removeValue(forKey: tileKey) != nil
            if existed { snapshotVersion &+= 1 }
            return existed
        }
    }

    func clearKitTileInstances() -> Bool {
        lock.withLock {
            guard kitTiles.isEmpty == false else { return false }
            kitTiles.removeAll()
            snapshotVersion &+= 1
            return true
        }
    }

    func setDrapedRoutes(_ routes: [EndureDrapedRoute]) {
        lock.withLock {
            revisionCounter &+= 1
            drapedRoutes = routes
            drapedRoutesRevision = revisionCounter
            snapshotVersion &+= 1
        }
    }

    func setOverlayVolumes(_ volumes: [EndureOverlayVolume]) {
        lock.withLock {
            revisionCounter &+= 1
            overlayVolumes = volumes
            overlayVolumesRevision = revisionCounter
            snapshotVersion &+= 1
        }
    }

    func setRasterOverlay(_ config: EndureRasterOverlayConfig) {
        lock.withLock {
            if let idx = rasterOverlays.firstIndex(where: { $0.id == config.id }) {
                rasterOverlays[idx] = config
            } else {
                rasterOverlays.append(config)
            }
            snapshotVersion &+= 1
        }
    }

    func removeRasterOverlay(id: String) -> Bool {
        lock.withLock {
            let before = rasterOverlays.count
            rasterOverlays.removeAll { $0.id == id }
            if rasterOverlays.count != before {
                snapshotVersion &+= 1
                return true
            }
            return false
        }
    }

    func setMvtRouteOverlay(id: String,
                            urlTemplate: String,
                            sourceLayer: String,
                            minZoom: Int,
                            maxZoom: Int,
                            visible: Bool,
                            filterActivityTypes: Set<String>?,
                            selectedRouteIds: Set<String>) {
        lock.withLock {
            let existingNonce = mvtRouteOverlays.first(where: { $0.id == id })?.refreshNonce ?? 0
            let config = EndureMvtRouteOverlayConfig(
                id: id,
                urlTemplate: urlTemplate,
                sourceLayer: sourceLayer,
                minZoom: minZoom,
                maxZoom: maxZoom,
                visible: visible,
                filterActivityTypes: filterActivityTypes,
                selectedRouteIds: selectedRouteIds,
                refreshNonce: existingNonce
            )
            if let idx = mvtRouteOverlays.firstIndex(where: { $0.id == id }) {
                mvtRouteOverlays[idx] = config
            } else {
                mvtRouteOverlays.append(config)
            }
            revisionCounter &+= 1
            mvtRouteOverlaysRevision = revisionCounter
            snapshotVersion &+= 1
        }
    }

    func refreshMvtRouteOverlay(id: String) -> Bool {
        var didFind = false
        lock.withLock {
            if let idx = mvtRouteOverlays.firstIndex(where: { $0.id == id }) {
                let old = mvtRouteOverlays[idx]
                mvtRouteOverlays[idx] = EndureMvtRouteOverlayConfig(
                    id: old.id,
                    urlTemplate: old.urlTemplate,
                    sourceLayer: old.sourceLayer,
                    minZoom: old.minZoom,
                    maxZoom: old.maxZoom,
                    visible: old.visible,
                    filterActivityTypes: old.filterActivityTypes,
                    selectedRouteIds: old.selectedRouteIds,
                    refreshNonce: old.refreshNonce &+ 1
                )
                revisionCounter &+= 1
                mvtRouteOverlaysRevision = revisionCounter
                snapshotVersion &+= 1
                didFind = true
            }
        }
        mvtRouteTileStore.invalidate(overlayId: id)
        return didFind
    }

    func mvtPickInputs() -> (EndurePickFrameState?, [EndureMvtRouteOverlayConfig]) {
        lock.withLock {
            (latestPickFrameState, mvtRouteOverlays)
        }
    }

    func setUserLocation(_ state: EndureUserLocationState) {
        lock.withLock {
            userLocation = state
            snapshotVersion &+= 1
        }
    }

    func pickInputs() -> (EndurePickFrameState?,
                          [String: EndureInstancedBatchPayload],
                          [String: EndureProceduralBuildingTilePayload],
                          [String: EndureKitTilePayload],
                          [String: EndureWaterTilePayload]) {
        lock.withLock {
            (latestPickFrameState, instancedBatches, buildingTiles, kitTiles, waterTiles)
        }
    }

    func attachSnapshot() -> (EndureEnvironmentSettings, EndureRenderPacingDemand) {
        lock.withLock {
            (environment, renderPacingDemandLocked)
        }
    }

    func clearAllResources() -> EndureRenderPacingDemand {
        lock.withLock {
            environment = .default
            weather = .clear
            textures = nil
            buildingTiles.removeAll()
            hiddenBuildingOsmIds.removeAll()
            highlightedBuildingSeed = -1
            waterTiles.removeAll()
            instancedAssets.removeAll()
            instancedBatches.removeAll()
            kitPalettes.removeAll()
            kitModules.removeAll()
            kitTiles.removeAll()
            immKitPacks.removeAll()
            drapedRoutes.removeAll()
            revisionCounter &+= 1
            drapedRoutesRevision = revisionCounter
            overlayVolumes.removeAll()
            overlayVolumesRevision = revisionCounter
            rasterOverlays.removeAll()
            mvtRouteOverlays.removeAll()
            mvtRouteOverlaysRevision = revisionCounter
            userLocation = nil
            continuousRenderingEnabled = false
            modelArchiveReplacedOsmIds.removeAll()
            latestPickFrameState = nil
            snapshotVersion &+= 1
            return renderPacingDemandLocked
        }
    }

    func makeSnapshot() -> EndureWorldSnapshot {
        lock.withLock {
            if let cached = cachedSnapshot, cachedSnapshotVersion == snapshotVersion {
                return cached
            }
            let cpuPackBytes = immKitPacks.values.reduce(UInt64(0)) { $0 &+ UInt64($1.data.count) }
            let snap = EndureWorldSnapshot(
                environment: environment,
                weather: weather,
                textures: textures,
                buildingTiles: buildingTiles,
                hiddenBuildingOsmIds: hiddenBuildingOsmIds,
                highlightedBuildingSeed: highlightedBuildingSeed,
                waterTiles: waterTiles,
                instancedAssets: instancedAssets,
                instancedBatches: instancedBatches,
                kitPalettes: kitPalettes,
                kitModules: kitModules,
                kitTiles: kitTiles,
                kitCpuPackBytes: cpuPackBytes,
                drapedRoutes: drapedRoutes,
                drapedRoutesRevision: drapedRoutesRevision,
                overlayVolumes: overlayVolumes,
                overlayVolumesRevision: overlayVolumesRevision,
                rasterOverlays: rasterOverlays,
                mvtRouteOverlays: mvtRouteOverlays,
                mvtRouteOverlaysRevision: mvtRouteOverlaysRevision,
                mvtRouteTileStore: mvtRouteTileStore,
                userLocation: userLocation,
                isContinuousRenderingRequested: continuousRenderingEnabled,
                version: snapshotVersion
            )
            cachedSnapshot = snap
            cachedSnapshotVersion = snapshotVersion
            return snap
        }
    }

    func updateGpuBytes(_ bytes: Int) {
        lock.withLock { reportedGpuBytes = bytes }
    }

    func updateGpuStats(_ stats: EndureGpuStats) {
        lock.withLock {
            reportedGpuStats = stats
            reportedGpuBytes = stats.totalGpuBytes
        }
    }

    func updatePickFrameState(_ state: EndurePickFrameState) {
        lock.withLock { latestPickFrameState = state }
    }

    func updateReplacedOsmIds(_ ids: Set<UInt64>) -> Bool {
        lock.withLock {
            guard modelArchiveReplacedOsmIds != ids else { return false }
            modelArchiveReplacedOsmIds = ids
            return true
        }
    }
}

/// Public `@MainActor` controller owning the native Metal Endure 3D World Subsystems:
/// procedural buildings, contact shadows, instanced kits/trees/landmarks, 4-regime water
/// and seasonal ice, GPU weather particles/clouds/lightning, terrain-draped routes,
/// wildfire/AQI/smoke overlay volumes, and unified ray-picking.
///
/// Attach to a map view via `.endureController(_:)`.
@MainActor
public final class ImmersiveMapEndureController {
    private let stateBox = EndureControllerStateBox()

    /// Invoked on the main thread when the set of OSM building IDs replaced by
    /// `ModelArchive` tiles changes, allowing the host app to hide matching
    /// procedural buildings and props atomically.
    public var onReplacedBuildingIdsChanged: ((Set<UInt64>) -> Void)?

    /// Invoked on the main thread right before each ProMotion-paced render frame
    /// with the frame's `targetPresentationTimestamp` (seconds), allowing smooth
    /// avatar/replay/water animation without external Timer jitter.
    public var onBeforeFrame: ((Double) -> Void)? {
        didSet {
            onBeforeFrameChanged?(onBeforeFrame)
        }
    }

    // Internal runtime hooks (owner-scoped so view reuse never detaches a newer view).
    private weak var runtimeOwner: AnyObject?
    private var onStateChanged: (() -> Void)?
    private var onEnvironmentChanged: ((EndureEnvironmentSettings) -> Void)?
    private var onRenderPacingChanged: ((EndureRenderPacingDemand) -> Void)?
    private var onBeforeFrameChanged: ((((Double) -> Void)?) -> Void)?
    private var elevationSampler: ((Double, Double) -> Double?)?
    private var sceneModelHitTester: ((CGPoint, CGSize) -> (id: UInt64, coordinate: GeoCoordinate)?)?
    private var renderDiagnosticsProvider: (() -> ImmersiveMapRenderDiagnostics?)?

    public init() {}

    // MARK: - Telemetry & ModelArchive Queries

    /// Total GPU memory currently allocated across Endure building, water,
    /// instanced, kit, route, volume, and texture buffers.
    public var totalGpuBytes: Int {
        stateBox.currentGpuBytes
    }

    /// Separate GPU memory breakdown across buildings/water vs kit palettes/modules/tiles.
    public var gpuStats: EndureGpuStats {
        stateBox.currentGpuStats
    }

    /// GPU bytes used by procedural buildings, water, T3 instanced props, routes,
    /// volumes, and building textures — isolated from pack-building kit budgets so
    /// kits never trigger building tile eviction.
    public func buildingAndWaterGpuBytes() -> Int {
        stateBox.currentGpuStats.buildingAndWaterGpuBytes
    }

    /// Returns the latest set of OSM building IDs currently replaced by loaded
    /// `ModelArchive` tiles.
    public func currentModelArchiveReplacedOsmIds() -> Set<UInt64> {
        stateBox.currentReplacedOsmIds
    }

    /// Returns the live render-loop 3-tier policy state and GPU buffer/texture/frame
    /// counters from the attached map view, or nil when not attached to a view.
    public func renderDiagnostics() -> ImmersiveMapRenderDiagnostics? {
        renderDiagnosticsProvider?()
    }

    /// Releases all CPU-side tiles, meshes, textures, routes, overlays, and resets
    /// continuous/ambient rendering demands.
    public func clearAllResources() {
        let demand = stateBox.clearAllResources()
        onRenderPacingChanged?(demand)
        notifyStateChanged()
    }

    // MARK: - Environment & Weather

    /// Updates Metal `EndureEnvironmentUniforms` and synchronizes the engine's
    /// `SceneSettings` sun direction, fog/haze, sky/horizon, and stars.
    public func setEnvironment(_ settings: EndureEnvironmentSettings) {
        let demand = stateBox.setEnvironment(settings)
        onEnvironmentChanged?(settings)
        onRenderPacingChanged?(demand)
        notifyStateChanged()
    }

    /// Updates weather particles, cloud strata, and lightning. Activates 20 fps
    /// ambient rendering while active (pausing to 0 fps after 10 s idle) and drops
    /// immediately to 0 fps when clear.
    public func setWeather(_ settings: EndureWeatherSettings) {
        let demand = stateBox.setWeather(settings)
        onRenderPacingChanged?(demand)
        notifyStateChanged()
    }

    /// Enables or disables full-rate ProMotion-paced continuous rendering on the
    /// attached `ImmersiveMapRenderDriver` (for active avatar or replay animation).
    public func setContinuousRendering(_ enabled: Bool) {
        let demand = stateBox.setContinuousRendering(enabled)
        onRenderPacingChanged?(demand)
        notifyStateChanged()
    }

    // MARK: - Procedural Buildings

    public func setProceduralBuildingTextures(paletteRGBA: Data,
                                              paletteSize: (Int, Int),
                                              facadeAtlasRGBA: Data,
                                              facadeSize: (Int, Int)) {
        stateBox.setTextures(paletteRGBA: paletteRGBA,
                             paletteSize: paletteSize,
                             facadeAtlasRGBA: facadeAtlasRGBA,
                             facadeSize: facadeSize)
        notifyStateChanged()
    }

    /// Most recent procedural building buffer validation error (set when a legacy
    /// 48-byte v1 or otherwise invalid vertex/index buffer is rejected).
    public private(set) var lastBuildingBufferError: EndureBuildingBufferError?

    /// Validated throwing upload for procedural building tiles. Strictly enforces
    /// the 56-byte `EndureBuildingVertex` (v2) layout and throws
    /// `EndureBuildingBufferError` loudly on legacy v1 or wrong-stride buffers.
    public func upsertProceduralBuildingTileValidated(key: String,
                                                      tileZ: Int,
                                                      tileX: Int,
                                                      tileY: Int,
                                                      tileLat: Double,
                                                      tileLng: Double,
                                                      vertices: Data,
                                                      opaqueIndices: Data,
                                                      contactIndices: Data,
                                                      buildingPickSpans: [EndureBuildingPickSpan],
                                                      buildingAnchors: [Float] = []) throws {
        do {
            try EndureBuildingVertex.validateBuffers(vertices: vertices,
                                                     opaqueIndices: opaqueIndices,
                                                     contactIndices: contactIndices)
        } catch let error as EndureBuildingBufferError {
            lastBuildingBufferError = error
            fputs("[ImmersiveMap][ERROR] Rejected procedural building tile '\(key)': \(error.localizedDescription)\n", stderr)
            throw error
        }
        stateBox.upsertBuildingTile(key: key,
                                    tile: Tile(x: tileX, y: tileY, z: tileZ),
                                    tileLat: tileLat,
                                    tileLng: tileLng,
                                    vertices: vertices,
                                    opaqueIndices: opaqueIndices,
                                    contactIndices: contactIndices,
                                    buildingPickSpans: buildingPickSpans,
                                    buildingAnchors: buildingAnchors)
        notifyStateChanged()
    }

    public func upsertProceduralBuildingTile(key: String,
                                             tileZ: Int,
                                             tileX: Int,
                                             tileY: Int,
                                             tileLat: Double,
                                             tileLng: Double,
                                             vertices: Data,
                                             opaqueIndices: Data,
                                             contactIndices: Data,
                                             buildingPickSpans: [EndureBuildingPickSpan],
                                             buildingAnchors: [Float] = []) {
        do {
            try upsertProceduralBuildingTileValidated(key: key,
                                                      tileZ: tileZ,
                                                      tileX: tileX,
                                                      tileY: tileY,
                                                      tileLat: tileLat,
                                                      tileLng: tileLng,
                                                      vertices: vertices,
                                                      opaqueIndices: opaqueIndices,
                                                      contactIndices: contactIndices,
                                                      buildingPickSpans: buildingPickSpans,
                                                      buildingAnchors: buildingAnchors)
        } catch {
            // Error already recorded in `lastBuildingBufferError` and logged loudly to stderr;
            // invalid/v1 buffer is rejected without uploading or fabricating wallUv.
        }
    }

    public func removeProceduralBuildingTile(key: String) {
        if stateBox.removeBuildingTile(key: key) {
            notifyStateChanged()
        }
    }

    public func setHiddenBuildingOsmIds(_ ids: Set<UInt64>) {
        if stateBox.setHiddenBuildingOsmIds(ids) {
            notifyStateChanged()
        }
    }

    public func setHighlightedBuildingSeed(_ seed: Float) {
        if stateBox.setHighlightedBuildingSeed(seed) {
            notifyStateChanged()
        }
    }

    // MARK: - Water (Ground Tiles + Dynamic T7 Spectral Ocean / Pool)

    public func upsertGroundWaterTile(key: String,
                                      tileLat: Double,
                                      tileLng: Double,
                                      vertices: Data,
                                      indices: Data,
                                      bodyTypes: [String]) {
        let demand = stateBox.upsertWaterTile(key: key,
                                              originLat: tileLat,
                                              originLng: tileLng,
                                              vertices: vertices,
                                              indices: indices,
                                              bodyTypes: bodyTypes,
                                              isDynamic: false)
        onRenderPacingChanged?(demand)
        notifyStateChanged()
    }

    public func removeGroundWaterTile(key: String) {
        let result = stateBox.removeWaterTile(key: key)
        if result.removed {
            onRenderPacingChanged?(result.pacingDemand)
            notifyStateChanged()
        }
    }

    public func setDynamicWaterMesh(key: String,
                                    originLat: Double,
                                    originLng: Double,
                                    vertices: Data,
                                    indices: Data) {
        let demand = stateBox.upsertWaterTile(key: key,
                                              originLat: originLat,
                                              originLng: originLng,
                                              vertices: vertices,
                                              indices: indices,
                                              bodyTypes: ["dynamic"],
                                              isDynamic: true)
        onRenderPacingChanged?(demand)
        notifyStateChanged()
    }

    // MARK: - Instanced Assets & Batches (T1 Kit Modules + T3 Trees/Scatter/Landmarks)

    public func registerInstancedAsset(assetId: String,
                                       vertices: Data,
                                       indices: Data,
                                       textureRGBA: Data? = nil,
                                       textureSize: (Int, Int)? = nil) {
        stateBox.registerInstancedAsset(assetId: assetId,
                                        vertices: vertices,
                                        indices: indices,
                                        textureRGBA: textureRGBA,
                                        textureSize: textureSize)
        notifyStateChanged()
    }

    public func setInstancedBatch(batchKey: String,
                                  assetId: String,
                                  instances: [EndureInstanceInput]) {
        let demand = stateBox.setInstancedBatch(batchKey: batchKey, assetId: assetId, instances: instances)
        onRenderPacingChanged?(demand)
        notifyStateChanged()
    }

    public func removeInstancedBatch(batchKey: String) {
        let result = stateBox.removeInstancedBatch(batchKey: batchKey)
        if result.removed {
            onRenderPacingChanged?(result.pacingDemand)
            notifyStateChanged()
        }
    }

    // MARK: - Tree-Pattern Pack-Building Kit Instancing

    /// Uploads ONE shared `rgba8Unorm_sRGB` pack palette texture keyed by `id`.
    public func setKitPalette(id: String, rgba: Data, width: Int, height: Int) {
        stateBox.setKitPalette(id: id, rgba: rgba, width: width, height: height)
        notifyStateChanged()
    }

    /// Lazily registers a single-buffer kit module mesh (local Z-up vertices + `stdIndices`
    /// + `nightIndices`) referencing a shared palette `paletteId`.
    public func registerKitModule(key: String,
                                  paletteId: String,
                                  vertices: [EndureKitVertex],
                                  stdIndices: [UInt32],
                                  nightIndices: [UInt32]) {
        stateBox.registerKitModule(key: key,
                                   paletteId: paletteId,
                                   vertices: vertices,
                                   stdIndices: stdIndices,
                                   nightIndices: nightIndices)
        notifyStateChanged()
    }

    /// Returns whether `key` is currently registered (becomes `false` if LRU-evicted
    /// under the 48 MiB kit module budget so callers can lazily re-register on demand).
    public func hasKitModule(key: String) -> Bool {
        stateBox.hasKitModule(key: key)
    }

    /// Parses and retains a validated binary `.immkit` kit pack in memory under `packName`,
    /// returning the number of modules in the pack.
    @discardableResult
    public func loadKitPackImmKit(packName: String, data: Data) throws -> Int {
        try stateBox.loadKitPackImmKit(packName: packName, data: data)
    }

    /// Returns whether a binary `.immkit` pack is currently loaded under `packName`.
    public func hasKitPackImmKit(packName: String) -> Bool {
        stateBox.hasKitPackImmKit(packName: packName)
    }

    /// Registers one module from a previously loaded `.immkit` pack into the GPU kit registry
    /// directly from raw `.immkit` byte ranges (zero per-vertex CPU loop).
    @discardableResult
    public func registerKitModuleFromImmKit(packName: String,
                                            moduleId: String,
                                            moduleKey: String,
                                            paletteId: String) -> Bool {
        guard stateBox.registerKitModuleFromImmKit(packName: packName,
                                                   moduleId: moduleId,
                                                   moduleKey: moduleKey,
                                                   paletteId: paletteId) else {
            return false
        }
        notifyStateChanged()
        return true
    }

    /// Releases the retained CPU `.immkit` binary for `packName`. Already-registered GPU modules
    /// remain intact until evicted or removed.
    public func unloadKitPackImmKit(packName: String) {
        stateBox.unloadKitPackImmKit(packName: packName)
    }

    /// Inflates (if `codec == .deflateRaw`), validates exact byte length and indices `< vertexCount`,
    /// packs into ONE 256-byte-aligned `MTLBuffer` on the GPU, and drops CPU geometry `Data`
    /// immediately after upload (zero retained `.immkit` pack bytes).
    @discardableResult
    public func registerKitModuleImmKitV2Chunk(moduleKey: String,
                                               paletteId: String,
                                               vertexCount: Int,
                                               stdIndexCount: Int,
                                               nightIndexCount: Int,
                                               codec: ImmKitV2Codec,
                                               chunkData: Data) throws -> Bool {
        let registered = try stateBox.registerKitModuleImmKitV2Chunk(
            moduleKey: moduleKey,
            paletteId: paletteId,
            vertexCount: vertexCount,
            stdIndexCount: stdIndexCount,
            nightIndexCount: nightIndexCount,
            codec: codec,
            chunkData: chunkData
        )
        if registered {
            notifyStateChanged()
        }
        return registered
    }

    /// Uploads ONE immutable per-tile GPU buffer of 64-byte `EndureKitTileInstance`
    /// transforms, their `(moduleKey, firstInstance, instanceCount)` draw ranges,
    /// and optional per-building ray-picking spans (`buildingPickSpans`).
    public func upsertKitTileInstances(tileKey: String,
                                       tileLat: Double,
                                       tileLng: Double,
                                       instances: [EndureKitTileInstance],
                                       ranges: [EndureKitTileRange],
                                       buildingPickSpans: [EndureBuildingPickSpan] = []) {
        stateBox.upsertKitTileInstances(tileKey: tileKey,
                                        tileLat: tileLat,
                                        tileLng: tileLng,
                                        instances: instances,
                                        ranges: ranges,
                                        buildingPickSpans: buildingPickSpans)
        notifyStateChanged()
    }

    public func removeKitTileInstances(tileKey: String) {
        if stateBox.removeKitTileInstances(tileKey: tileKey) {
            notifyStateChanged()
        }
    }

    public func clearKitTileInstances() {
        if stateBox.clearKitTileInstances() {
            notifyStateChanged()
        }
    }

    // MARK: - Terrain-Draped Routes & Overlay Volumes

    public func setDrapedRoutes(_ routes: [EndureDrapedRoute]) {
        stateBox.setDrapedRoutes(routes)
        notifyStateChanged()
    }

    public func setOverlayVolumes(_ volumes: [EndureOverlayVolume]) {
        stateBox.setOverlayVolumes(volumes)
        notifyStateChanged()
    }

    // MARK: - External Raster Tile Overlays (Radar / CAMS AQI)

    public func setRasterOverlay(id: String,
                                 urlTemplate: String,
                                 minZoom: Int,
                                 maxZoom: Int,
                                 opacity: Float,
                                 fadeStartZoom: Float = 99,
                                 fadeEndZoom: Float = 99,
                                 visible: Bool) {
        let config = EndureRasterOverlayConfig(
            id: id,
            urlTemplate: urlTemplate,
            minZoom: minZoom,
            maxZoom: maxZoom,
            opacity: opacity,
            fadeStartZoom: fadeStartZoom,
            fadeEndZoom: fadeEndZoom,
            visible: visible
        )
        stateBox.setRasterOverlay(config)
        notifyStateChanged()
    }

    public func removeRasterOverlay(id: String) {
        if stateBox.removeRasterOverlay(id: id) {
            notifyStateChanged()
        }
    }

    // MARK: - Secondary MVT Route Overlay & 44pt Picking

    public func setMvtRouteOverlay(id: String,
                                   urlTemplate: String,
                                   sourceLayer: String,
                                   minZoom: Int,
                                   maxZoom: Int,
                                   visible: Bool,
                                   filterActivityTypes: Set<String>?,
                                   selectedRouteIds: Set<String>) {
        stateBox.setMvtRouteOverlay(
            id: id,
            urlTemplate: urlTemplate,
            sourceLayer: sourceLayer,
            minZoom: minZoom,
            maxZoom: maxZoom,
            visible: visible,
            filterActivityTypes: filterActivityTypes,
            selectedRouteIds: selectedRouteIds
        )
        notifyStateChanged()
    }

    public func refreshMvtRouteOverlay(id: String) {
        _ = stateBox.refreshMvtRouteOverlay(id: id)
        notifyStateChanged()
    }

    public func pickMvtRoutes(at viewPoint: CGPoint,
                              viewportSize: CGSize,
                              radiusPoints: CGFloat = 22.0) -> [EndureMvtRouteHit] {
        let (frameState, overlays) = stateBox.mvtPickInputs()
        guard let frameState else { return [] }
        return stateBox.mvtRouteTileStore.pickRoutes(
            at: viewPoint,
            viewportSize: viewportSize,
            radiusPoints: radiusPoints,
            frameState: frameState,
            overlays: overlays
        )
    }

    // MARK: - User Location Puck & Heading Helper

    public func setUserLocation(coordinate: GeoCoordinate?,
                                accuracyMeters: Double,
                                headingDegrees: Double?,
                                visible: Bool) {
        let state = EndureUserLocationState(
            coordinate: coordinate,
            accuracyMeters: max(0, accuracyMeters),
            headingDegrees: headingDegrees,
            visible: visible
        )
        stateBox.setUserLocation(state)
        notifyStateChanged()
    }

    // MARK: - Internal Testing Helpers

    var mvtRouteTileStore: EndureMvtRouteTileStore {
        stateBox.mvtRouteTileStore
    }

    // MARK: - Unified Ray-Picking (Nearest 3D Solid {Props, Kit Spans, Archive Models, Procedural Buildings} -> Water -> Scene Models -> Ground)

    public func pick(at viewPoint: CGPoint, viewportSize: CGSize) -> EndurePickResult? {
        guard viewportSize.width > 0, viewportSize.height > 0 else { return nil }
        let (frameState, batches, buildings, kitTiles, waters) = stateBox.pickInputs()
        guard let frameState else { return nil }

        return EndurePickMath.pick(
            viewPoint: viewPoint,
            viewportSize: viewportSize,
            frameState: frameState,
            instancedBatches: batches,
            buildingTiles: buildings,
            kitTiles: kitTiles,
            waterTiles: waters,
            elevationSampler: elevationSampler,
            sceneModelHitTester: sceneModelHitTester
        )
    }

    // MARK: - Internal Runtime Bridge

    func attachRuntime(owner: AnyObject,
                       onStateChanged: @escaping () -> Void,
                       onEnvironmentChanged: @escaping (EndureEnvironmentSettings) -> Void,
                       onRenderPacingChanged: @escaping (EndureRenderPacingDemand) -> Void,
                       onBeforeFrameChanged: @escaping (((Double) -> Void)?) -> Void,
                       elevationSampler: @escaping (Double, Double) -> Double?,
                       sceneModelHitTester: @escaping (CGPoint, CGSize) -> (id: UInt64, coordinate: GeoCoordinate)?,
                       renderDiagnosticsProvider: @escaping () -> ImmersiveMapRenderDiagnostics?) {
        runtimeOwner = owner
        self.onStateChanged = onStateChanged
        self.onEnvironmentChanged = onEnvironmentChanged
        self.onRenderPacingChanged = onRenderPacingChanged
        self.onBeforeFrameChanged = onBeforeFrameChanged
        self.elevationSampler = elevationSampler
        self.sceneModelHitTester = sceneModelHitTester
        self.renderDiagnosticsProvider = renderDiagnosticsProvider

        let (env, demand) = stateBox.attachSnapshot()
        onEnvironmentChanged(env)
        onRenderPacingChanged(demand)
        onBeforeFrameChanged(onBeforeFrame)
    }

    func detachRuntime(ownedBy owner: AnyObject) {
        guard runtimeOwner === owner else { return }
        runtimeOwner = nil
        onStateChanged = nil
        onEnvironmentChanged = nil
        onRenderPacingChanged = nil
        onBeforeFrameChanged = nil
        elevationSampler = nil
        sceneModelHitTester = nil
        renderDiagnosticsProvider = nil
    }

    nonisolated func snapshot() -> EndureWorldSnapshot {
        stateBox.makeSnapshot()
    }

    nonisolated func currentNightFactor() -> Float {
        stateBox.currentNightFactor
    }

    nonisolated func updateGpuMemoryBytes(_ bytes: Int) {
        stateBox.updateGpuBytes(bytes)
    }

    nonisolated func updateGpuStats(_ stats: EndureGpuStats) {
        stateBox.updateGpuStats(stats)
    }

    nonisolated func evictKitModules(_ evicted: [(key: String, revision: UInt64)]) {
        stateBox.evictKitModules(evicted)
    }

    nonisolated func markKitModulesGpuResident(_ uploaded: [(key: String, revision: UInt64)]) {
        stateBox.markKitModulesGpuResident(uploaded)
    }

    nonisolated func updatePickFrameState(_ state: EndurePickFrameState) {
        stateBox.updatePickFrameState(state)
    }

    nonisolated func updateModelArchiveReplacedOsmIds(_ ids: Set<UInt64>) {
        guard stateBox.updateReplacedOsmIds(ids) else { return }
        Task { @MainActor [weak self] in
            self?.onReplacedBuildingIdsChanged?(ids)
        }
    }

    private func notifyStateChanged() {
        onStateChanged?()
    }
}
