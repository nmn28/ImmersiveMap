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
    let revision: UInt64
}

struct EndureWaterTilePayload: Sendable {
    let key: String
    let originLat: Double
    let originLng: Double
    let vertices: Data
    let indices: Data
    let bodyTypes: [String]
    let isDynamic: Bool
    let revision: UInt64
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

/// Thread-safe snapshot of all Endure world content consumed by `EndureWorldRenderSubsystem`
/// on each frame.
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
    let drapedRoutes: [EndureDrapedRoute]
    let drapedRoutesRevision: UInt64
    let overlayVolumes: [EndureOverlayVolume]
    let overlayVolumesRevision: UInt64
    let isContinuousRenderingRequested: Bool
    let version: UInt64

    var hasRenderableContent: Bool {
        buildingTiles.isEmpty == false
            || waterTiles.isEmpty == false
            || instancedBatches.values.contains(where: { $0.instances.isEmpty == false })
            || drapedRoutes.isEmpty == false
            || overlayVolumes.isEmpty == false
            || weather.needsContinuousRendering
    }

    var needsContinuousRendering: Bool {
        isContinuousRenderingRequested
            || weather.needsContinuousRendering
            || waterTiles.isEmpty == false
    }
}

/// Internal protocol bridged by `ImmersiveMapEndureRuntime` into `RenderPersistentContext`.
protocol EndureRenderSource: AnyObject {
    func currentEndureSnapshot() -> EndureWorldSnapshot?
    func reportGpuMemoryBytes(_ bytes: Int)
    func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>)
    func recordPickFrameState(_ state: EndurePickFrameState)
}

/// Empty fallback source used when no `ImmersiveMapEndureController` is attached.
final class EmptyEndureRenderSource: EndureRenderSource {
    func currentEndureSnapshot() -> EndureWorldSnapshot? { nil }
    func reportGpuMemoryBytes(_ bytes: Int) {}
    func reportModelArchiveReplacedOsmIds(_ ids: Set<UInt64>) {}
    func recordPickFrameState(_ state: EndurePickFrameState) {}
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
    let reliefDatumMetres: Float
    let reliefStrength: Float
    let reliefUnitsPerMetre: Float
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
    private var drapedRoutes: [EndureDrapedRoute] = []
    private var drapedRoutesRevision: UInt64 = 0
    private var overlayVolumes: [EndureOverlayVolume] = []
    private var overlayVolumesRevision: UInt64 = 0
    private var continuousRenderingEnabled: Bool = false
    private var revisionCounter: UInt64 = 0
    private var snapshotVersion: UInt64 = 0
    private var reportedGpuBytes: Int = 0
    private var modelArchiveReplacedOsmIds: Set<UInt64> = []
    private var latestPickFrameState: EndurePickFrameState?

    func withLock<R>(_ body: (EndureControllerStateBox) -> R) -> R {
        lock.lock()
        defer { lock.unlock() }
        return body(self)
    }

    var currentGpuBytes: Int { lock.withLock { reportedGpuBytes } }
    var currentReplacedOsmIds: Set<UInt64> { lock.withLock { modelArchiveReplacedOsmIds } }

    func setEnvironment(_ settings: EndureEnvironmentSettings) {
        lock.withLock {
            environment = settings
            if settings.highlightSeed >= 0 {
                highlightedBuildingSeed = settings.highlightSeed
            }
            snapshotVersion &+= 1
        }
    }

    func setWeather(_ settings: EndureWeatherSettings) -> Bool {
        lock.withLock {
            weather = settings
            snapshotVersion &+= 1
            return continuousRenderingEnabled || settings.needsContinuousRendering || waterTiles.isEmpty == false
        }
    }

    func setContinuousRendering(_ enabled: Bool) -> Bool {
        lock.withLock {
            continuousRenderingEnabled = enabled
            snapshotVersion &+= 1
            return enabled || weather.needsContinuousRendering || waterTiles.isEmpty == false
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
                            buildingPickSpans: [EndureBuildingPickSpan]) {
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
                         isDynamic: Bool) -> Bool {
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
                    revision: revisionCounter
                )
            }
            snapshotVersion &+= 1
            return continuousRenderingEnabled || weather.needsContinuousRendering || waterTiles.isEmpty == false
        }
    }

    func removeWaterTile(key: String) -> (removed: Bool, wantsContinuous: Bool) {
        lock.withLock {
            let existed = waterTiles.removeValue(forKey: key) != nil
            if existed { snapshotVersion &+= 1 }
            let wants = continuousRenderingEnabled || weather.needsContinuousRendering || waterTiles.isEmpty == false
            return (existed, wants)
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

    func setInstancedBatch(batchKey: String, assetId: String, instances: [EndureInstanceInput]) {
        lock.withLock {
            revisionCounter &+= 1
            instancedBatches[batchKey] = EndureInstancedBatchPayload(
                batchKey: batchKey,
                assetId: assetId,
                instances: instances,
                revision: revisionCounter
            )
            snapshotVersion &+= 1
        }
    }

    func removeInstancedBatch(batchKey: String) -> Bool {
        lock.withLock {
            let existed = instancedBatches.removeValue(forKey: batchKey) != nil
            if existed { snapshotVersion &+= 1 }
            return existed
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

    func pickInputs() -> (EndurePickFrameState?,
                          [String: EndureInstancedBatchPayload],
                          [String: EndureProceduralBuildingTilePayload],
                          [String: EndureWaterTilePayload]) {
        lock.withLock {
            (latestPickFrameState, instancedBatches, buildingTiles, waterTiles)
        }
    }

    func attachSnapshot() -> (EndureEnvironmentSettings, Bool) {
        lock.withLock {
            (environment, continuousRenderingEnabled || weather.needsContinuousRendering || waterTiles.isEmpty == false)
        }
    }

    func makeSnapshot() -> EndureWorldSnapshot {
        lock.withLock {
            EndureWorldSnapshot(
                environment: environment,
                weather: weather,
                textures: textures,
                buildingTiles: buildingTiles,
                hiddenBuildingOsmIds: hiddenBuildingOsmIds,
                highlightedBuildingSeed: highlightedBuildingSeed,
                waterTiles: waterTiles,
                instancedAssets: instancedAssets,
                instancedBatches: instancedBatches,
                drapedRoutes: drapedRoutes,
                drapedRoutesRevision: drapedRoutesRevision,
                overlayVolumes: overlayVolumes,
                overlayVolumesRevision: overlayVolumesRevision,
                isContinuousRenderingRequested: continuousRenderingEnabled,
                version: snapshotVersion
            )
        }
    }

    func updateGpuBytes(_ bytes: Int) {
        lock.withLock { reportedGpuBytes = bytes }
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
    private var onContinuousRenderingChanged: ((Bool) -> Void)?
    private var onBeforeFrameChanged: ((((Double) -> Void)?) -> Void)?
    private var elevationSampler: ((Double, Double) -> Double?)?
    private var sceneModelHitTester: ((CGPoint, CGSize) -> (id: UInt64, coordinate: GeoCoordinate)?)?

    public init() {}

    // MARK: - Telemetry & ModelArchive Queries

    /// Total GPU memory currently allocated across Endure building, water,
    /// instanced, route, volume, and texture buffers (for 128 MB byte budget telemetry).
    public var totalGpuBytes: Int {
        stateBox.currentGpuBytes
    }

    /// Returns the latest set of OSM building IDs currently replaced by loaded
    /// `ModelArchive` tiles.
    public func currentModelArchiveReplacedOsmIds() -> Set<UInt64> {
        stateBox.currentReplacedOsmIds
    }

    // MARK: - Environment & Weather

    /// Updates Metal `EndureEnvironmentUniforms` and synchronizes the engine's
    /// `SceneSettings` sun direction, fog/haze, sky/horizon, and stars.
    public func setEnvironment(_ settings: EndureEnvironmentSettings) {
        stateBox.setEnvironment(settings)
        onEnvironmentChanged?(settings)
        notifyStateChanged()
    }

    /// Updates weather particles, cloud strata, and lightning. Activates continuous
    /// rendering while active and drops back to 0 FPS idle when clear.
    public func setWeather(_ settings: EndureWeatherSettings) {
        let wantsContinuous = stateBox.setWeather(settings)
        onContinuousRenderingChanged?(wantsContinuous)
        notifyStateChanged()
    }

    /// Enables or disables ProMotion-paced continuous rendering on the attached
    /// `ImmersiveMapRenderDriver` (for avatar/replay/water updates).
    public func setContinuousRendering(_ enabled: Bool) {
        let wantsContinuous = stateBox.setContinuousRendering(enabled)
        onContinuousRenderingChanged?(wantsContinuous)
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

    public func upsertProceduralBuildingTile(key: String,
                                             tileZ: Int,
                                             tileX: Int,
                                             tileY: Int,
                                             tileLat: Double,
                                             tileLng: Double,
                                             vertices: Data,
                                             opaqueIndices: Data,
                                             contactIndices: Data,
                                             buildingPickSpans: [EndureBuildingPickSpan]) {
        stateBox.upsertBuildingTile(key: key,
                                    tile: Tile(x: tileX, y: tileY, z: tileZ),
                                    tileLat: tileLat,
                                    tileLng: tileLng,
                                    vertices: vertices,
                                    opaqueIndices: opaqueIndices,
                                    contactIndices: contactIndices,
                                    buildingPickSpans: buildingPickSpans)
        notifyStateChanged()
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
        let wantsContinuous = stateBox.upsertWaterTile(key: key,
                                                       originLat: tileLat,
                                                       originLng: tileLng,
                                                       vertices: vertices,
                                                       indices: indices,
                                                       bodyTypes: bodyTypes,
                                                       isDynamic: false)
        onContinuousRenderingChanged?(wantsContinuous)
        notifyStateChanged()
    }

    public func removeGroundWaterTile(key: String) {
        let result = stateBox.removeWaterTile(key: key)
        if result.removed {
            onContinuousRenderingChanged?(result.wantsContinuous)
            notifyStateChanged()
        }
    }

    public func setDynamicWaterMesh(key: String,
                                    originLat: Double,
                                    originLng: Double,
                                    vertices: Data,
                                    indices: Data) {
        let wantsContinuous = stateBox.upsertWaterTile(key: key,
                                                       originLat: originLat,
                                                       originLng: originLng,
                                                       vertices: vertices,
                                                       indices: indices,
                                                       bodyTypes: ["dynamic"],
                                                       isDynamic: true)
        onContinuousRenderingChanged?(wantsContinuous)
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
        stateBox.setInstancedBatch(batchKey: batchKey, assetId: assetId, instances: instances)
        notifyStateChanged()
    }

    public func removeInstancedBatch(batchKey: String) {
        if stateBox.removeInstancedBatch(batchKey: batchKey) {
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

    // MARK: - Unified Ray-Picking (Props -> Procedural Buildings -> Water -> Scene Models -> Ground)

    public func pick(at viewPoint: CGPoint, viewportSize: CGSize) -> EndurePickResult? {
        guard viewportSize.width > 0, viewportSize.height > 0 else { return nil }
        let (frameState, batches, buildings, waters) = stateBox.pickInputs()
        guard let frameState else { return nil }

        return EndurePickMath.pick(
            viewPoint: viewPoint,
            viewportSize: viewportSize,
            frameState: frameState,
            instancedBatches: batches,
            buildingTiles: buildings,
            waterTiles: waters,
            elevationSampler: elevationSampler,
            sceneModelHitTester: sceneModelHitTester
        )
    }

    // MARK: - Internal Runtime Bridge

    func attachRuntime(owner: AnyObject,
                       onStateChanged: @escaping () -> Void,
                       onEnvironmentChanged: @escaping (EndureEnvironmentSettings) -> Void,
                       onContinuousRenderingChanged: @escaping (Bool) -> Void,
                       onBeforeFrameChanged: @escaping (((Double) -> Void)?) -> Void,
                       elevationSampler: @escaping (Double, Double) -> Double?,
                       sceneModelHitTester: @escaping (CGPoint, CGSize) -> (id: UInt64, coordinate: GeoCoordinate)?) {
        runtimeOwner = owner
        self.onStateChanged = onStateChanged
        self.onEnvironmentChanged = onEnvironmentChanged
        self.onContinuousRenderingChanged = onContinuousRenderingChanged
        self.onBeforeFrameChanged = onBeforeFrameChanged
        self.elevationSampler = elevationSampler
        self.sceneModelHitTester = sceneModelHitTester

        let (env, wantsContinuous) = stateBox.attachSnapshot()
        onEnvironmentChanged(env)
        onContinuousRenderingChanged(wantsContinuous)
        onBeforeFrameChanged(onBeforeFrame)
    }

    func detachRuntime(ownedBy owner: AnyObject) {
        guard runtimeOwner === owner else { return }
        runtimeOwner = nil
        onStateChanged = nil
        onEnvironmentChanged = nil
        onContinuousRenderingChanged = nil
        onBeforeFrameChanged = nil
        elevationSampler = nil
        sceneModelHitTester = nil
    }

    nonisolated func snapshot() -> EndureWorldSnapshot {
        stateBox.makeSnapshot()
    }

    nonisolated func updateGpuMemoryBytes(_ bytes: Int) {
        stateBox.updateGpuBytes(bytes)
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
