// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import Metal
import ModelTileFormat
import simd

/// Draws the models of the model archive (`ImmersiveMapSettings.modelArchive`):
/// each frame it names the model tiles in and around the view, takes the
/// ones the store has on the GPU, and draws each in the scene models' layer
/// and in the shadow casters'. A tile's models are one mesh in the tile's
/// space, so a tile is one draw under the matrix the map's own buildings of
/// that tile take, and the models lie on the flat map as the buildings do.
/// Like the buildings, they draw on the flat map only.
///
/// The archive holds the models at up to three levels of detail, each in
/// the tiles of one zoom (`ModelTileDetail`), and a frame shows one: the
/// camera zoom's, by the zooms of `ModelArchiveSettings`, read from the
/// frame's settings so a change applies live. Which tiles draw while the
/// camera crosses from one level to the next is `ModelTilePlanner`'s
/// answer: the level on screen stays until the next one is loaded over the
/// same ground.
///
/// What is in view is the map's own answer. The frame's coverage lists the
/// map tiles it draws, and a model tile is wanted when a map tile of its
/// zoom or deeper lies in it, so the models follow the camera exactly as the
/// map does and need no second notion of visibility. A level may be finer
/// than the finest map tiles of the frame (the models of zoom 16 under the
/// map's tiles of 15, the archive's deepest, or the middle level kept a
/// little under its zoom), and a map tile of the frame's base zoom stands
/// for its ground at any zoom: it wants the model tiles under it. The tiles next to
/// those are wanted too: a model reaches over its tile's edge, and its
/// shadow further still.
///
/// The ids of the models of a drawn tile go into the frame
/// (`SceneModelFrameState.drawnModelIDs`), and the buildings' drawer leaves
/// out the buildings that name them, in the same frame. The models of a tile
/// not yet loaded are not there, and their buildings stand.
///
/// Runs after the scene models' subsystem, which starts the frame's scene
/// model state over, and after the buildings', whose height the models
/// coming in over them take. The labels know nothing of the models.
final class ModelTileRenderSubsystem: RenderSubsystem, RenderPassAvailabilityProvider {
    /// A model tile a frame wants, in one copy of the world: the flat map
    /// repeats in x, and a tile draws in the copy the view is over.
    struct WantedTile: Hashable {
        let tile: Tile
        let worldWrap: Int8
    }

    let name: String = "ModelTiles"

    /// The tiles around a tile in view that are wanted with it, in tiles.
    static let neighbourRing = 1

    /// The archive's store, asked for every frame: another archive set on
    /// the open map is another store (`RenderPersistentContext`).
    private let storeProvider: () -> ModelTileStore?
    private var store: ModelTileStore? { storeProvider() }
    /// Optional separate store for coarsest-LOD (`z = 14`) landmark horizon tiles.
    private let horizonStoreProvider: () -> ModelTileStore?
    private var horizonStore: ModelTileStore? { horizonStoreProvider() }
    private let pipeline: ModelTilePipeline
    private let extrudedDepthState: MTLDepthStencilState
    private let surfaceMaskState: MTLDepthStencilState
    private let depthDisabledState: MTLDepthStencilState
    private let shadowMapTextureProvider: () -> MTLTexture?
    private let shadowFallbackTexture: MTLTexture
    private var drawItems: [ModelTileDrawItem] = []
    private var shadowCasterItems: [ModelTileDrawItem] = []
    private var lastGroundFog: GroundFogUniform?
    private var lastNightFactor: Float = 0
    /// The models draw from `ModelArchiveSettings.minimumZoom`, each tile
    /// coming up out of the ground (`ExtrusionRise`) over `riseSeconds`
    /// from the frame it is first drawn in: when the camera reaches the
    /// zoom, and when the tile loads later. A tile taking over the ground
    /// of standing models, another level's, or of standing buildings keeps
    /// their height.
    private var riseSeconds: TimeInterval
    private var rise = ExtrusionRise<WantedTile>()
    /// The level of detail the last frame showed
    /// (`ModelTilePlanner.detail`).
    private var detail: ModelTileDetail?
    /// The tiles the last frame drew, which stay on screen while the
    /// tiles of another level load (`ModelTilePlanner.plan`).
    private var shownTiles: Set<WantedTile> = []
    /// The models' ids of the meshes last drawn (`modelIDs(of:)`).
    private var drawnModelIDs: (meshes: Set<ObjectIdentifier>, ids: Set<String>) = ([], [])

    /// `store` is nil for a map without a model archive; `horizonStore` is an
    /// optional separate store for long-range `z = 14` landmark tiles.
    init(store: @escaping @autoclosure () -> ModelTileStore?,
         horizonStore: @escaping @autoclosure () -> ModelTileStore? = nil,
         pipeline: ModelTilePipeline,
         extrudedDepthState: MTLDepthStencilState,
         surfaceMaskState: MTLDepthStencilState,
         depthDisabledState: MTLDepthStencilState,
         shadowMapTextureProvider: @escaping () -> MTLTexture?,
         shadowFallbackTexture: MTLTexture,
         riseSeconds: TimeInterval = 0) {
        self.storeProvider = store
        self.horizonStoreProvider = horizonStore
        self.riseSeconds = riseSeconds
        self.pipeline = pipeline
        self.extrudedDepthState = extrudedDepthState
        self.surfaceMaskState = surfaceMaskState
        self.depthDisabledState = depthDisabledState
        self.shadowMapTextureProvider = shadowMapTextureProvider
        self.shadowFallbackTexture = shadowFallbackTexture
    }

    func update(frameContext: FrameContext) {
        // The frame's settings: a change applies to the open map.
        riseSeconds = frameContext.services.settings.scene.extrusion.riseSeconds
        drawItems.removeAll(keepingCapacity: true)
        shadowCasterItems.removeAll(keepingCapacity: true)
        lastGroundFog = GroundFogUniform.resolveForBuildings(frameContext: frameContext)
        lastNightFactor = frameContext.nightFactor
        let store = self.store
        let horizonStore = self.horizonStore
        guard store != nil || horizonStore != nil else { return }
        let settings = frameContext.services.settings.modelArchive
        let isNearRaised = store != nil && frameContext.renderSurfaceMode == .flat && frameContext.planningZoom >= settings.minimumZoom
        let isLandmarkRaised = frameContext.renderSurfaceMode == .flat && frameContext.planningZoom >= settings.landmarkMinimumZoom
        let time = frameContext.time

        let detail = ModelTilePlanner.detail(atZoom: frameContext.planningZoom, current: self.detail, settings: settings)
        self.detail = detail
        // Below the models' zoom the map's base tiles are coarser than
        // every level and want none: nothing is loaded ahead.
        let baseMapZoom = isNearRaised ? frameContext.visibleContent.tileZoomLevel : Int.max
        let nearWanted: [WantedTile]
        if isNearRaised, let store {
            nearWanted = ModelTilePlanner.tileZoom(of: detail, missingZooms: store.missingZooms).map { zoom in
                Self.wantedTiles(visibleTiles: frameContext.visibleContent.visibleTiles,
                                 zoom: zoom,
                                 baseMapZoom: baseMapZoom)
            } ?? []
        } else {
            nearWanted = []
        }

        let flatRenderState = frameContext.resolvedPresentation.flatRenderState
        let frustum = Frustum(pv: frameContext.cameraMatrices.projectionView)
        let relief = frameContext.services.groundRelief
        let groundPlacements = frameContext.state[TilePlacementState.self].placeTilesContext.tilePlacements

        let effectiveHorizonStore = horizonStore ?? store
        var visibleHorizonWanted: [WantedTile] = []
        if isLandmarkRaised,
           let effectiveHorizonStore,
           effectiveHorizonStore.missingZooms.contains(ModelTileDetail.low.tileZoom) == false {
            let cameraPosition = frameContext.mapCameraState.cameraPosition()
            let horizonCandidates = Self.landmarkHorizonTiles(
                centerLatitude: cameraPosition.latitudeDegrees,
                centerLongitude: cameraPosition.longitudeDegrees,
                worldWrap: 0,
                nearWanted: nearWanted,
                minDistanceMeters: settings.landmarkViewDistanceMeters
            )
            let unitsPerMeter = ImmersiveMapProjection.worldUnitsPerMeter(
                latitudeRadians: cameraPosition.latitudeDegrees * (.pi / 180.0),
                renderMapSize: flatRenderState.renderMapSize
            )
            let maxLandmarkHeightWorld = Float(900.0 * unitsPerMeter)
            visibleHorizonWanted = horizonCandidates.filter { candidate in
                let liftWorldZ = Self.reliefLiftWorldZ(for: candidate.tile,
                                                       tileCenterXY: nil,
                                                       placements: groundPlacements,
                                                       relief: relief)
                return Self.isHorizonCandidateVisible(candidate,
                                                      flatRenderState: flatRenderState,
                                                      maxHeightWorld: maxLandmarkHeightWorld,
                                                      liftWorldZ: liftWorldZ,
                                                      frustum: frustum)
            }
        }

        var nearMeshesByTile: [Tile: ModelTileMesh] = [:]
        var horizonMeshesByTile: [Tile: ModelTileMesh] = [:]
        let nearPendingTiles: Set<Tile>

        if let horizonStore {
            // Dual-store path: route nearWanted exclusively to primary store
            // (0 fetches at z12/z13) and visibleHorizonWanted exclusively to horizonStore.
            var nearTiles: [Tile] = []
            var seenNearTiles = Set<Tile>()
            for wantedTile in nearWanted where seenNearTiles.insert(wantedTile.tile).inserted {
                nearTiles.append(wantedTile.tile)
            }
            var horizonTiles: [Tile] = []
            var seenHorizonTiles = Set<Tile>()
            for wantedTile in visibleHorizonWanted where seenHorizonTiles.insert(wantedTile.tile).inserted {
                horizonTiles.append(wantedTile.tile)
            }

            let nearResult = store?.contents(for: nearTiles) ?? (ready: [], pending: [])
            let horizonResult = horizonStore.contents(for: horizonTiles)

            // Counted apart from the scene models' own meshes: a capture
            // waits for both, and an app tells the city's tiles from its own
            // models.
            frameContext.services.diagnostics.setCounter(.modelTiles, value: nearTiles.count + horizonTiles.count)
            frameContext.services.diagnostics.setCounter(.pendingModelTiles, value: nearResult.pending.count + horizonResult.pending.count)

            for mesh in nearResult.ready {
                nearMeshesByTile[mesh.tile] = mesh
            }
            for mesh in horizonResult.ready {
                horizonMeshesByTile[mesh.tile] = mesh
            }
            nearPendingTiles = Set(nearResult.pending)
        } else if let store {
            // Single-store fallback: request near-field tiles first (highest load priority),
            // followed by frustum-visible coarsest-LOD horizon tiles, in one store call so both
            // sets stay protected from cache eviction.
            var tiles: [Tile] = []
            var seenTiles = Set<Tile>()
            for wantedTile in nearWanted where seenTiles.insert(wantedTile.tile).inserted {
                tiles.append(wantedTile.tile)
            }
            for wantedTile in visibleHorizonWanted where seenTiles.insert(wantedTile.tile).inserted {
                tiles.append(wantedTile.tile)
            }
            let (ready, pending) = store.contents(for: tiles)
            frameContext.services.diagnostics.setCounter(.modelTiles, value: tiles.count)
            frameContext.services.diagnostics.setCounter(.pendingModelTiles, value: pending.count)

            for mesh in ready {
                nearMeshesByTile[mesh.tile] = mesh
                horizonMeshesByTile[mesh.tile] = mesh
            }
            nearPendingTiles = Set(pending)
        } else {
            nearPendingTiles = []
        }

        let nearReadyTiles = Set(nearMeshesByTile.keys)
        let plan = ModelTilePlanner.plan(wanted: nearWanted,
                                         state: { tile in
                                             if nearReadyTiles.contains(tile) { return .ready }
                                             return nearPendingTiles.contains(tile) ? .pending : .absent
                                         },
                                         holdIfLoaded: { tile in
                                             guard let mesh = store?.heldContents(of: tile) else { return false }
                                             nearMeshesByTile[tile] = mesh
                                             return true
                                         },
                                         shown: shownTiles)
        // The tiles are in the flat map's space and draw there alone, as
        // the map's buildings do. Below their zoom they draw nothing and
        // stand in for no building: the buildings, if they draw there,
        // stay whole.
        let nearDrawn = isNearRaised ? plan.drawn : []
        shownTiles = Set(nearDrawn)

        let horizonDrawn: [WantedTile] = visibleHorizonWanted.filter { candidate in
            guard let mesh = horizonMeshesByTile[candidate.tile],
                  mesh.landmarkIndexRanges.isEmpty == false else {
                return false
            }
            return nearDrawn.contains(where: { Self.overlap($0, candidate) }) == false
        }

        let allDrawn = nearDrawn + horizonDrawn
        // A model coming in over standing buildings replaces them at their
        // height, at once.
        let buildings = frameContext.state[BuildingFrameState.self].standing
        rise.advance(keys: allDrawn, time: time, seconds: riseSeconds, overlaps: Self.overlap, standingSince: { tile in
            buildings.lazy
                .filter { $0.square.worldWrap == tile.worldWrap && $0.square.tile.sharesGround(with: tile.tile) }
                .map(\.since).min()
        })
        frameContext.state[ExtrusionRiseFrameState.self].isRising = frameContext.state[ExtrusionRiseFrameState.self].isRising || rise.isAnimating
        guard allDrawn.isEmpty == false else { return }

        // The shadow passes cull with the light's frustum (the far window's,
        // which holds the near one): a tile outside the view still casts
        // into it.
        let shadowFrustum = frameContext.shadowFrameState.map { state in
            Frustum(pv: state.casterCullingProjectionView)
        }

        var state = frameContext.state[SceneModelFrameState.self]
        var namedNearTiles = Set<Tile>()
        var namedLandmarkTiles = Set<Tile>()
        var drawnMeshesForIDs: [ModelTileMesh] = []
        var drawnLandmarkOnlyMeshes: [ModelTileMesh] = []

        func emitDrawItem(for drawnTile: WantedTile, mesh: ModelTileMesh, landmarksOnly: Bool) {
            if landmarksOnly {
                guard mesh.landmarkIndexRanges.isEmpty == false else { return }
                if namedLandmarkTiles.insert(mesh.tile).inserted {
                    drawnLandmarkOnlyMeshes.append(mesh)
                    state.replacedBuildings.formUnion(byMapTileZoom: mesh.landmarkReplacedBuildingIDs)
                }
            } else {
                // Drawn, in view or not: its buildings go.
                if namedNearTiles.insert(mesh.tile).inserted {
                    drawnMeshesForIDs.append(mesh)
                    state.replacedBuildings.formUnion(byMapTileZoom: mesh.replacedBuildingIDs)
                }
            }

            let worldWrap = drawnTile.worldWrap
            let placement = Self.placement(of: mesh.tile, worldWrap: worldWrap, flatRenderState: flatRenderState)
            for model in mesh.pickableModels {
                if landmarksOnly && model.isLandmark == false { continue }
                state.archiveModelFootprints.append(
                    boundsMin: model.boundsMin,
                    boundsMax: model.boundsMax,
                    tileOrigin: placement.origin,
                    tileScale: placement.scale
                )
            }
            let midXY = (SIMD2<Float>(mesh.boundsMinimum.x, mesh.boundsMinimum.y)
                         + SIMD2<Float>(mesh.boundsMaximum.x, mesh.boundsMaximum.y)) * 0.5
            let liftWorldZ = Self.reliefLiftWorldZ(for: mesh.tile,
                                                   tileCenterXY: midXY,
                                                   placements: groundPlacements,
                                                   relief: relief)
            var liftedModelMatrix = placement.modelMatrix
            liftedModelMatrix.columns.3.z += liftWorldZ

            // Coming up out of the ground whole (`drawItem`).
            let heightScale = rise.heightScale(of: drawnTile, time: time)
            let depth = Self.loweredDepth(mesh: mesh, placement: placement, heightScale: heightScale)
            let tileToWorldMatrix = Matrix.translationMatrix(x: 0, y: 0, z: -depth) * liftedModelMatrix
            let metersPerTileUnit = Self.metersPerTileUnit(for: mesh.tile)
            let center = placement.origin + (mesh.boundsMinimum + mesh.boundsMaximum) * 0.5 * placement.scale
                + SIMD3<Float>(0, 0, liftWorldZ - depth)
            let item = Self.drawItem(mesh: mesh,
                                     placement: placement,
                                     liftedModelMatrix: liftedModelMatrix,
                                     liftWorldZ: liftWorldZ,
                                     heightScale: heightScale,
                                     landmarksOnly: landmarksOnly,
                                     metersPerTileUnit: metersPerTileUnit,
                                     centerXY: SIMD2<Float>(center.x, center.y))
            let radius = simd_length(mesh.boundsMaximum - mesh.boundsMinimum) * 0.5 * placement.scale
            guard radius > 0 else { return }

            // The shadows rise in steps (`ShadowMapReuseController.riseSteps`):
            // the tile casts from the height of its step, the one the
            // shadow map is keyed by.
            if let shadowFrustum, shadowFrustum.isSphereVisible(center: center, radius: radius) {
                let riseStep = ShadowMapReuseController.riseStep(heightScale)
                shadowCasterItems.append(riseStep == heightScale
                    ? item
                    : Self.drawItem(mesh: mesh,
                                    placement: placement,
                                    liftedModelMatrix: liftedModelMatrix,
                                    liftWorldZ: liftWorldZ,
                                    heightScale: riseStep,
                                    landmarksOnly: landmarksOnly,
                                    metersPerTileUnit: metersPerTileUnit))
                state.staticShadowCasters.insert(StaticModelCasterKey(tile: ObjectIdentifier(mesh),
                                                                      worldWrap: worldWrap,
                                                                      landmarksOnly: landmarksOnly,
                                                                      riseStep: riseStep))
            }
            guard frustum.isSphereVisible(center: center, radius: radius) else { return }
            drawItems.append(item)
            if mesh.pickableModels.isEmpty == false {
                let tileKey = "\(mesh.tile.z)/\(mesh.tile.x)/\(mesh.tile.y)"
                state.drawnArchiveModelTiles.append(DrawnArchiveModelTile(
                    tileKey: tileKey,
                    modelMatrix: tileToWorldMatrix,
                    inverseModelMatrix: simd_inverse(tileToWorldMatrix),
                    landmarksOnly: landmarksOnly,
                    pickableModels: mesh.pickableModels
                ))
            }
        }

        for drawnTile in nearDrawn {
            guard let mesh = nearMeshesByTile[drawnTile.tile] else { continue }
            emitDrawItem(for: drawnTile, mesh: mesh, landmarksOnly: false)
        }
        for drawnTile in horizonDrawn {
            guard let mesh = horizonMeshesByTile[drawnTile.tile] else { continue }
            emitDrawItem(for: drawnTile, mesh: mesh, landmarksOnly: true)
        }
        var activeModelIDs = modelIDs(of: drawnMeshesForIDs)
        for mesh in drawnLandmarkOnlyMeshes {
            activeModelIDs.formUnion(mesh.landmarkModelIDs)
        }
        state.drawnModelIDs = activeModelIDs
        state.hasShadowCasters = state.hasShadowCasters || shadowCasterItems.isEmpty == false
        state.hasDrawnModels = state.hasDrawnModels || drawItems.isEmpty == false
        if shadowCasterItems.isEmpty == false, let relief, relief.isActive, state.endureShadowSignature == nil {
            state.endureShadowSignature = EndureShadowSignature(
                reliefVersion: relief.version,
                datumMetres: relief.datumMetres,
                strength: relief.strength,
                worldUnitsPerMetre: relief.worldUnitsPerMetre,
                castersHash: state.staticShadowCasters.hashValue
            )
        }
        frameContext.state[SceneModelFrameState.self] = state
    }

    /// Samples the covering `PlaceTile.displacement` terrain height under `tile`
    /// and converts it into world-Z lift: `(liftM - datumMetres) * strength * worldUnitsPerMetre`.
    static func reliefLiftWorldZ(for tile: Tile,
                                 tileCenterXY: SIMD2<Float>?,
                                 placements: [PlaceTile],
                                 relief: GroundReliefFrame?) -> Float {
        guard let relief, relief.isActive, relief.strength > 0.0001, relief.worldUnitsPerMetre > 0,
              let disp = EndureReliefResolver.displacement(for: tile, placements: placements, relief: relief),
              let ground = relief.relief(for: tile, terrain: disp) else {
            return 0
        }
        let uv: SIMD2<Float>
        if let midXY = tileCenterXY, midXY.x.isFinite, midXY.y.isFinite {
            let extent = ModelTileContents.tileExtent
            uv = simd_clamp(
                SIMD2<Float>(midXY.x / extent, (extent - midXY.y) / extent),
                SIMD2<Float>(repeating: 0),
                SIMD2<Float>(repeating: 1)
            )
        } else {
            uv = SIMD2<Float>(0.5, 0.5)
        }
        let liftM = ground.metres(atTileUV: uv)
        return (liftM - relief.datumMetres) * relief.strength * relief.worldUnitsPerMetre
    }

    /// The ids of every model in `meshes`, joined once and kept while the
    /// same tiles draw.
    private func modelIDs(of meshes: [ModelTileMesh]) -> Set<String> {
        let identities = Set(meshes.map(ObjectIdentifier.init))
        if identities != drawnModelIDs.meshes {
            drawnModelIDs = (identities, meshes.reduce(into: []) { $0.formUnion($1.modelIDs) })
        }
        return drawnModelIDs.ids
    }

    /// A tile placed for the frame, lowered while it comes up out of the
    /// ground whole: by what is left of its tallest model's height, so its
    /// models keep their shape and the tallest tops come out first.
    private static func drawItem(mesh: ModelTileMesh,
                                 placement: (origin: SIMD3<Float>, scale: Float, modelMatrix: matrix_float4x4),
                                 liftedModelMatrix: matrix_float4x4,
                                 liftWorldZ: Float,
                                 heightScale: Float,
                                 landmarksOnly: Bool,
                                 metersPerTileUnit: Float,
                                 centerXY: SIMD2<Float> = .zero) -> ModelTileDrawItem {
        let depth = loweredDepth(mesh: mesh, placement: placement, heightScale: heightScale)
        let tileToWorldMatrix = Matrix.translationMatrix(x: 0, y: 0, z: -depth) * liftedModelMatrix
        return ModelTileDrawItem(mesh: mesh,
                                 modelMatrix: tileToWorldMatrix * mesh.positionMatrix,
                                 isRising: heightScale < 1,
                                 landmarksOnly: landmarksOnly,
                                 groundClipZ: liftWorldZ,
                                 metersPerTileUnit: metersPerTileUnit,
                                 centerXY: centerXY)
    }

    /// How far a tile risen to `heightScale` stands lowered into the ground.
    private static func loweredDepth(mesh: ModelTileMesh,
                                     placement: (origin: SIMD3<Float>, scale: Float, modelMatrix: matrix_float4x4),
                                     heightScale: Float) -> Float {
        (1 - heightScale) * max(Float(mesh.boundsMaximum.z), 0) * placement.scale
    }

    /// Whether two drawn tiles share ground: one of them holds the other,
    /// in the same copy of the world. A tile of one level of detail takes
    /// the height of the tiles of another it comes in over.
    private static func overlap(_ lhs: WantedTile, _ rhs: WantedTile) -> Bool {
        lhs.worldWrap == rhs.worldWrap && lhs.tile.sharesGround(with: rhs.tile)
    }

    /// Physical ground metres per tile-space unit (`0...4096`) at the centre
    /// latitude of `tile`. Pan-, zoom-, and relief-invariant so class-1 window
    /// cells stay locked to the facade across camera motion.
    static func metersPerTileUnit(for tile: Tile) -> Float {
        let side = Double(1 << tile.z)
        let centerNormY = (Double(tile.y) + 0.5) / side
        let centerLatRad = ImmersiveMapProjection.latitude(fromNormalizedWorldY: centerNormY)
        let metersPerTile = (ImmersiveMapProjection.earthCircumferenceMeters * max(cos(centerLatRad), 0.01)) / side
        return Float(metersPerTile) / ModelTileContents.tileExtent
    }

    /// Where a model tile stands in the frame's flat world: the tile's
    /// south-west corner, the world units a unit of tile space takes, and
    /// the matrix of the two. The same placement the map's own buildings of
    /// the tile take (`BuildingExtrusionDrawer`).
    static func placement(of tile: Tile,
                          worldWrap: Int8,
                          flatRenderState: FlatRenderState) -> (origin: SIMD3<Float>, scale: Float, modelMatrix: matrix_float4x4) {
        let originAndSize = ImmersiveMapProjection.flatTileOriginAndSize(x: tile.x,
                                                                         y: tile.y,
                                                                         z: tile.z,
                                                                         worldWrap: worldWrap,
                                                                         flatRenderPan: flatRenderState.pan,
                                                                         renderMapSize: flatRenderState.renderMapSize)
        let scale = originAndSize.z / ModelTileContents.tileExtent
        let modelMatrix = Matrix.translationMatrix(x: originAndSize.x, y: originAndSize.y, z: 0)
            * Matrix.scaleMatrix(sx: scale, sy: scale, sz: scale)
        return (SIMD3<Float>(originAndSize.x, originAndSize.y, 0), scale, modelMatrix)
    }

    /// The model tiles of `zoom` a frame wants, the zoom of the level of
    /// detail it shows, nearest first: the tile over each map
    /// tile the frame draws at that zoom or deeper, in the
    /// coverage's own order (finest first, which is nearest first), and
    /// after them the ring of tiles around those. A map tile coarser than a
    /// model tile is far from the camera, and its models are not asked for,
    /// unless it is of `baseMapZoom`, the zoom of the frame's finest map
    /// tiles (`VisibleContentState.tileZoomLevel`): the map shows no finer
    /// tile there, so that tile stands for the ground under the camera and
    /// wants every model tile under it.
    /// A tile keeps the copy of the world its map tile draws in, and a
    /// neighbour across the world's seam is in the copy next to it.
    static func wantedTiles(visibleTiles: [VisibleTile], zoom: Int, baseMapZoom: Int) -> [WantedTile] {
        let side = 1 << zoom
        var wanted: [WantedTile] = []
        var seen = Set<WantedTile>()
        for visibleTile in visibleTiles {
            if visibleTile.z >= zoom {
                let shift = visibleTile.z - zoom
                let tile = WantedTile(tile: Tile(x: visibleTile.x >> shift, y: visibleTile.y >> shift, z: zoom),
                                      worldWrap: visibleTile.worldWrap)
                if seen.insert(tile).inserted {
                    wanted.append(tile)
                }
            } else if visibleTile.z >= baseMapZoom {
                let shift = zoom - visibleTile.z
                let count = 1 << shift
                for dy in 0..<count {
                    for dx in 0..<count {
                        let tile = WantedTile(tile: Tile(x: (visibleTile.x << shift) + dx,
                                                         y: (visibleTile.y << shift) + dy,
                                                         z: zoom),
                                              worldWrap: visibleTile.worldWrap)
                        if seen.insert(tile).inserted {
                            wanted.append(tile)
                        }
                    }
                }
            }
        }
        let ring = neighbourRing
        for center in wanted {
            for dy in -ring...ring {
                for dx in -ring...ring where dx != 0 || dy != 0 {
                    let y = center.tile.y + dy
                    guard y >= 0, y < side else { continue }
                    // The world wraps in x: past its edge the neighbour is
                    // the first column of the next copy.
                    var x = center.tile.x + dx
                    var worldWrap = Int(center.worldWrap)
                    if x < 0 {
                        x += side
                        worldWrap -= 1
                    } else if x >= side {
                        x -= side
                        worldWrap += 1
                    }
                    guard let wrap = Int8(exactly: worldWrap) else { continue }
                    let neighbour = WantedTile(tile: Tile(x: x, y: y, z: zoom), worldWrap: wrap)
                    if seen.insert(neighbour).inserted {
                        wanted.append(neighbour)
                    }
                }
            }
        }
        return wanted
    }

    /// Coarsest-LOD (`z = 14`) tiles around `(centerLatitude, centerLongitude)`
    /// guaranteeing at least `minDistanceMeters` of landmark reach in every
    /// direction, ordered nearest first and excluding any tile that shares
    /// ground with `nearWanted` in the same copy of the world.
    static func landmarkHorizonTiles(centerLatitude: Double,
                                     centerLongitude: Double,
                                     worldWrap: Int8,
                                     nearWanted: [WantedTile],
                                     minDistanceMeters: Double) -> [WantedTile] {
        guard minDistanceMeters.isFinite, minDistanceMeters > 0 else { return [] }
        let zoom = ModelTileDetail.low.tileZoom
        let side = 1 << zoom
        let metersPerTile = (ImmersiveMapProjection.earthCircumferenceMeters
                             * max(cos(centerLatitude * .pi / 180.0), 0.15)) / Double(side)
        let tileRadius = Int(min(max(ceil((minDistanceMeters / metersPerTile) + 0.5), 1.0), 5.0))

        let maxLatitudeDegrees = ImmersiveMapProjection.maxMercatorLatitude * (180.0 / .pi)
        let clampedLatitudeRadians = min(max(centerLatitude, -maxLatitudeDegrees), maxLatitudeDegrees) * (.pi / 180.0)
        let longitudeRadians = centerLongitude * (.pi / 180.0)
        let normalizedCenter = ImmersiveMapProjection.worldMercator(latitude: clampedLatitudeRadians,
                                                                    longitude: longitudeRadians)
        let centerTile = Tile.containing(normalizedWorld: normalizedCenter, zoom: zoom)

        var nearZ14 = Set<WantedTile>()
        var nearCoarser: [WantedTile] = []
        for near in nearWanted {
            if near.tile.z >= zoom {
                if let parent = near.tile.findParentTile(atZoom: zoom) {
                    nearZ14.insert(WantedTile(tile: parent, worldWrap: near.worldWrap))
                }
            } else {
                nearCoarser.append(near)
            }
        }

        var offsets: [(dx: Int, dy: Int, distSq: Int)] = []
        offsets.reserveCapacity((2 * tileRadius + 1) * (2 * tileRadius + 1))
        for dy in -tileRadius...tileRadius {
            for dx in -tileRadius...tileRadius {
                offsets.append((dx, dy, dx * dx + dy * dy))
            }
        }
        offsets.sort { lhs, rhs in
            if lhs.distSq != rhs.distSq { return lhs.distSq < rhs.distSq }
            let lhsManhattan = abs(lhs.dx) + abs(lhs.dy)
            let rhsManhattan = abs(rhs.dx) + abs(rhs.dy)
            if lhsManhattan != rhsManhattan { return lhsManhattan < rhsManhattan }
            if lhs.dy != rhs.dy { return lhs.dy < rhs.dy }
            return lhs.dx < rhs.dx
        }

        var result: [WantedTile] = []
        var seen = Set<WantedTile>()
        for offset in offsets {
            let y = centerTile.y + offset.dy
            guard y >= 0, y < side else { continue }
            var x = centerTile.x + offset.dx
            var wrapInt = Int(worldWrap)
            while x < 0 {
                x += side
                wrapInt -= 1
            }
            while x >= side {
                x -= side
                wrapInt += 1
            }
            guard let wrap = Int8(exactly: wrapInt) else { continue }
            let candidate = WantedTile(tile: Tile(x: x, y: y, z: zoom), worldWrap: wrap)
            guard seen.insert(candidate).inserted else { continue }
            if nearZ14.contains(candidate) { continue }
            if nearCoarser.contains(where: { $0.worldWrap == wrap && $0.tile.sharesGround(with: candidate.tile) }) {
                continue
            }
            result.append(candidate)
        }
        return result
    }

    private static func isHorizonCandidateVisible(_ candidate: WantedTile,
                                                  flatRenderState: FlatRenderState,
                                                  maxHeightWorld: Float,
                                                  liftWorldZ: Float = 0,
                                                  frustum: Frustum) -> Bool {
        let originAndSize = ImmersiveMapProjection.flatTileOriginAndSize(
            x: candidate.tile.x,
            y: candidate.tile.y,
            z: candidate.tile.z,
            worldWrap: candidate.worldWrap,
            flatRenderPan: flatRenderState.pan,
            renderMapSize: flatRenderState.renderMapSize
        )
        let halfSize = originAndSize.z * 0.5
        let halfHeight = max(maxHeightWorld, 0) * 0.5
        let center = SIMD3<Float>(originAndSize.x + halfSize,
                                  originAndSize.y + halfSize,
                                  liftWorldZ + halfHeight)
        let radius = simd_length(SIMD3<Float>(halfSize, halfSize, halfHeight))
        return radius > 0 && frustum.isSphereVisible(center: center, radius: radius)
    }

    func contributePassAvailability(settings _: ImmersiveMapSettings,
                                    builder: inout RenderPassAvailabilityBuilder) {
        builder.sceneModelsEnabled = builder.sceneModelsEnabled || drawItems.isEmpty == false
    }

    func encode(layer: RenderLayer, encoder: MTLRenderCommandEncoder, frameContext: FrameContext) {
        switch layer {
        case .sceneModels:
            guard drawItems.isEmpty == false else { return }
            let shadowBinding = ShadowReceiverBinding.resolve(frameContext: frameContext,
                                                              shadowMapTexture: shadowMapTextureProvider(),
                                                              fallbackTexture: shadowFallbackTexture)
            GroundFogUniform.bind(GroundFogUniform.resolveForBuildings(frameContext: frameContext), encoder: encoder)
            // The bias is the frame's settings' at the camera's zoom
            // (`ModelArchiveSettings.depthBias`), read here so the debug
            // panel's drag applies live.
            let depthBias = frameContext.services.settings.modelArchive.depthBias(atZoom: frameContext.planningZoom)
            ModelTileDrawer.draw(renderEncoder: encoder,
                                 cameraUniform: frameContext.cameraUniform,
                                 shadowBinding: shadowBinding,
                                 items: drawItems,
                                 depthBias: depthBias,
                                 nightFactor: frameContext.nightFactor,
                                 pipeline: pipeline,
                                 surfaceMaskState: surfaceMaskState,
                                 depthDisabledState: depthDisabledState)
        case .shadowCasters, .farShadowCasters:
            guard let slot = ShadowCascadeSlot(casterLayer: layer),
                  let lightProjectionView = frameContext.shadowFrameState?.lightProjectionView(for: slot),
                  shadowCasterItems.isEmpty == false else { return }
            ModelTileDrawer.drawShadowCasters(renderEncoder: encoder,
                                              lightProjectionView: lightProjectionView,
                                              items: shadowCasterItems,
                                              pipeline: pipeline,
                                              extrudedDepthState: extrudedDepthState)
        default:
            return
        }
    }

    /// Draws archive model tiles into the mirrored half-res planar water reflection pass.
    /// Zero cost when water reflection is inactive (not called).
    func encodeReflection(encoder: MTLRenderCommandEncoder,
                          mirrorPV: simd_float4x4,
                          mirrorEye: SIMD3<Float>,
                          waterClipZ: Float,
                          cameraEye: SIMD3<Float>,
                          metersPerUnit: Float,
                          depthState: MTLDepthStencilState) {
        guard drawItems.isEmpty == false, let groundFog = lastGroundFog else { return }
        let mirrorCam = CameraUniform(matrix: mirrorPV, eye: mirrorEye, padding: 0)
        ModelTileDrawer.drawReflection(renderEncoder: encoder,
                                       mirrorCameraUniform: mirrorCam,
                                       waterClipZ: waterClipZ,
                                       cameraEye: cameraEye,
                                       metersPerUnit: metersPerUnit,
                                       groundFog: groundFog,
                                       items: drawItems,
                                       nightFactor: lastNightFactor,
                                       pipeline: pipeline,
                                       depthState: depthState,
                                       shadowFallbackTexture: shadowFallbackTexture)
    }

    func handleMemoryWarning() {
        store?.handleMemoryWarning()
        horizonStore?.handleMemoryWarning()
    }
}
