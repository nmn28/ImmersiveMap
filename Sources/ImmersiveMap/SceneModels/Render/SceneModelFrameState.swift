// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import ModelTileFormat
import simd

/// One model tile that casts into the frame's shadow map: the loaded tile,
/// the copy of the world it draws in and the step of its rise it casts at.
/// Its models never move, so the rendered shadow map serves until the set
/// of them changes.
struct StaticModelCasterKey: Hashable {
    let tile: ObjectIdentifier
    let worldWrap: Int8
    let landmarksOnly: Bool
    /// The step of its rise out of the ground the tile casts at
    /// (`ShadowMapReuseController.riseStep`), 1 at full height: a step up
    /// changes the casters.
    var riseStep: Float = 1

    init(tile: ObjectIdentifier, worldWrap: Int8, landmarksOnly: Bool = false, riseStep: Float = 1) {
        self.tile = tile
        self.worldWrap = worldWrap
        self.landmarksOnly = landmarksOnly
        self.riseStep = riseStep
    }
}

/// The map's own buildings a frame leaves out, by tile feature id: a model
/// drawn this frame stands in for each.
///
/// An id names a building only within a zoom. The deepest map tiles carry
/// one feature per OSM element, and the tiles above them merge buildings
/// into groups that go by the id of one member, so the same id is one
/// building in one zoom and a group of buildings in another. A model tile
/// therefore lists what it replaces zoom by zoom (`byMapTileZoom`), and a
/// map tile takes the list of its own zoom.
struct ReplacedBuildings: Equatable {
    static let none = ReplacedBuildings()

    /// Left out of the map tiles of one zoom, by that zoom.
    var byMapTileZoom: [Int: Set<UInt64>] = [:]
    /// Building OSM feature IDs hidden explicitly by the app (for example,
    /// replaced by procedural landmarks, kit buildings, or user overrides).
    var appHiddenOsmIds: Set<UInt64> = []
    /// Map tiles whose plain building extrusions are atomically replaced by
    /// loaded procedural building tiles (zero double buildings).
    var proceduralCoveredTiles: Set<Tile> = []

    var isEmpty: Bool {
        byMapTileZoom.values.allSatisfy(\.isEmpty)
            && appHiddenOsmIds.isEmpty
            && proceduralCoveredTiles.isEmpty
    }

    /// All OSM IDs replaced by `ModelArchive` tiles across every zoom level.
    var allModelArchiveIds: Set<UInt64> {
        var result: Set<UInt64> = []
        for ids in byMapTileZoom.values {
            result.formUnion(ids)
        }
        return result
    }

    /// The ids left out of a map tile of `zoom`: the list of that zoom, and
    /// for a tile deeper than every list the deepest one, since the tiles
    /// below the archive's deepest carry the same one feature per element.
    /// A shallower tile with no list of its own takes none: its ids are
    /// groups the deeper lists know nothing of. `appHiddenOsmIds` are always
    /// included across every zoom.
    func ids(forMapTileZoom zoom: Int) -> Set<UInt64> {
        var result: Set<UInt64>
        if let exact = byMapTileZoom[zoom] {
            result = exact
        } else if let deepest = byMapTileZoom.keys.max(), zoom > deepest {
            result = byMapTileZoom[deepest] ?? []
        } else {
            result = []
        }
        if appHiddenOsmIds.isEmpty == false {
            result.formUnion(appHiddenOsmIds)
        }
        return result
    }

    /// True when `tile` is completely covered by one or more procedural
    /// building tiles (exact match, ancestor match, or all four child quarters).
    func isTileCoveredByProcedural(_ tile: Tile) -> Bool {
        guard proceduralCoveredTiles.isEmpty == false else {
            return false
        }
        if proceduralCoveredTiles.contains(tile) {
            return true
        }
        for covered in proceduralCoveredTiles {
            if covered.z < tile.z, tile.findParentTile(atZoom: covered.z) == covered {
                return true
            }
        }
        if tile.z < ImmersiveMapTileID.maximumZoom {
            var coveredQuarters = 0
            for quarter in 0..<TileQuarters.count {
                let child = TileQuarters.child(of: tile, quarter: quarter)
                if proceduralCoveredTiles.contains(child) {
                    coveredQuarters += 1
                }
            }
            if coveredQuarters == TileQuarters.count {
                return true
            }
        }
        return false
    }

    /// Returns a 4-bit mask of quarters (`TileQuarters`) of `tile` that are
    /// NOT covered by procedural building tiles (`TileQuarters.all` when none
    /// of its children are covered, `0` when all four are covered).
    func visibleQuarterMask(for tile: Tile) -> UInt8 {
        guard proceduralCoveredTiles.isEmpty == false else {
            return TileQuarters.all
        }
        if isTileCoveredByProcedural(tile) {
            return 0
        }
        guard tile.z < ImmersiveMapTileID.maximumZoom else {
            return TileQuarters.all
        }
        var mask: UInt8 = 0
        for quarter in 0..<TileQuarters.count {
            let child = TileQuarters.child(of: tile, quarter: quarter)
            if proceduralCoveredTiles.contains(child) == false {
                mask |= UInt8(1 << quarter)
            }
        }
        return mask
    }

    mutating func formUnion(byMapTileZoom other: [Int: Set<UInt64>]) {
        for (zoom, ids) in other {
            byMapTileZoom[zoom, default: []].formUnion(ids)
        }
    }
}

/// Cache-invalidation signature for Endure shadow casters (procedural buildings,
/// pack-building kits, and lifted model tiles): includes terrain version, datum,
/// relief strength, world scale, and active caster identity hash so shadow maps
/// re-render whenever terrain lifts change.
struct EndureShadowSignature: Equatable {
    let reliefVersion: UInt64
    let datumMetres: Float
    let strength: Float
    let worldUnitsPerMetre: Float
    let castersHash: Int
}

/// Snapshot of a model-archive tile drawn on the current frame, carried from
/// `ModelTileRenderSubsystem` to `EndureWorldRenderSubsystem` -> `EndurePickFrameState`
/// so unified ray-picking tests against exact drawn archive/landmark transforms.
struct DrawnArchiveModelTile: Equatable, Sendable {
    let tileKey: String
    /// Tile-space (`0...4096`, Z up) to flat-world transform including terrain
    /// `liftWorldZ` and extrusion-rise `-depth`.
    let modelMatrix: matrix_float4x4
    let inverseModelMatrix: matrix_float4x4
    let landmarksOnly: Bool
    let pickableModels: [ModelTilePickableModel]
}

/// 2D flat-world XY footprints (`SIMD4(minX, minY, maxX, maxY)`) of all loaded
/// and active archive models on the current frame. Shared by both
/// `TreeRenderSubsystem` (built-in instanced trees) and `EndureWorldRenderSubsystem` /
/// `EndurePickMath` (Endure instanced props) so any tree or prop falling inside an
/// archive model's footprint/AABB is suppressed whenever model tiles load or unload,
/// regardless of tile load order.
struct ArchiveModelFootprintIndex: Equatable, Sendable {
    static let empty = ArchiveModelFootprintIndex()

    /// Each entry is `(minX, minY, maxX, maxY)` in flat render-world XY.
    var boxes: [SIMD4<Float>] = []

    var isEmpty: Bool { boxes.isEmpty }

    mutating func append(boundsMin: SIMD3<Float>,
                         boundsMax: SIMD3<Float>,
                         tileOrigin: SIMD3<Float>,
                         tileScale: Float) {
        let x0 = tileOrigin.x + boundsMin.x * tileScale
        let y0 = tileOrigin.y + boundsMin.y * tileScale
        let x1 = tileOrigin.x + boundsMax.x * tileScale
        let y1 = tileOrigin.y + boundsMax.y * tileScale
        let loX = min(x0, x1)
        let loY = min(y0, y1)
        let hiX = max(x0, x1)
        let hiY = max(y0, y1)
        guard loX.isFinite, loY.isFinite, hiX.isFinite, hiY.isFinite,
              hiX > loX, hiY > loY else {
            return
        }
        boxes.append(SIMD4<Float>(loX, loY, hiX, hiY))
    }

    func contains(flatWorldXY point: SIMD2<Float>) -> Bool {
        for box in boxes {
            if point.x >= box.x && point.x <= box.z &&
               point.y >= box.y && point.y <= box.w {
                return true
            }
        }
        return false
    }

    func overlapping(minXY: SIMD2<Float>, maxXY: SIMD2<Float>) -> [SIMD4<Float>] {
        guard boxes.isEmpty == false else { return [] }
        var result: [SIMD4<Float>] = []
        for box in boxes {
            if box.z >= minXY.x && box.x <= maxXY.x &&
               box.w >= minXY.y && box.y <= maxXY.y {
                result.append(box)
            }
        }
        return result
    }
}

struct SceneModelFrameState {
    static let empty = SceneModelFrameState(hasActiveAnimations: false,
                                            hasShadowCasters: false,
                                            hasDrawnModels: false,
                                            pathAnimationResults: [])

    var hasActiveAnimations: Bool
    /// At least one model survived light-frustum culling this frame; feeds the
    /// shadow-pass gate together with the building-caster check.
    var hasShadowCasters: Bool
    /// At least one of those casters can move between frames (the app's
    /// scene models): the shadow
    /// map is rendered again every frame while one is in it.
    var hasMovingShadowCasters = false
    /// The casters that never move, the models of the model tiles. The
    /// shadow map is rendered again when this set changes.
    var staticShadowCasters: Set<StaticModelCasterKey> = []
    /// Endure & lifted-caster shadow reuse signature (`relief.version + datumMetres + strength`).
    var endureShadowSignature: EndureShadowSignature? = nil
    /// The map's own buildings this frame leaves out (`TileBuildingRange`):
    /// a model drawn this frame stands in for each, and lists its
    /// building's outline and parts one by one. A building is named only
    /// once its model is loaded and shown, so there is never a frame with
    /// neither.
    var replacedBuildings = ReplacedBuildings.none
    /// At least one model draws in the world pass this frame.
    var hasDrawnModels: Bool
    /// Path animations that ended on this frame, with the transform they left
    /// the model at; the engine forwards them so the controller's descriptor
    /// stays truthful and the app's completion fires exactly once.
    var pathAnimationResults: [SceneModelPathAnimationResult]
    /// Model-archive and landmark tiles drawn in view on this frame, used for
    /// unified 3D building/landmark ray-picking.
    var drawnArchiveModelTiles: [DrawnArchiveModelTile] = []
    /// Flat-world 2D footprints/AABBs of all active archive models on this frame,
    /// used to suppress overlapping built-in trees and Endure instanced props.
    var archiveModelFootprints: ArchiveModelFootprintIndex = .empty
}

extension SceneModelFrameState: FrameState {
    init() {
        self = .empty
    }
}

/// What the model tiles tell the frame (`FrameStateBoard`), set in `update`
/// by `ModelTileRenderSubsystem`.
struct ModelTileFrameState: FrameState {
    /// The model tiles still on their way this frame with nothing drawn in
    /// their place, each of the zoom of its level of detail
    /// (`ModelTileDetail.tileZoom`): the buildings under them wait, so the
    /// ones a model stands in for are left out from their first frame
    /// instead of standing until the model comes. A tile whose ground
    /// another level's tiles draw meanwhile is not here: those models have
    /// the buildings out already.
    var pendingTiles: Set<Tile> = []
    /// The zoom of the frame's finest map tiles
    /// (`VisibleContentState.tileZoomLevel`), `Int.max` while the models are
    /// not raised: a map tile of it stands for its ground at the finer
    /// levels' zooms too.
    var baseMapZoom: Int = .max

    /// Whether a model tile over a map tile's ground is still on its way:
    /// the one the map tile lies in, of any level of detail, or, for a map
    /// tile of the frame's base zoom, one of the finer model tiles
    /// under it, which that map tile asked for (`wantedTiles`). Any other
    /// map tile coarser than the model tile does not wait for it, as a map
    /// tile coarser than every level never did.
    func isPending(over mapTile: Tile) -> Bool {
        guard pendingTiles.isEmpty == false else { return false }
        if mapTile.z >= baseMapZoom,
           pendingTiles.contains(where: { $0.z > mapTile.z && $0.findParentTile(atZoom: mapTile.z) == mapTile }) {
            return true
        }
        return ModelTileDetail.allCases.contains { detail in
            mapTile.findParentTile(atZoom: detail.tileZoom).map(pendingTiles.contains) ?? false
        }
    }
}
