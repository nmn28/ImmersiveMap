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

    /// True when `tile` or any descendant of `tile` at any finer zoom (`z+1`, `z+2`, ...)
    /// is in `proceduralCoveredTiles`.
    private func hasCoveredDescendantOrExact(_ tile: Tile) -> Bool {
        if proceduralCoveredTiles.contains(tile) {
            return true
        }
        for covered in proceduralCoveredTiles where covered.z > tile.z {
            if covered.findParentTile(atZoom: tile.z) == tile {
                return true
            }
        }
        return false
    }

    /// True when `tile` is completely covered by one or more procedural
    /// building tiles (exact match, ancestor match, or all four child quarters
    /// having covered descendants at any finer zoom).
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
                if hasCoveredDescendantOrExact(child) {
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
    /// NOT covered by procedural building tiles at any finer zoom (`z+1`, `z+2`, ...)
    /// (`TileQuarters.all` when no quarter has covered descendants, `0` when all four are covered).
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
            if hasCoveredDescendantOrExact(child) == false {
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
        contains(flatWorldXY: point, padWorld: 0)
    }

    func contains(flatWorldXY point: SIMD2<Float>, padWorld: Float) -> Bool {
        let pad = max(0, padWorld)
        for box in boxes {
            if point.x >= box.x - pad && point.x <= box.z + pad &&
               point.y >= box.y - pad && point.y <= box.w + pad {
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

/// Normalized Web Mercator `[0, 1]` 2D clearance box around a sparse Endure tree placement.
struct EndureTreeFootprint: Equatable, Sendable {
    let minX: Double
    let minY: Double
    let maxX: Double
    let maxY: Double

    @inline(__always)
    func contains(nx: Double, ny: Double) -> Bool {
        nx >= minX && nx <= maxX && ny >= minY && ny <= maxY
    }

    @inline(__always)
    func overlaps(minX rectMinX: Double, minY rectMinY: Double, maxX rectMaxX: Double, maxY rectMaxY: Double) -> Bool {
        maxX >= rectMinX && minX <= rectMaxX && maxY >= rectMinY && minY <= rectMaxY
    }
}

/// G3 Selective Upstream-Tree Suppression state published by `EndureWorldRenderSubsystem`
/// BEFORE `TreeRenderSubsystem` updates:
/// - Uncovered `z15` tiles (`0` Endure trees): nothing suppressed.
/// - Sparse `z15` tiles (`1..29` Endure trees): `8.0 m` normalized Mercator clearance boxes applied on `z >= 15`.
/// - Dense CHM-covered `z15` tiles (`>= 30` Endure trees): O(1) whole-tile suppression on `z >= 15` (`z14` untouched).
struct EndureTreeSuppressionState: Equatable, Sendable {
    static let empty = EndureTreeSuppressionState()
    static let minimumZoom: Int = 15

    var version: UInt64 = 0
    var coveredZ15Tiles: Set<Tile> = []
    var sparseFootprints: [EndureTreeFootprint] = []

    /// O(1) check whether upstream basemap trees in `tile` are wholly suppressed by a dense CHM-covered z15 tile.
    /// Always returns `false` for `tile.z < 15` so `z14` overview forests stay intact.
    func isTileCovered(_ tile: Tile) -> Bool {
        guard tile.z >= Self.minimumZoom, tile.x >= 0, tile.y >= 0, coveredZ15Tiles.isEmpty == false else {
            return false
        }
        let shift = tile.z - 15
        guard shift < 31 else { return false }
        return coveredZ15Tiles.contains(Tile(x: tile.x >> shift, y: tile.y >> shift, z: 15))
    }

    /// Filters a tile's `TreeInstance` buffer against G3 Endure tree suppression using a 16x16 tile-local
    /// spatial grid. Returns `nil` when zero trees are suppressed (fast path: draw original buffer).
    func filterTrees(
        _ trees: UnsafeBufferPointer<TreeInstance>,
        tile: Tile,
        quarterStarts: [Int]
    ) -> (trees: [TreeInstance], quarterStarts: [Int])? {
        guard tile.z >= Self.minimumZoom, trees.isEmpty == false, tile.z <= 24, tile.x >= 0, tile.y >= 0 else {
            return nil
        }
        if isTileCovered(tile) {
            let emptyStarts = quarterStarts.count == TileQuarters.count + 1
                ? Array(repeating: 0, count: TileQuarters.count + 1)
                : []
            return ([], emptyStarts)
        }
        guard sparseFootprints.isEmpty == false else { return nil }

        let tilesPerAxis = Double(1 << tile.z)
        let tileMinX = Double(tile.x) / tilesPerAxis
        let tileMaxX = Double(tile.x + 1) / tilesPerAxis
        let tileMinY = Double(tile.y) / tilesPerAxis
        let tileMaxY = Double(tile.y + 1) / tilesPerAxis

        var overlapping: [EndureTreeFootprint] = []
        for fp in sparseFootprints where fp.overlaps(minX: tileMinX, minY: tileMinY, maxX: tileMaxX, maxY: tileMaxY) {
            overlapping.append(fp)
        }
        guard overlapping.isEmpty == false else { return nil }

        // 16x16 tile-local spatial grid for O(1) lookup per upstream tree.
        let gridDim = 16
        var grid = Array(repeating: [Int](), count: gridDim * gridDim)
        let invTileSpan = tilesPerAxis
        for (fpIdx, fp) in overlapping.enumerated() {
            let cMinX = max(0, min(gridDim - 1, Int(floor((fp.minX - tileMinX) * invTileSpan * Double(gridDim)))))
            let cMaxX = max(0, min(gridDim - 1, Int(floor((fp.maxX - tileMinX) * invTileSpan * Double(gridDim)))))
            let cMinY = max(0, min(gridDim - 1, Int(floor((fp.minY - tileMinY) * invTileSpan * Double(gridDim)))))
            let cMaxY = max(0, min(gridDim - 1, Int(floor((fp.maxY - tileMinY) * invTileSpan * Double(gridDim)))))
            for cy in cMinY...cMaxY {
                let row = cy * gridDim
                for cx in cMinX...cMaxX {
                    grid[row + cx].append(fpIdx)
                }
            }
        }

        let isSuppressed: (SIMD2<Float>) -> Bool = { pos in
            let nx = (Double(tile.x) + Double(pos.x) / 4096.0) / tilesPerAxis
            let ny = (Double(tile.y) + 1.0 - Double(pos.y) / 4096.0) / tilesPerAxis
            let cx = max(0, min(gridDim - 1, Int(floor((nx - tileMinX) * invTileSpan * Double(gridDim)))))
            let cy = max(0, min(gridDim - 1, Int(floor((ny - tileMinY) * invTileSpan * Double(gridDim)))))
            let cell = grid[cy * gridDim + cx]
            for fpIdx in cell {
                if overlapping[fpIdx].contains(nx: nx, ny: ny) {
                    return true
                }
            }
            return false
        }

        // Fast check: avoid allocating a filtered buffer if zero trees collide.
        var anySuppressed = false
        for tree in trees {
            if isSuppressed(tree.position) {
                anySuppressed = true
                break
            }
        }
        guard anySuppressed else { return nil }

        return TreeBuildingClearance.clear(trees, quarterStarts: quarterStarts, covered: isSuppressed)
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
    /// The ids of the models of the model archive the frame draws. A
    /// building that names one (`BuildingTile.modelRanges`) is left out of
    /// the same frame, its shadow too. A model is here only once it is
    /// loaded and shown, so there is never a frame with neither.
    var drawnModelIDs: Set<String> = []
    /// App-hidden OSM IDs, procedural covered tiles, and archive-replaced OSM IDs.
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
    /// G3 selective upstream-tree suppression populated by `EndureWorldRenderSubsystem`
    /// BEFORE `TreeRenderSubsystem` updates (version-cached; 0 per-frame rebuild churn).
    var endureTreeSuppression: EndureTreeSuppressionState = .empty
}

extension SceneModelFrameState: FrameState {
    init() {
        self = .empty
    }
}
