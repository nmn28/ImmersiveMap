// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import Metal

/// Draws the trees of the flat map's woods and parks: the engine's tree
/// models (`TreeModelStore`), instanced over each tile's trees
/// (`TreeInstance`, placed by the parser), opaque into the world pass
/// with the buildings. Which model a tile's trees are drawn from follows the
/// land it is in (`TreeZones`). The trees draw from the map's tiles
/// (`TreeCoveragePlanner`), off the ground the frame's buildings stand on
/// (`TreeBuildingClearance`), from the camera zoom the settings name (`TreeSettings.minimumZoom`), and rise
/// out of the ground with the buildings (`ExtrusionRise`). Below
/// `TreeSettings.fullDensityZoom` a tile draws a prefix of its trees,
/// which are sorted by priority, so the trees thin evenly with the
/// distance and a far zoom's trees are among a near zoom's. The trees
/// stand on the plane: at their zooms the ground relief is not drawn.
///
/// Their shadows are not the shadow map's: each tree's model is laid flat on
/// the ground along the sun's rays and drawn into the ground shadow mask
/// (Trees.metal), which the ground and the roads read, with the shadow map's
/// strength and fade, and not at all while the shadows are off. Runs after
/// `GroundShadowMaskRenderSubsystem`, which fills the mask first.
final class TreeRenderSubsystem: RenderSubsystem {
    let name: String = "Trees"

    private let modelStore: TreeModelStore
    private let zones: TreeZones?
    private let pipeline: TreePipeline
    /// World-pass trees: scene depth plus the tile-priority stencil test,
    /// raising the surface mask bit where a tree stands, as a building.
    private let stencilTestState: MTLDepthStencilState
    private let depthDisabledState: MTLDepthStencilState
    private var settings: ImmersiveMapSettings.TreeSettings
    private var riseSeconds: TimeInterval
    private var rise = ExtrusionRise<VisibleTile>()
    private var items: [TreeDrawer.Item] = []
    private struct EndureTreeFilterEntry {
        weak var tile: MetalTile?
        let suppressionVersion: UInt64
        let sourceBufferId: ObjectIdentifier
        let sourceOffset: Int
        let trees: TreeBuildingClearance.Trees?
    }

    private var suppressionFootprints: ArchiveModelFootprintIndex = .empty
    private var level = 0
    private let buildingClearance = TreeBuildingClearance()
    private var endureTreeFilterCache: [ObjectIdentifier: EndureTreeFilterEntry] = [:]
    private var endureTreeFilterVersion: UInt64 = 0

    init(modelStore: TreeModelStore,
         pipeline: TreePipeline,
         stencilTestState: MTLDepthStencilState,
         depthDisabledState: MTLDepthStencilState,
         settings: ImmersiveMapSettings.TreeSettings,
         riseSeconds: TimeInterval) {
        self.modelStore = modelStore
        zones = TreeZones.bundled()
        assert(zones != nil, "The tree zones are missing from the package resources")
        self.pipeline = pipeline
        self.stencilTestState = stencilTestState
        self.depthDisabledState = depthDisabledState
        self.settings = settings
        self.riseSeconds = riseSeconds
    }

    func update(frameContext: FrameContext) {
        // The frame's settings: a change applies to the open map.
        settings = frameContext.services.settings.scene.trees
        riseSeconds = frameContext.services.settings.scene.extrusion.riseSeconds
        let zoom = frameContext.planningZoom
        let isRaised = settings.isEnabled
            && frameContext.renderSurfaceMode == .flat
            && zoom >= settings.minimumZoom
        let placements = frameContext.state[TilePlacementState.self].treePlaceTilesContext.tilePlacements
        let drawnKeys: [VisibleTile?] = placements.map { placement in
            guard isRaised, placement.metalTile.tileBuffers.treesCount > 0 else { return nil }
            return placement.placeIn
        }
        let time = frameContext.time
        rise.advance(keys: drawnKeys.compactMap { $0 },
                     time: time,
                     seconds: riseSeconds,
                     overlaps: Self.overlap)
        // The share of a tile's trees drawn at this zoom: all from the
        // full-density zoom, halving with every zoom below it.
        let share = Float(min(1, pow(2.0, zoom - settings.fullDensityZoom)))
        level = zoom >= settings.nearDetailZoom ? 0 : 1

        // Archive model footprints and G3 Endure tree suppression populated earlier this frame.
        let sceneModelState = frameContext.state[SceneModelFrameState.self]
        suppressionFootprints = sceneModelState.archiveModelFootprints
        let endureTreeSuppression = sceneModelState.endureTreeSuppression
        if endureTreeSuppression.version != endureTreeFilterVersion {
            endureTreeFilterCache.removeAll(keepingCapacity: true)
            endureTreeFilterVersion = endureTreeSuppression.version
        }
        let roofs = frameContext.state[BuildingFrameState.self].roofs
        items.removeAll(keepingCapacity: true)
        for (index, placement) in placements.enumerated() {
            guard let key = drawnKeys[index] else { continue }
            let scale = rise.heightScale(of: key, time: time)
            guard scale > 0 else { continue }
            // G3 O(1) fast path: skip whole z >= 15 tile covered by dense Endure CHM trees (`>= 30` trees).
            if endureTreeSuppression.isTileCovered(placement.metalTile.tile) {
                continue
            }
            guard let cleared = buildingClearance.trees(of: placement.metalTile, off: roofs) else { continue }
            let trees: TreeBuildingClearance.Trees
            if placement.metalTile.tile.z >= EndureTreeSuppressionState.minimumZoom
                && endureTreeSuppression.sparseFootprints.isEmpty == false {
                guard let filtered = filterTreesAgainstEndureSparse(
                    tile: placement.metalTile,
                    source: cleared,
                    suppression: endureTreeSuppression
                ) else {
                    continue
                }
                trees = filtered
            } else {
                trees = cleared
            }
            let ranges = TreeDrawer.Item.instanceRanges(count: trees.instances.count,
                                                        starts: trees.quarterStarts,
                                                        quarters: placement.quarters,
                                                        share: share)
            items.append(TreeDrawer.Item(placement: placement,
                                         stands: zones?.stands(in: placement.metalTile.tile)
                                             ?? [TreeZones.Stand(kind: .broadleaf, share: .all)],
                                         instances: trees.instances, instanceRanges: ranges, riseScale: scale))
        }
        frameContext.state[ExtrusionRiseFrameState.self].isRising = frameContext.state[ExtrusionRiseFrameState.self].isRising || rise.isAnimating
    }

    private func filterTreesAgainstEndureSparse(
        tile: MetalTile,
        source: TreeBuildingClearance.Trees,
        suppression: EndureTreeSuppressionState
    ) -> TreeBuildingClearance.Trees? {
        let tileObjId = ObjectIdentifier(tile)
        let sourceBufId = ObjectIdentifier(source.instances.buffer)
        if let entry = endureTreeFilterCache[tileObjId],
           entry.tile === tile,
           entry.suppressionVersion == suppression.version,
           entry.sourceBufferId == sourceBufId,
           entry.sourceOffset == source.instances.offset {
            return entry.trees
        }
        let raw = UnsafeBufferPointer(
            start: (source.instances.buffer.contents() + source.instances.offset)
                .assumingMemoryBound(to: TreeInstance.self),
            count: source.instances.count
        )
        let result: TreeBuildingClearance.Trees?
        if let kept = suppression.filterTrees(raw, tile: tile.tile, quarterStarts: source.quarterStarts) {
            if kept.trees.isEmpty {
                result = nil
            } else if let buffer = source.instances.buffer.device.makeBuffer(
                bytes: kept.trees,
                length: kept.trees.count * MemoryLayout<TreeInstance>.stride,
                options: .storageModeShared
            ) {
                buffer.label = "Trees \(tile.tile.z)/\(tile.tile.x)/\(tile.tile.y) off Endure trees"
                result = TreeBuildingClearance.Trees(
                    instances: TileBufferView(buffer: buffer, offset: 0, count: kept.trees.count),
                    quarterStarts: kept.quarterStarts
                )
            } else {
                result = source
            }
        } else {
            result = source
        }
        endureTreeFilterCache[tileObjId] = EndureTreeFilterEntry(
            tile: tile,
            suppressionVersion: suppression.version,
            sourceBufferId: sourceBufId,
            sourceOffset: source.instances.offset,
            trees: result
        )
        if endureTreeFilterCache.count > 64 {
            endureTreeFilterCache = endureTreeFilterCache.filter { $0.value.tile != nil }
        }
        return result
    }

    /// Whether two squares share ground: one of them holds the other, in
    /// the same world copy.
    private static func overlap(_ lhs: VisibleTile, _ rhs: VisibleTile) -> Bool {
        guard lhs.worldWrap == rhs.worldWrap else { return false }
        let (coarse, fine) = lhs.z <= rhs.z ? (lhs, rhs) : (rhs, lhs)
        return fine.tile.findParentTile(atZoom: coarse.z) == coarse.tile
    }

    func encode(layer: RenderLayer, encoder: MTLRenderCommandEncoder, frameContext: FrameContext) {
        guard frameContext.renderSurfaceMode == .flat,
              items.isEmpty == false else {
            return
        }
        let lightDirection = frameContext.services.settings.scene.light.direction
        // The models that have landed, each in its colours
        // (`ImmersiveMapTreePalette`), the settings' style's, read every frame.
        let meshes = modelStore.meshes
        let palettes = frameContext.services.settings.mapStyle.frameLook.treePalettes
        let species = ImmersiveMapTreeKind.allCases.compactMap { kind in
            meshes[kind].map { TreeDrawer.Species(kind: kind, mesh: $0, palette: palettes[kind.rawValue]) }
        }
        switch layer {
        case .buildingExtrusion:
            GroundFogUniform.bind(GroundFogUniform.resolveForBuildings(frameContext: frameContext), encoder: encoder)
            TreeDrawer.draw(renderEncoder: encoder,
                            cameraUniform: frameContext.cameraUniform,
                            items: items,
                            species: species,
                            level: level,
                            zoom: frameContext.planningZoom,
                            flatRenderState: frameContext.resolvedPresentation.flatRenderState,
                            lightDirection: lightDirection,
                            suppressionFootprints: suppressionFootprints,
                            pipeline: pipeline,
                            stencilTestState: stencilTestState,
                            depthDisabledState: depthDisabledState)
        case .groundShadowMask:
            guard let shadowState = ShadowPassGateResolver.resolve(frameContext: frameContext) else { return }
            TreeDrawer.drawShadows(renderEncoder: encoder,
                                   cameraUniform: frameContext.cameraUniform,
                                   shadowUniform: shadowState.shadowUniform,
                                   items: items,
                                   species: species,
                                   level: level,
                                   zoom: frameContext.planningZoom,
                                   flatRenderState: frameContext.resolvedPresentation.flatRenderState,
                                   lightDirection: lightDirection,
                                   suppressionFootprints: suppressionFootprints,
                                   pipeline: pipeline,
                                   depthDisabledState: depthDisabledState)
        default:
            return
        }
    }

}
