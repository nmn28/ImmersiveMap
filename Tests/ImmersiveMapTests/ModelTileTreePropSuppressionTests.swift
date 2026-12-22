// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import CoreGraphics
import Foundation
@testable import ImmersiveMap
import Metal
import ModelTileFormat
import simd
import XCTest

final class ModelTileTreePropSuppressionTests: XCTestCase {
    // London Stadium (Queen Elizabeth Olympic Park) coordinates.
    private static let londonStadiumLat = 51.5387
    private static let londonStadiumLng = -0.0166

    /// Verifies that Endure instanced props (e.g. T3 Köppen trees/scatter) inside a loaded
    /// archive model's footprint/AABB (London Stadium) are suppressed (both render & pick)
    /// while a prop just outside is preserved, and unloading the model tile restores both.
    func testEndureInstancedPropSuppressedInsideArchiveModelFootprintAndPreservedOutside() {
        let stadiumLat = Self.londonStadiumLat
        let stadiumLng = Self.londonStadiumLng
        let renderMapSize = 512.0 * pow(2.0, 15.0)
        let merc = ImmersiveMapProjection.worldMercator(latitude: stadiumLat * .pi / 180.0,
                                                        longitude: stadiumLng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)
        let flatState = FlatRenderState(pan: flatPan, renderMapSize: renderMapSize)

        let tile = Tile.containing(normalizedWorld: merc, zoom: 15)
        let placement = ModelTileRenderSubsystem.placement(of: tile, worldWrap: 0, flatRenderState: flatState)
        let metersPerTileUnit = ModelTileRenderSubsystem.metersPerTileUnit(for: tile)

        // Convert stadium centre to tile space (0...4096) and construct a 120 m x 120 m stadium AABB.
        let stadiumWorldXY = ImmersiveMapProjection.flatWorldPosition(
            latitude: stadiumLat * .pi / 180.0,
            longitude: stadiumLng * .pi / 180.0,
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize
        )
        let stadiumTileX = (stadiumWorldXY.x - placement.origin.x) / placement.scale
        let stadiumTileY = (stadiumWorldXY.y - placement.origin.y) / placement.scale
        let halfTileUnits = 60.0 / metersPerTileUnit

        var loadedFootprints = ArchiveModelFootprintIndex.empty
        loadedFootprints.append(
            boundsMin: SIMD3<Float>(stadiumTileX - halfTileUnits, stadiumTileY - halfTileUnits, 0),
            boundsMax: SIMD3<Float>(stadiumTileX + halfTileUnits, stadiumTileY + halfTileUnits, 45.0 / metersPerTileUnit),
            tileOrigin: placement.origin,
            tileScale: placement.scale
        )

        // Prop A: directly inside London Stadium pitch.
        let insideLat = stadiumLat
        let insideLng = stadiumLng
        // Prop B: ~95 m east of stadium centre (35 m outside the 60 m half-width AABB).
        let cosLat = cos(stadiumLat * .pi / 180.0)
        let outsideLat = stadiumLat
        let outsideLng = stadiumLng + 95.0 / (111_320.0 * cosLat)

        // 1. Before model tile loads: neither prop is suppressed.
        XCTAssertFalse(EndureWorldRenderSubsystem.shouldSuppressInstancedProp(
            latitude: insideLat, longitude: insideLng,
            flatRenderPan: flatPan, renderMapSize: renderMapSize,
            archiveFootprints: .empty
        ))
        XCTAssertFalse(EndureWorldRenderSubsystem.shouldSuppressInstancedProp(
            latitude: outsideLat, longitude: outsideLng,
            flatRenderPan: flatPan, renderMapSize: renderMapSize,
            archiveFootprints: .empty
        ))

        // 2. After London Stadium model tile loads: inside prop is suppressed, outside prop is preserved!
        XCTAssertTrue(EndureWorldRenderSubsystem.shouldSuppressInstancedProp(
            latitude: insideLat, longitude: insideLng,
            flatRenderPan: flatPan, renderMapSize: renderMapSize,
            archiveFootprints: loadedFootprints
        ), "Instanced prop inside London Stadium footprint MUST be suppressed")
        XCTAssertFalse(EndureWorldRenderSubsystem.shouldSuppressInstancedProp(
            latitude: outsideLat, longitude: outsideLng,
            flatRenderPan: flatPan, renderMapSize: renderMapSize,
            archiveFootprints: loadedFootprints
        ), "Instanced prop just outside London Stadium footprint MUST be preserved")

        // 3. Also verify EndurePickMath skips the suppressed prop while keeping the outside prop pickable.
        let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(latitudeRadians: stadiumLat * .pi / 180.0,
                                                                  renderMapSize: renderMapSize))
        let propBatch = EndureInstancedBatchPayload(
            batchKey: "trees",
            assetId: "oak",
            instances: [
                EndureInstanceInput(id: "tree-inside-stadium", latitude: insideLat, longitude: insideLng, boundingRadiusMeters: 15),
                EndureInstanceInput(id: "tree-outside-stadium", latitude: outsideLat, longitude: outsideLng, boundingRadiusMeters: 15),
            ],
            revision: 1
        )
        let viewport = CGSize(width: 200, height: 200)
        let proj = Matrix.perspectiveMatrix(fovRadians: 0.6, aspect: 1.0, near: 1 * upm, far: 1000 * upm)

        func pickLookingDown(atLat lat: Double, lng: Double, footprints: ArchiveModelFootprintIndex) -> EndurePickResult? {
            let targetXY = ImmersiveMapProjection.flatWorldPosition(
                latitude: lat * .pi / 180.0, longitude: lng * .pi / 180.0,
                flatRenderPan: flatPan, renderMapSize: renderMapSize
            )
            let target = SIMD3<Float>(targetXY.x, targetXY.y, 0)
            let eye = SIMD3<Float>(targetXY.x, targetXY.y - 1 * upm, 120 * upm)
            let pv = proj * Matrix.lookAt(eye: eye, center: target, up: SIMD3<Float>(0, 1, 0))
            let frameState = EndurePickFrameState(
                projectionView: pv,
                inverseProjectionView: pv.inverse,
                cameraEyeWorld: eye,
                flatRenderPan: flatPan,
                renderMapSize: renderMapSize,
                isFlatMode: true,
                reliefDatumMetres: 0,
                reliefStrength: 0,
                reliefUnitsPerMetre: 0,
                archiveModelFootprints: footprints
            )
            return EndurePickMath.pick(
                viewPoint: CGPoint(x: 100, y: 100),
                viewportSize: viewport,
                frameState: frameState,
                instancedBatches: ["trees": propBatch],
                buildingTiles: [:],
                kitTiles: [:],
                waterTiles: [:],
                elevationSampler: nil,
                sceneModelHitTester: nil
            )
        }

        // With stadium loaded, ray onto inside prop must NOT hit "tree-inside-stadium".
        let insidePickLoaded = pickLookingDown(atLat: insideLat, lng: insideLng, footprints: loadedFootprints)
        if case .prop = insidePickLoaded {
            XCTFail("Suppressed prop inside London Stadium must not be picked, got \(String(describing: insidePickLoaded))")
        }
        // Outside prop IS still picked!
        let outsidePickLoaded = pickLookingDown(atLat: outsideLat, lng: outsideLng, footprints: loadedFootprints)
        if case let .prop(_, _, instanceId, _, _, _) = outsidePickLoaded {
            XCTAssertEqual(instanceId, "tree-outside-stadium")
        } else {
            XCTFail("Expected outside prop to remain pickable, got \(String(describing: outsidePickLoaded))")
        }

        // 4. After model tile unloads: inside prop is immediately restored!
        let insidePickUnloaded = pickLookingDown(atLat: insideLat, lng: insideLng, footprints: .empty)
        if case let .prop(_, _, instanceId, _, _, _) = insidePickUnloaded {
            XCTAssertEqual(instanceId, "tree-inside-stadium")
        } else {
            XCTFail("Expected inside prop to be restored after archive model unloads, got \(String(describing: insidePickUnloaded))")
        }
    }

    /// End-to-end Metal GPU test proving built-in ImmersiveMap instanced trees (`TreeDrawer` + `Trees.metal`)
    /// are suppressed when inside an archive model's footprint/AABB (London Stadium) while a tree just
    /// outside renders normally, and unloading the archive model restores both trees immediately.
    func testBuiltInInstancedTreesSuppressedInsideArchiveModelFootprintOnMetalGPU() async throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // Load real built-in broadleaf tree mesh from package resources.
        let treeURL = try XCTUnwrap(bundle.url(forResource: ImmersiveMapTreeKind.broadleaf.resourceName,
                                               withExtension: TreeModelStore.resourceExtension))
        let treeData = try Data(contentsOf: treeURL)
        let treeContents = try TreeModelContents.read(treeData)
        let treeMesh = try await TreeModelMesh.make(contents: treeContents,
                                                    data: treeData,
                                                    fileURL: treeURL,
                                                    device: device)

        let pipeline = TreePipeline(metalDevice: device,
                                    pixelFormat: .bgra8Unorm,
                                    library: library,
                                    sampleCount: 1)
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .lessEqual
        depthDesc.isDepthWriteEnabled = true
        let stencilTestState = try XCTUnwrap(device.makeDepthStencilState(descriptor: depthDesc))
        let depthDisabledDesc = MTLDepthStencilDescriptor()
        depthDisabledDesc.depthCompareFunction = .always
        depthDisabledDesc.isDepthWriteEnabled = false
        let depthDisabledState = try XCTUnwrap(device.makeDepthStencilState(descriptor: depthDisabledDesc))

        // Tile containing London Stadium (51.5387, -0.0166) at z15.
        let stadiumLat = Self.londonStadiumLat
        let stadiumLng = Self.londonStadiumLng
        let renderMapSize = 512.0 * pow(2.0, 15.0)
        let merc = ImmersiveMapProjection.worldMercator(latitude: stadiumLat * .pi / 180.0,
                                                        longitude: stadiumLng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)
        let flatState = FlatRenderState(pan: flatPan, renderMapSize: renderMapSize)
        let tile = Tile.containing(normalizedWorld: merc, zoom: 15)
        let placementInfo = ModelTileRenderSubsystem.placement(of: tile, worldWrap: 0, flatRenderState: flatState)
        let metersPerTileUnit = ModelTileRenderSubsystem.metersPerTileUnit(for: tile)

        // Two trees in tile space:
        //   Tree 0 (left):  inside London Stadium AABB [1400..2200, 1600..2400] at (1800, 2000)
        //   Tree 1 (right): just outside London Stadium AABB at (2700, 2000)
        let treeHeightTileUnits = 25.0 / metersPerTileUnit
        let instances = [
            TreeInstance(position: SIMD2<Float>(1800, 2000), height: treeHeightTileUnits, rotation: 0, tint: 0.5),
            TreeInstance(position: SIMD2<Float>(2700, 2000), height: treeHeightTileUnits, rotation: 0, tint: 0.5),
        ]
        let instBuffer = try XCTUnwrap(device.makeBuffer(
            bytes: instances,
            length: instances.count * MemoryLayout<TreeInstance>.stride,
            options: .storageModeShared
        ))
        var tileBuffers = try TileBuffersFixtures.makeEmptyTileBuffers()
        let treeView = TileBufferView(buffer: instBuffer, offset: 0, count: instances.count)
        tileBuffers.trees = treeView
        let metalTile = MetalTile(tile: tile, tileBuffers: tileBuffers)
        let placeTile = PlaceTile(metalTile: metalTile, placeIn: VisibleTile(tile: tile, worldWrap: 0))
        let drawItem = TreeDrawer.Item(placement: placeTile,
                                       stands: [TreeZones.Stand(kind: .broadleaf, share: .all)],
                                       instances: treeView,
                                       instanceRanges: [0..<instances.count],
                                       riseScale: 1.0)

        // Archive model footprint covering Tree 0 (1400..2200, 1600..2400) and excluding Tree 1 (2700, 2000).
        var footprints = ArchiveModelFootprintIndex.empty
        footprints.append(
            boundsMin: SIMD3<Float>(1400, 1600, 0),
            boundsMax: SIMD3<Float>(2200, 2400, 150),
            tileOrigin: placementInfo.origin,
            tileScale: placementInfo.scale
        )

        // Orthographic top-down camera framing tile X in [1300, 3200], Y in [1400, 2600] in flat world space.
        let minWorldX = placementInfo.origin.x + 1300 * placementInfo.scale
        let maxWorldX = placementInfo.origin.x + 3200 * placementInfo.scale
        let minWorldY = placementInfo.origin.y + 1400 * placementInfo.scale
        let maxWorldY = placementInfo.origin.y + 2600 * placementInfo.scale
        let spanX = maxWorldX - minWorldX
        let spanY = maxWorldY - minWorldY
        let maxWorldZ = 400 * placementInfo.scale
        let ortho = simd_float4x4(columns: (
            SIMD4<Float>(2.0 / spanX, 0, 0, 0),
            SIMD4<Float>(0, 2.0 / spanY, 0, 0),
            SIMD4<Float>(0, 0, -1.0 / maxWorldZ, 0),
            SIMD4<Float>(-(minWorldX + maxWorldX) / spanX,
                         -(minWorldY + maxWorldY) / spanY,
                         1.0,
                         1.0)
        ))
        let cameraUniform = CameraUniform(
            matrix: ortho,
            eye: SIMD3<Float>((minWorldX + maxWorldX) * 0.5, (minWorldY + maxWorldY) * 0.5, maxWorldZ),
            padding: 0
        )

        let width = 160
        let height = 100
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false)
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        let colorTex = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))

        let depthTexDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .mapDepthStencil, width: width, height: height, mipmapped: false)
        depthTexDesc.usage = [.renderTarget]
        depthTexDesc.storageMode = .private
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthTexDesc))

        let palette = ImmersiveMapSettings.day.mapStyle.frameLook.treePalettes[ImmersiveMapTreeKind.broadleaf.rawValue]
        let species = [TreeDrawer.Species(kind: .broadleaf, mesh: treeMesh, palette: palette)]

        func renderTrees(suppressionFootprints: ArchiveModelFootprintIndex) throws -> [UInt8] {
            let cmdBuf = try XCTUnwrap(queue.makeCommandBuffer())
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = colorTex
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
            pass.depthAttachment.texture = depthTex
            pass.depthAttachment.loadAction = .clear
            pass.depthAttachment.storeAction = .dontCare
            pass.depthAttachment.clearDepth = 1.0
            pass.stencilAttachment.texture = depthTex
            pass.stencilAttachment.loadAction = .clear
            pass.stencilAttachment.storeAction = .dontCare
            pass.stencilAttachment.clearStencil = 0

            let enc = try XCTUnwrap(cmdBuf.makeRenderCommandEncoder(descriptor: pass))
            GroundFogUniform.bind(.disabled, encoder: enc)
            TreeDrawer.draw(renderEncoder: enc,
                            cameraUniform: cameraUniform,
                            items: [drawItem],
                            species: species,
                            level: 0,
                            zoom: 16.0,
                            flatRenderState: flatState,
                            lightDirection: SIMD3<Float>(0.3, 0.4, 0.85),
                            suppressionFootprints: suppressionFootprints,
                            pipeline: pipeline,
                            stencilTestState: stencilTestState,
                            depthDisabledState: depthDisabledState)
            enc.endEncoding()
            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
            XCTAssertNil(cmdBuf.error)

            var pixels = [UInt8](repeating: 0, count: width * height * 4)
            colorTex.getBytes(&pixels, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
            return pixels
        }

        func countNonBlackPixels(_ pixels: [UInt8], xRange: Range<Int>) -> Int {
            var count = 0
            for py in 0..<height {
                for px in xRange {
                    let o = (py * width + px) * 4
                    if pixels[o] > 5 || pixels[o + 1] > 5 || pixels[o + 2] > 5 {
                        count += 1
                    }
                }
            }
            return count
        }

        // Left half (x 0..<80) contains Tree 0 (inside stadium); right half (x 80..<160) contains Tree 1 (outside).
        let suppressedPixels = try renderTrees(suppressionFootprints: footprints)
        let insideCountSuppressed = countNonBlackPixels(suppressedPixels, xRange: 0..<80)
        let outsideCountSuppressed = countNonBlackPixels(suppressedPixels, xRange: 80..<160)
        XCTAssertEqual(insideCountSuppressed, 0, "Tree inside London Stadium archive model AABB must render 0 pixels")
        XCTAssertGreaterThan(outsideCountSuppressed, 20, "Tree just outside archive model AABB must be preserved")

        // Unload archive model -> both trees render immediately!
        let restoredPixels = try renderTrees(suppressionFootprints: .empty)
        let insideCountRestored = countNonBlackPixels(restoredPixels, xRange: 0..<80)
        let outsideCountRestored = countNonBlackPixels(restoredPixels, xRange: 80..<160)
        XCTAssertGreaterThan(insideCountRestored, 20, "Tree inside footprint must be restored once archive model unloads")
        XCTAssertGreaterThan(outsideCountRestored, 20)

        print("TREE_SUPPRESSION_PROOF suppressed_inside_px=\(insideCountSuppressed) preserved_outside_px=\(outsideCountSuppressed) restored_inside_px=\(insideCountRestored) restored_outside_px=\(outsideCountRestored)")
    }

    /// Verifies crown-radius foliage clearance across procedural, kit, and archive/landmark footprints,
    /// non-tile prop_* batches, non-foliage street furniture preservation, and landmark immunity.
    func testFoliageCrownRadiusClearanceCoversProceduralKitArchiveNonTileFurnitureAndLandmarks() {
        let tileCenter = EndureWorldRenderSubsystem.tileCenterGeo(z: 15, x: 5269, y: 12708)
        let kitCenter = EndureWorldRenderSubsystem.tileCenterGeo(z: 15, x: 5268, y: 12708)

        func geoOffset(originLat: Double, originLng: Double, eastM: Double, northM: Double) -> (lat: Double, lng: Double) {
            let oLatRad = originLat * .pi / 180.0
            let oNorm = ImmersiveMapProjection.worldMercator(latitude: oLatRad, longitude: originLng * .pi / 180.0)
            let mPerNorm = 40_075_016.686 * max(abs(cos(oLatRad)), 1e-6)
            let nx = oNorm.x + eastM / mPerNorm
            let ny = oNorm.y - northM / mPerNorm
            let lat = atan(sinh(.pi * (1.0 - 2.0 * ny))) * 180.0 / .pi
            let lng = (nx - 0.5) * 360.0
            return (lat, lng)
        }

        // Y-up input vertices with horizontal crown radius 4.0 m (`hypot(4, 0) = 4.0` in X/Z plane).
        let verts: [EndureInstancedVertex] = [
            EndureInstancedVertex(pos: SIMD3<Float>(0, 0, 0), normal: SIMD3<Float>(0, 1, 0), uv: .zero, windFlex: 0),
            EndureInstancedVertex(pos: SIMD3<Float>(4, 8, 0), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(1, 0), windFlex: 1),
            EndureInstancedVertex(pos: SIMD3<Float>(0, 8, -4), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0, 1), windFlex: 1),
        ]
        let vertData = verts.withUnsafeBytes { Data($0) }
        let localR = EndureWorldRenderSubsystem.computeVertexHorizontalRadiusXZ(
            data: vertData,
            stride: MemoryLayout<EndureInstancedVertex>.stride
        )
        XCTAssertEqual(localR, 4.0, accuracy: 1e-5)
        XCTAssertTrue(EndureWorldRenderSubsystem.isEndureFoliageAssetId("h4bp_tree_oak_m_flat"))
        XCTAssertTrue(EndureWorldRenderSubsystem.isEndureFoliageAssetId("tp_palm_tall"))
        XCTAssertTrue(EndureWorldRenderSubsystem.isEndureFoliageAssetId("bush_round"))
        XCTAssertTrue(EndureWorldRenderSubsystem.isEndureFoliageAssetId("shrub_01"))
        XCTAssertTrue(EndureWorldRenderSubsystem.isEndureFoliageAssetId("cactus_saguaro"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isEndureFoliageAssetId("wisl_53_table"))
        XCTAssertFalse(EndureWorldRenderSubsystem.isEndureFoliageAssetId("bench_wood_01"))
        XCTAssertEqual(
            EndureWorldRenderSubsystem.propBuildingClearanceRadiusMeters(assetId: "h4bp_tree_oak_m_flat", localRadiusXZ: localR, scale: SIMD3<Float>(1, 1, 1)),
            4.0,
            accuracy: 1e-5
        )
        XCTAssertEqual(
            EndureWorldRenderSubsystem.propBuildingClearanceRadiusMeters(assetId: "wisl_53_table", localRadiusXZ: 1.2, scale: SIMD3<Float>(1, 1, 1)),
            0.0,
            accuracy: 1e-6
        )

        // Procedural building span [-10, +10] east x [-10, +10] north (Y-up: X east, Y up, Z north).
        let procSpan = EndureBuildingPickSpan(
            osmId: 1001,
            seed: 1.0,
            minMeters: SIMD3<Float>(-10, 0, -10),
            maxMeters: SIMD3<Float>(10, 20, 10)
        )
        let kitSpan = EndureBuildingPickSpan(
            osmId: 2002,
            seed: 2.0,
            minMeters: SIMD3<Float>(-8, 0, -8),
            maxMeters: SIMD3<Float>(8, 16, 8)
        )
        let procBounds = EndureWorldRenderSubsystem.computeBuildingSpanBounds(
            originLat: tileCenter.lat, originLng: tileCenter.lng, spans: [procSpan]
        )
        let kitBounds = EndureWorldRenderSubsystem.computeBuildingSpanBounds(
            originLat: kitCenter.lat, originLng: kitCenter.lng, spans: [kitSpan]
        )
        let procSources: [(bounds: EndureWorldRenderSubsystem.BuildingSpanBounds?, spans: [EndureBuildingPickSpan])] = [(procBounds, [procSpan])]
        let kitSources: [(bounds: EndureWorldRenderSubsystem.BuildingSpanBounds?, spans: [EndureBuildingPickSpan])] = [(kitBounds, [kitSpan])]
        let bothSources = procSources + kitSources

        // Archive model / landmark footprint covering [-5, +5] east x [55, 65] north from tileCenter.
        let renderMapSize = 512.0 * pow(2.0, 15.0)
        let centerMerc = ImmersiveMapProjection.worldMercator(latitude: tileCenter.lat * .pi / 180.0, longitude: tileCenter.lng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: centerMerc)
        let arcSW = geoOffset(originLat: tileCenter.lat, originLng: tileCenter.lng, eastM: -5, northM: 55)
        let arcNE = geoOffset(originLat: tileCenter.lat, originLng: tileCenter.lng, eastM: 5, northM: 65)
        let swXY = ImmersiveMapProjection.flatWorldPosition(latitude: arcSW.lat * .pi / 180.0, longitude: arcSW.lng * .pi / 180.0, flatRenderPan: flatPan, renderMapSize: renderMapSize)
        let neXY = ImmersiveMapProjection.flatWorldPosition(latitude: arcNE.lat * .pi / 180.0, longitude: arcNE.lng * .pi / 180.0, flatRenderPan: flatPan, renderMapSize: renderMapSize)
        var archiveFootprints = ArchiveModelFootprintIndex.empty
        archiveFootprints.boxes.append(SIMD4<Float>(min(swXY.x, neXY.x), min(swXY.y, neXY.y), max(swXY.x, neXY.x), max(swXY.y, neXY.y)))

        // 1. Tree with trunk 2.0 m outside procedural building (east = 12.0 m) & crown_r = 4.0 m -> SUPPRESSED!
        let pos2m = geoOffset(originLat: tileCenter.lat, originLng: tileCenter.lng, eastM: 12.0, northM: 0.0)
        let tree2m = EndureInstanceInput(id: "t-2m", latitude: pos2m.lat, longitude: pos2m.lng)
        XCTAssertTrue(EndureWorldRenderSubsystem.isInstanceSuppressedByBuildingClearance(
            assetId: "h4bp_tree_oak_m_flat", localRadiusXZ: localR, input: tree2m, isStaticTileProp: true,
            flatRenderPan: flatPan, renderMapSize: renderMapSize, archiveFootprints: .empty, buildingSpanSources: procSources
        ))

        // 2. Tree with trunk 5.5 m outside procedural building (east = 15.5 m) & crown_r = 4.0 m -> KEPT!
        let pos55m = geoOffset(originLat: tileCenter.lat, originLng: tileCenter.lng, eastM: 15.5, northM: 0.0)
        let tree55m = EndureInstanceInput(id: "t-55m", latitude: pos55m.lat, longitude: pos55m.lng)
        XCTAssertFalse(EndureWorldRenderSubsystem.isInstanceSuppressedByBuildingClearance(
            assetId: "h4bp_tree_oak_m_flat", localRadiusXZ: localR, input: tree55m, isStaticTileProp: true,
            flatRenderPan: flatPan, renderMapSize: renderMapSize, archiveFootprints: .empty, buildingSpanSources: procSources
        ))

        // 3. Tree overlapping kit building span by crown radius (cross-tile) -> SUPPRESSED!
        let posKit = geoOffset(originLat: kitCenter.lat, originLng: kitCenter.lng, eastM: 10.0, northM: 0.0)
        let treeKit = EndureInstanceInput(id: "t-kit", latitude: posKit.lat, longitude: posKit.lng)
        XCTAssertTrue(EndureWorldRenderSubsystem.isInstanceSuppressedByBuildingClearance(
            assetId: "h4bp_tree_oak_m_flat", localRadiusXZ: localR, input: treeKit, isStaticTileProp: true,
            flatRenderPan: flatPan, renderMapSize: renderMapSize, archiveFootprints: .empty, buildingSpanSources: kitSources
        ))

        // 4. Tree overlapping archive model / landmark footprint by crown radius -> SUPPRESSED!
        let posArc = geoOffset(originLat: tileCenter.lat, originLng: tileCenter.lng, eastM: 7.0, northM: 60.0)
        let treeArc = EndureInstanceInput(id: "t-arc", latitude: posArc.lat, longitude: posArc.lng)
        XCTAssertTrue(EndureWorldRenderSubsystem.isInstanceSuppressedByBuildingClearance(
            assetId: "h4bp_tree_oak_m_flat", localRadiusXZ: localR, input: treeArc, isStaticTileProp: true,
            flatRenderPan: flatPan, renderMapSize: renderMapSize, archiveFootprints: archiveFootprints, buildingSpanSources: []
        ))

        // 5. Non-tile prop_* tree batch overlapping procedural building -> SUPPRESSED!
        XCTAssertTrue(EndureWorldRenderSubsystem.isInstanceSuppressedByBuildingClearance(
            assetId: "h4bp_tree_oak_m_flat", localRadiusXZ: localR, input: tree2m, isStaticTileProp: false,
            flatRenderPan: flatPan, renderMapSize: renderMapSize, archiveFootprints: .empty, buildingSpanSources: bothSources
        ))

        // 6. Café table (wisl_53_table, non-foliage) 0.7 m from building wall -> NOT SUPPRESSED!
        let posTable = geoOffset(originLat: tileCenter.lat, originLng: tileCenter.lng, eastM: 10.7, northM: 0.0)
        let cafeTable = EndureInstanceInput(id: "tbl", latitude: posTable.lat, longitude: posTable.lng)
        XCTAssertFalse(EndureWorldRenderSubsystem.isInstanceSuppressedByBuildingClearance(
            assetId: "wisl_53_table", localRadiusXZ: 1.2, input: cafeTable, isStaticTileProp: true,
            flatRenderPan: flatPan, renderMapSize: renderMapSize, archiveFootprints: archiveFootprints, buildingSpanSources: bothSources
        ))
        XCTAssertFalse(EndureWorldRenderSubsystem.isInstanceSuppressedByBuildingClearance(
            assetId: "wisl_53_table", localRadiusXZ: 1.2, input: cafeTable, isStaticTileProp: false,
            flatRenderPan: flatPan, renderMapSize: renderMapSize, archiveFootprints: archiveFootprints, buildingSpanSources: bothSources
        ))

        // 7. Landmark (`isLandmark == true`) -> NEVER SUPPRESSED!
        let landmark = EndureInstanceInput(id: "lmk", latitude: tileCenter.lat, longitude: tileCenter.lng, isLandmark: true)
        XCTAssertFalse(EndureWorldRenderSubsystem.isInstanceSuppressedByBuildingClearance(
            assetId: "h4bp_tree_oak_m_flat", localRadiusXZ: localR, input: landmark, isStaticTileProp: true,
            flatRenderPan: flatPan, renderMapSize: renderMapSize, archiveFootprints: archiveFootprints, buildingSpanSources: bothSources
        ))
    }
}
