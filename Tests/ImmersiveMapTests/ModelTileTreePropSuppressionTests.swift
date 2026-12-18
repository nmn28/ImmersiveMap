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
}
