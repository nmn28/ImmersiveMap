// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

@testable import ImmersiveMap
import CoreGraphics
import ImageIO
import Metal
import simd
import UniformTypeIdentifiers
import XCTest

final class SkinnedGLBAndTerrainAPITests: XCTestCase {
    private func makeDeviceOrSkip() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device is unavailable")
        }
        return device
    }

    // MARK: - Skinned GLB Loader

    func testLoadsSkinnedGLBWithEmbeddedPNGTextureAndJoints() throws {
        let device = try makeDeviceOrSkip()
        let glbData = try makeTestGLB(includeSkinning: true, includeNormals: true, includePNGTexture: true)

        let mesh = try SkinnedGLBLoader.load(data: glbData, device: device)
        XCTAssertTrue(mesh.isSkinned)
        XCTAssertEqual(mesh.skinnedPrimitives.count, 1)

        let primitive = try XCTUnwrap(mesh.skinnedPrimitives.first)
        XCTAssertEqual(primitive.vertexCount, 3)
        XCTAssertEqual(primitive.indexCount, 3)
        XCTAssertEqual(primitive.indexType, .uint16)
        XCTAssertEqual(primitive.vertexBuffer.length, 3 * SkinnedGLBLoader.vertexStride)
        XCTAssertNotNil(primitive.material.baseColorTexture)
        XCTAssertEqual(primitive.material.baseColor.x, 0.8, accuracy: 1e-4)
        XCTAssertEqual(primitive.material.baseColor.y, 0.4, accuracy: 1e-4)
        XCTAssertEqual(primitive.material.baseColor.z, 0.2, accuracy: 1e-4)
        XCTAssertEqual(primitive.material.baseColor.w, 1.0, accuracy: 1e-4)

        let vertices = primitive.vertexBuffer.contents().bindMemory(to: SkinnedGLBLoader.Vertex.self, capacity: 3)
        XCTAssertEqual(vertices[0].j0, 1)
        XCTAssertEqual(vertices[0].j1, 2)
        XCTAssertEqual(vertices[0].w0, 0.75, accuracy: 1e-4)
        XCTAssertEqual(vertices[0].w1, 0.25, accuracy: 1e-4)
        XCTAssertEqual(vertices[0].u, 0.0, accuracy: 1e-4)
        XCTAssertEqual(vertices[0].v, 0.0, accuracy: 1e-4)
        XCTAssertGreaterThan(mesh.costInBytes, 0)
    }

    func testLoadsNonSkinnedGLBWithoutNormalsGeneratesNormalsAndDefaultWeights() throws {
        let device = try makeDeviceOrSkip()
        let glbData = try makeTestGLB(includeSkinning: false, includeNormals: false, includePNGTexture: false)

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("test-nonskinned-\(UUID().uuidString)")
            .appendingPathExtension("glb")
        try glbData.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }

        let mesh = try SceneModelAssetLoader.load(url: url, device: device)
        XCTAssertTrue(mesh.isSkinned)
        let primitive = try XCTUnwrap(mesh.skinnedPrimitives.first)
        let vertices = primitive.vertexBuffer.contents().bindMemory(to: SkinnedGLBLoader.Vertex.self, capacity: 3)

        // Triangle in XY plane (0,0,0), (1,0,0), (0,1,0) -> CCW normal is +Z.
        XCTAssertEqual(vertices[0].nx, 0, accuracy: 1e-4)
        XCTAssertEqual(vertices[0].ny, 0, accuracy: 1e-4)
        XCTAssertEqual(vertices[0].nz, 1, accuracy: 1e-4)

        // Default non-skinned weights = (1,0,0,0), joints = (0,0,0,0).
        XCTAssertEqual(vertices[0].j0, 0)
        XCTAssertEqual(vertices[0].j1, 0)
        XCTAssertEqual(vertices[0].w0, 1.0, accuracy: 1e-4)
        XCTAssertEqual(vertices[0].w1, 0.0, accuracy: 1e-4)
    }

    func testSceneModelControllerJointMatricesTriggerRedrawAndCleanup() {
        final class Owner {}
        final class Counter { var count = 0 }

        let controller = ImmersiveMapSceneModelsController()
        let owner = Owner()
        let counter = Counter()
        controller.setChangeHandler({ counter.count += 1 }, owner: owner)

        let source = ImmersiveMapSceneModel.Source.glb(data: Data([1, 2, 3, 4]), cacheKey: "avatar-test")
        controller.add(ImmersiveMapSceneModel(id: 42,
                                              source: source,
                                              coordinate: GeoCoordinate(latitude: 40.0, longitude: -105.27)))
        XCTAssertEqual(counter.count, 1)

        var identityFloats = [Float](repeating: 0, count: 16)
        identityFloats[0] = 1
        identityFloats[5] = 1
        identityFloats[10] = 1
        identityFloats[15] = 1
        controller.setJointMatrices(identityFloats, for: 42)
        XCTAssertEqual(counter.count, 2, "Updating joint matrices must request a frame redraw")
        XCTAssertEqual(controller.jointMatrices(for: 42)?.floats.count, 16)

        controller.remove(id: 42)
        XCTAssertNil(controller.jointMatrices(for: 42), "Removing a model must drop its stored joint matrices")
    }

    @MainActor
    func testSkinnedGLBRendersOffscreenAndRespondsToJointMatrices() async throws {
        var settings = ImmersiveMapSettings.day
        settings.modelArchive.archiveURL = nil
        let harness = try OffscreenFrameHarness.makeOrSkip(settings: settings, size: 128)
        harness.setCameraPosition(ImmersiveMapCameraPosition(latitudeDegrees: 40.0,
                                                             longitudeDegrees: -105.27,
                                                             zoom: 15.0,
                                                             pitch: 0.7))
        let baseline = try await harness.renderFrame(at: OffscreenFrameHarness.frameTime(0))

        // Build a large double-sided skinned GLB triangle from in-memory Data.
        let glbData = try makeTestGLB(includeSkinning: true, includeNormals: true, includePNGTexture: true)
        let modelId: UInt64 = 99
        harness.sceneModels.add(ImmersiveMapSceneModel(
            id: modelId,
            source: .glb(data: glbData, cacheKey: "offscreen-skinned-triangle"),
            coordinate: GeoCoordinate(latitude: 40.0, longitude: -105.27),
            fitDiameterMeters: 200))

        // Wait for async GLB load and first skinned draw (identity bind pose).
        var bindPoseFrame: RenderedFrame?
        for frameIndex in 1 ... 100 {
            let frame = try await harness.renderFrame(at: OffscreenFrameHarness.frameTime(frameIndex))
            if frame != baseline {
                bindPoseFrame = frame
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        let renderedBindPose = try XCTUnwrap(bindPoseFrame, "Skinned GLB model must alter rendered pixels once loaded")

        // Push a translated joint palette for joints 0..2 and verify the GPU moves the mesh.
        let shift = Matrix.translationMatrix(x: 0.4, y: 0.2, z: 0.0)
        harness.sceneModels.setJointMatrices([shift, shift, shift], for: modelId)
        let posedFrame = try await harness.renderFrame(at: OffscreenFrameHarness.frameTime(101))
        XCTAssertNotEqual(posedFrame, renderedBindPose,
                          "Updating joint matrices must visibly deform/move the rendered skinned mesh on GPU")
    }

    // MARK: - Terrain Height API & Relief Loaded Notification

    @MainActor
    func testTerrainControllerSamplesElevationAndNotifiesOnReliefLoaded() async throws {
        let device = try makeDeviceOrSkip()

        final class FixedTerrainSource: GroundReliefTerrainSource, @unchecked Sendable {
            let expectedTile: Tile
            let heightMetres: Float

            init(expectedTile: Tile, heightMetres: Float) {
                self.expectedTile = expectedTile
                self.heightMetres = heightMetres
            }

            func heights(of tile: Tile) async throws -> GroundReliefTerrainResponse {
                guard tile == expectedTile else {
                    return .missing
                }
                let size = 4
                return .heights(GroundReliefHeights(size: size,
                                                    metres: Array(repeating: heightMetres, count: size * size)))
            }
        }

        final class ReliefEventSink: RenderFrameEventSink, @unchecked Sendable {
            let onRelief: @Sendable () -> Void
            init(onRelief: @escaping @Sendable () -> Void) { self.onRelief = onRelief }
            func invalidate(_ reason: RenderInvalidationReason) {}
            func applyActivityState(_ state: RenderActivityState) {}
            func updateSelectionPickData(_ pickData: [any SelectionPickData]) {}
            func completeSceneModelPathAnimations(_ results: [SceneModelPathAnimationResult]) {}
            func updateDebugOverlayHUDSnapshot(_ snapshot: DebugOverlayHUDSnapshot?) {}
            func updateAnnotationProjectionSnapshot(_ snapshot: AnnotationProjectionSnapshot) {}
            func reliefTileDidLoad() { onRelief() }
        }

        let lon = -105.2705
        let lat = 40.0150
        let merc = ImmersiveMapProjection.worldMercator(latitude: lat * .pi / 180.0,
                                                        longitude: lon * .pi / 180.0)
        let zoom = 12
        let tile = Tile.containing(normalizedWorld: merc, zoom: zoom)

        let settings = ImmersiveMapSettings.day.tiles.groundRelief
        let store = GroundReliefStore(device: device,
                                      settings: settings,
                                      source: FixedTerrainSource(expectedTile: tile, heightMetres: 1655.0),
                                      occlusionKey: GroundReliefOcclusion.Key(style: ImmersiveMapSettings.day.mapStyle.frameLook.terrainOcclusion))

        let controller = ImmersiveMapTerrainController()
        let runtime = ImmersiveMapTerrainRuntime()
        runtime.attachController(controller)
        runtime.attachStore(store)

        XCTAssertNil(controller.elevation(longitude: lon, latitude: lat),
                     "Before relief tiles load, elevation must return nil")

        let loadedExpectation = expectation(description: "onReliefLoaded fired")
        controller.onReliefLoaded = {
            loadedExpectation.fulfill()
        }
        let sink = ReliefEventSink {
            Task { @MainActor in
                runtime.handleReliefTileDidLoad()
            }
        }
        store.eventSink = sink

        store.request(tiles: [tile])
        await fulfillment(of: [loadedExpectation], timeout: 3.0)

        let sampled = try XCTUnwrap(controller.elevation(longitude: lon, latitude: lat))
        // Half-float precision at 1655 m is ~1 m.
        XCTAssertEqual(sampled, 1655.0, accuracy: 2.0)
    }

    // MARK: - GLB Builder Helper

    private func makeTestGLB(includeSkinning: Bool,
                             includeNormals: Bool,
                             includePNGTexture: Bool) throws -> Data {
        var bin = Data()

        func appendAligned(_ chunk: Data) -> (offset: Int, length: Int) {
            while bin.count % 4 != 0 { bin.append(0) }
            let offset = bin.count
            bin.append(chunk)
            return (offset, chunk.count)
        }

        func floatData(_ values: [Float]) -> Data {
            values.withUnsafeBytes { Data($0) }
        }

        let posSpan = appendAligned(floatData([
            0, 0, 0,
            1, 0, 0,
            0, 1, 0
        ]))
        let idxSpan = appendAligned([UInt16(0), UInt16(1), UInt16(2)].withUnsafeBytes { Data($0) })
        let uvSpan = appendAligned(floatData([
            0, 0,
            1, 0,
            0, 1
        ]))

        var bufferViews: [[String: Any]] = [
            ["buffer": 0, "byteOffset": posSpan.offset, "byteLength": posSpan.length],
            ["buffer": 0, "byteOffset": idxSpan.offset, "byteLength": idxSpan.length],
            ["buffer": 0, "byteOffset": uvSpan.offset, "byteLength": uvSpan.length]
        ]
        var accessors: [[String: Any]] = [
            ["bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"],
            ["bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"],
            ["bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"]
        ]
        var attributes: [String: Int] = [
            "POSITION": 0,
            "TEXCOORD_0": 2
        ]

        if includeNormals {
            let normSpan = appendAligned(floatData([
                0, 0, 1,
                0, 0, 1,
                0, 0, 1
            ]))
            let bvIndex = bufferViews.count
            bufferViews.append(["buffer": 0, "byteOffset": normSpan.offset, "byteLength": normSpan.length])
            let accIndex = accessors.count
            accessors.append(["bufferView": bvIndex, "componentType": 5126, "count": 3, "type": "VEC3"])
            attributes["NORMAL"] = accIndex
        }

        if includeSkinning {
            let jointsData = Data([
                1, 2, 0, 0,
                1, 2, 0, 0,
                1, 2, 0, 0
            ])
            let jointsSpan = appendAligned(jointsData)
            let jointsBV = bufferViews.count
            bufferViews.append(["buffer": 0, "byteOffset": jointsSpan.offset, "byteLength": jointsSpan.length])
            let jointsAcc = accessors.count
            accessors.append(["bufferView": jointsBV, "componentType": 5121, "count": 3, "type": "VEC4"])
            attributes["JOINTS_0"] = jointsAcc

            let weightsSpan = appendAligned(floatData([
                0.75, 0.25, 0, 0,
                0.75, 0.25, 0, 0,
                0.75, 0.25, 0, 0
            ]))
            let weightsBV = bufferViews.count
            bufferViews.append(["buffer": 0, "byteOffset": weightsSpan.offset, "byteLength": weightsSpan.length])
            let weightsAcc = accessors.count
            accessors.append(["bufferView": weightsBV, "componentType": 5126, "count": 3, "type": "VEC4"])
            attributes["WEIGHTS_0"] = weightsAcc
        }

        var pbr: [String: Any] = [
            "baseColorFactor": [0.8, 0.4, 0.2, 1.0]
        ]
        var textures: [[String: Any]] = []
        var images: [[String: Any]] = []

        if includePNGTexture {
            let pngData = try make2x2PNG()
            let pngSpan = appendAligned(pngData)
            let pngBV = bufferViews.count
            bufferViews.append(["buffer": 0, "byteOffset": pngSpan.offset, "byteLength": pngSpan.length])
            images.append(["bufferView": pngBV, "mimeType": "image/png"])
            textures.append(["source": 0])
            pbr["baseColorTexture"] = ["index": 0]
        }

        while bin.count % 4 != 0 { bin.append(0) }

        var gltf: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": [["mesh": 0]],
            "meshes": [[
                "primitives": [[
                    "attributes": attributes,
                    "indices": 1,
                    "material": 0
                ]]
            ]],
            "materials": [[
                "pbrMetallicRoughness": pbr,
                "doubleSided": true
            ]],
            "accessors": accessors,
            "bufferViews": bufferViews,
            "buffers": [["byteLength": bin.count]]
        ]
        if textures.isEmpty == false {
            gltf["textures"] = textures
            gltf["images"] = images
        }

        var jsonData = try JSONSerialization.data(withJSONObject: gltf, options: [])
        while jsonData.count % 4 != 0 { jsonData.append(0x20) } // space-pad JSON chunk per GLB spec

        let totalLength = UInt32(12 + 8 + jsonData.count + 8 + bin.count)
        var glb = Data()
        func appendUInt32LE(_ value: UInt32) {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { glb.append(contentsOf: $0) }
        }
        appendUInt32LE(0x46546C67) // glTF
        appendUInt32LE(2)          // version 2
        appendUInt32LE(totalLength)
        appendUInt32LE(UInt32(jsonData.count))
        appendUInt32LE(0x4E4F534A) // JSON
        glb.append(jsonData)
        appendUInt32LE(UInt32(bin.count))
        appendUInt32LE(0x004E4942) // BIN\0
        glb.append(bin)
        return glb
    }

    private func make2x2PNG() throws -> Data {
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        var pixels: [UInt8] = [
            255, 0, 0, 255,   0, 255, 0, 255,
            0, 0, 255, 255,   255, 255, 255, 255
        ]
        let context = try XCTUnwrap(CGContext(data: &pixels,
                                              width: 2,
                                              height: 2,
                                              bitsPerComponent: 8,
                                              bytesPerRow: 8,
                                              space: colorSpace,
                                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let cgImage = try XCTUnwrap(context.makeImage())
        let data = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, cgImage, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return data as Data
    }
}
