// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import CoreGraphics
import ImageIO
@testable import ImmersiveMap
import Metal
import simd
import UniformTypeIdentifiers
import XCTest

final class EndureReliefLiftsTests: XCTestCase {
    // MARK: - 1. Metal Shader Library Compilation & Offscreen Relief Pipeline Verification

    func testMetalLibraryCompilesAndOffscreenReliefPipelinesRender() throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // Verify every updated Endure + ModelTile shader entry point compiles into default.metallib.
        let functions = Set(library.functionNames)
        for name in [
            "endureBuildingVertex",
            "endureBuildingShadowVertex",
            "endureContactVertex",
            "endureKitTileVertex",
            "endureKitTileShadowVertex",
            "endureWaterVertex",
            "modelTileVertexShader",
            "modelTileFragmentShader",
        ] {
            XCTAssertTrue(functions.contains(name), "Missing Metal shader function \(name)")
        }

        let build = SharedGPUResourceBuild(device: device,
                                           library: library,
                                           resourceBundle: bundle,
                                           pixelFormat: .bgra8Unorm,
                                           sampleCount: 1)
        let resources = EndureSharedResources.make(build)
        let modelTilePipeline = ModelTilePipeline.make(build)
        XCTAssertNotNil(modelTilePipeline.belowGroundClippedPipelineState)
        XCTAssertEqual(resources.fallbackReliefTexture.pixelFormat, .r16Float)
        XCTAssertEqual(resources.fallbackReliefTexture.width, 1)
        XCTAssertEqual(resources.fallbackReliefTexture.height, 1)

        // Create a synthetic 4x4 R16Float heightmap ramping from 60m to 180m.
        let heightTexDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float,
            width: 4,
            height: 4,
            mipmapped: false
        )
        heightTexDesc.usage = [.shaderRead]
        heightTexDesc.storageMode = .shared
        let reliefTex = try XCTUnwrap(device.makeTexture(descriptor: heightTexDesc))
        var halfValues: [UInt16] = []
        for row in 0..<4 {
            for col in 0..<4 {
                let meters = Float(60 + col * 20 + row * 20)
                halfValues.append(Float16(meters).bitPattern)
            }
        }
        halfValues.withUnsafeBytes { raw in
            reliefTex.replace(region: MTLRegionMake2D(0, 0, 4, 4),
                              mipmapLevel: 0,
                              withBytes: raw.baseAddress!,
                              bytesPerRow: 4 * MemoryLayout<UInt16>.stride)
        }

        // Lifted buildings, contact ring, kit tile, and water tile rendered offscreen.
        let width = 128
        let height = 128
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false)
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        let colorTex = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .mapDepthStencil, width: width, height: height, mipmapped: false)
        depthDesc.usage = [.renderTarget]
        depthDesc.storageMode = .private
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthDesc))

        // Top-down ortho mapping world X,Y in [-10, 10] and Z in [-10, 300] to clip space.
        let ortho = simd_float4x4(columns: (
            SIMD4<Float>(0.1, 0, 0, 0),
            SIMD4<Float>(0, 0.1, 0, 0),
            SIMD4<Float>(0, 0, -1.0 / 310.0, 0),
            SIMD4<Float>(0, 0, 300.0 / 310.0, 1)
        ))
        // Local (+X east, +Y up, +Z north) -> World (+X east, +Y north, +Z up) with tile_u = 1.0, originZ = 0.
        let yUpToZUp = simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, 0, 1, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
        var camera = CameraUniform(matrix: ortho, eye: SIMD3<Float>(0, 0, 290), padding: 0)
        var tileTransform = EndureTileTransformUniforms(
            mvp: ortho * yUpToZUp,
            modelToWorld: yUpToZUp,
            cameraLocalPos: SIMD4<Float>(0, 290, 0, 1),
            tileWorldOffset: .zero
        )
        var env = EndureEnvironmentSettings.default.makeUniforms(frameTimeSeconds: 1.0)
        var shadowUniform = ShadowUniform.disabled
        var groundFogUniform = GroundFogUniform.disabled
        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "TestReliefShadowFallback")

        // 1) Procedural building with ordinal 0, per-building lifts (upper=110m, base=105m).
        let bldgVerts: [EndureBuildingVertex] = [
            EndureBuildingVertex(pos: SIMD3<Float>(-8,  0, -8), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(0, 0), seedFacade: SIMD4<Float>(0.2, 1, 3, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-2,  0, -8), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(6, 0), seedFacade: SIMD4<Float>(0.2, 1, 3, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-2, 12, -2), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(6, 12), seedFacade: SIMD4<Float>(0.2, 1, 3, 0)),
            EndureBuildingVertex(pos: SIMD3<Float>(-8, 12, -2), normal: SIMD3<Float>(0, 1, 0), uv: SIMD2<Float>(0.5, 0.5), wallUv: SIMD2<Float>(0, 12), seedFacade: SIMD4<Float>(0.2, 1, 3, 0)),
        ]
        let quadIdx: [UInt32] = [0, 1, 2, 0, 2, 3]
        let bldgVB = try XCTUnwrap(device.makeBuffer(bytes: bldgVerts, length: bldgVerts.count * MemoryLayout<EndureBuildingVertex>.stride))
        let quadIB = try XCTUnwrap(device.makeBuffer(bytes: quadIdx, length: quadIdx.count * MemoryLayout<UInt32>.stride))
        var bldgLifts = [SIMD2<Float>(110, 105)]
        let liftBuf = try XCTUnwrap(device.makeBuffer(bytes: &bldgLifts, length: MemoryLayout<SIMD2<Float>>.stride))
        var bldgReliefUniforms = EndureReliefLiftUniforms(
            frame: SIMD4<Float>(1.0, 50.0, 1.5, 1.0),
            subrect: SIMD4<Float>(0, 0, 1, 1000)
        )

        // 2) Contact-shadow ring (wallUv.x = -2.0 < -1.5, wallUv.y = alpha 0.5)
        let contactVerts: [EndureBuildingVertex] = [
            EndureBuildingVertex(pos: SIMD3<Float>(-8, 0, 2), normal: SIMD3<Float>(0, 1, 0), uv: .zero, wallUv: SIMD2<Float>(-2, 0.6), seedFacade: .zero),
            EndureBuildingVertex(pos: SIMD3<Float>(-2, 0, 2), normal: SIMD3<Float>(0, 1, 0), uv: .zero, wallUv: SIMD2<Float>(-2, 0.6), seedFacade: .zero),
            EndureBuildingVertex(pos: SIMD3<Float>(-2, 0, 8), normal: SIMD3<Float>(0, 1, 0), uv: .zero, wallUv: SIMD2<Float>(-2, 0.6), seedFacade: .zero),
            EndureBuildingVertex(pos: SIMD3<Float>(-8, 0, 8), normal: SIMD3<Float>(0, 1, 0), uv: .zero, wallUv: SIMD2<Float>(-2, 0.6), seedFacade: .zero),
        ]
        let contactVB = try XCTUnwrap(device.makeBuffer(bytes: contactVerts, length: contactVerts.count * MemoryLayout<EndureBuildingVertex>.stride))

        // 3) Kit tile quad (Z-up) in top-right quadrant (x in [2, 8], y in [2, 8])
        let kitVerts: [EndureKitVertex] = [
            EndureKitVertex(pos: SIMD3<Float>(-3, -3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>( 3, -3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>( 3,  3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
            EndureKitVertex(pos: SIMD3<Float>(-3,  3, 0), normal: SIMD3<Float>(0, 0, 1), uv: SIMD2<Float>(0.5, 0.5)),
        ]
        let kitPacked = try XCTUnwrap(EndureKitModuleBufferLayout.makeBuffer(
            device: device, label: "TestReliefKit", vertices: kitVerts, stdIndices: quadIdx, nightIndices: []
        ))
        var kitInstMat = matrix_identity_float4x4
        kitInstMat.columns.3 = SIMD4<Float>(5, 5, 0, 1)
        let kitInst = [EndureKitTileInstance(zUpMatrix: kitInstMat, flags: 0, seed: 0.5)]
        let kitInstBuf = try XCTUnwrap(device.makeBuffer(bytes: kitInst, length: MemoryLayout<EndureKitTileInstance>.stride))
        var kitTileUniform = EndureKitTileUniform(model: matrix_identity_float4x4, originAndScale: SIMD4<Float>(0, 0, 0, 1))
        var kitReliefUniforms = EndureKitReliefUniforms(
            frame: SIMD4<Float>(1.0, 50.0, 1.5, 0),
            subrect: SIMD4<Float>(0, 0, 1, 1000)
        )

        // 4) Water quad (ocean matId = 40) in bottom-right quadrant (x in [2, 8], z in [-8, -2])
        let waterVerts: [EndureWaterVertex] = [
            EndureWaterVertex(pos: SIMD3<Float>(2, 0, -8), normal: SIMD3<Float>(0, 1, 0), materialId: 40),
            EndureWaterVertex(pos: SIMD3<Float>(8, 0, -8), normal: SIMD3<Float>(0, 1, 0), materialId: 40),
            EndureWaterVertex(pos: SIMD3<Float>(8, 0, -2), normal: SIMD3<Float>(0, 1, 0), materialId: 40),
            EndureWaterVertex(pos: SIMD3<Float>(2, 0, -2), normal: SIMD3<Float>(0, 1, 0), materialId: 40),
        ]
        let waterVB = try XCTUnwrap(device.makeBuffer(bytes: waterVerts, length: waterVerts.count * MemoryLayout<EndureWaterVertex>.stride))
        var waterReliefUniforms = EndureWaterReliefUniforms(
            frame: SIMD4<Float>(1.0, 50.0, 1.5, 1.0),
            subrect: SIMD4<Float>(0, 0, 1, 1000)
        )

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
        enc.setCullMode(.none)
        enc.setDepthStencilState(resources.surfaceMaskState)
        enc.setStencilReferenceValue(TileSourceStencilPriority.surfaceMaskBit)
        enc.setFragmentBytes(&groundFogUniform, length: MemoryLayout<GroundFogUniform>.stride, index: 12)

        // Building with GPU relief lifts
        enc.setRenderPipelineState(resources.buildingPipeline)
        enc.setVertexBuffer(bldgVB, offset: 0, index: 0)
        enc.setVertexBytes(&tileTransform, length: MemoryLayout<EndureTileTransformUniforms>.stride, index: 1)
        enc.setVertexBytes(&camera, length: MemoryLayout<CameraUniform>.stride, index: 2)
        enc.setVertexBytes(&bldgReliefUniforms, length: MemoryLayout<EndureReliefLiftUniforms>.stride, index: 3)
        enc.setVertexBuffer(liftBuf, offset: 0, index: 4)
        enc.setVertexTexture(reliefTex, index: 0)
        enc.setVertexSamplerState(resources.reliefSampler, index: 0)
        enc.setFragmentBytes(&env, length: MemoryLayout<EndureEnvironmentUniforms>.stride, index: 0)
        enc.setFragmentBytes(&tileTransform, length: MemoryLayout<EndureTileTransformUniforms>.stride, index: 1)
        enc.setFragmentBytes(&shadowUniform, length: MemoryLayout<ShadowUniform>.stride, index: 2)
        enc.setFragmentTexture(resources.fallbackWhiteTexture, index: 0)
        enc.setFragmentTexture(resources.fallbackFacadeTexture, index: 1)
        enc.setFragmentTexture(shadowFallback, index: 2)
        enc.drawIndexedPrimitives(type: .triangle, indexCount: quadIdx.count, indexType: .uint32, indexBuffer: quadIB, indexBufferOffset: 0)

        // Kit tile with GPU relief lift
        enc.setRenderPipelineState(resources.kitTilePipeline)
        enc.setVertexBuffer(kitPacked.buffer, offset: kitPacked.layout.vertexOffset, index: 0)
        enc.setVertexBytes(&camera, length: MemoryLayout<CameraUniform>.stride, index: 1)
        enc.setVertexBytes(&kitTileUniform, length: MemoryLayout<EndureKitTileUniform>.stride, index: 2)
        enc.setVertexBuffer(kitInstBuf, offset: 0, index: 3)
        enc.setVertexBytes(&kitReliefUniforms, length: MemoryLayout<EndureKitReliefUniforms>.stride, index: 4)
        enc.setVertexTexture(reliefTex, index: 0)
        enc.setVertexSamplerState(resources.reliefSampler, index: 0)
        enc.setFragmentTexture(resources.fallbackKitPaletteTexture, index: 0)
        enc.setFragmentTexture(shadowFallback, index: 1)
        enc.drawIndexedPrimitives(type: .triangle, indexCount: kitPacked.layout.stdIndexCount, indexType: .uint32, indexBuffer: kitPacked.buffer, indexBufferOffset: kitPacked.layout.stdIndexOffset, instanceCount: 1)

        // Contact-shadow ring + Water with GPU relief lift
        enc.setDepthStencilState(resources.depthReadOnlyState)
        enc.setRenderPipelineState(resources.contactPipeline)
        enc.setVertexBuffer(contactVB, offset: 0, index: 0)
        enc.setVertexBytes(&tileTransform, length: MemoryLayout<EndureTileTransformUniforms>.stride, index: 1)
        enc.setVertexBytes(&camera, length: MemoryLayout<CameraUniform>.stride, index: 2)
        enc.setVertexBytes(&bldgReliefUniforms, length: MemoryLayout<EndureReliefLiftUniforms>.stride, index: 3)
        enc.setVertexTexture(reliefTex, index: 0)
        enc.setVertexSamplerState(resources.reliefSampler, index: 0)
        enc.drawIndexedPrimitives(type: .triangle, indexCount: quadIdx.count, indexType: .uint32, indexBuffer: quadIB, indexBufferOffset: 0)

        enc.setRenderPipelineState(resources.waterPipeline)
        enc.setVertexBuffer(waterVB, offset: 0, index: 0)
        enc.setVertexBytes(&tileTransform, length: MemoryLayout<EndureTileTransformUniforms>.stride, index: 1)
        enc.setVertexBytes(&camera, length: MemoryLayout<CameraUniform>.stride, index: 2)
        enc.setVertexBytes(&waterReliefUniforms, length: MemoryLayout<EndureWaterReliefUniforms>.stride, index: 3)
        enc.setVertexTexture(reliefTex, index: 0)
        enc.setVertexSamplerState(resources.reliefSampler, index: 0)
        enc.setFragmentTexture(shadowFallback, index: 0)
        enc.drawIndexedPrimitives(type: .triangle, indexCount: quadIdx.count, indexType: .uint32, indexBuffer: quadIB, indexBufferOffset: 0)

        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        XCTAssertNil(cmdBuf.error, "Offscreen Endure relief render pass must succeed with zero GPU errors")

        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        colorTex.getBytes(&pixels, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        func brightness(xRange: Range<Int>, yRange: Range<Int>) -> Int {
            var sum = 0
            for y in yRange {
                for x in xRange {
                    let o = (y * width + x) * 4
                    sum += Int(pixels[o]) + Int(pixels[o + 1]) + Int(pixels[o + 2])
                }
            }
            return sum
        }
        // Bottom-left: lifted building; Top-right: lifted kit tile; Bottom-right: lifted ocean water.
        XCTAssertGreaterThan(brightness(xRange: 16..<48, yRange: 80..<112), 0, "Lifted procedural building must render non-zero pixels")
        XCTAssertGreaterThan(brightness(xRange: 80..<112, yRange: 16..<48), 0, "Lifted kit tile must render non-zero pixels")
        XCTAssertGreaterThan(brightness(xRange: 80..<112, yRange: 80..<112), 0, "Lifted ocean water tile must render non-zero pixels")
    }

    // MARK: - 2. Mountain View Grounding Proof (20 Buildings + 10 Props, Near & Far Cameras)

    func testMountainView20BuildingsAnd10PropsNearAndFarGroundingProof() throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: false)

        // Mountain View, CA (37.3861, -122.0839)
        let mvLat = 37.3861
        let mvLng = -122.0839
        let mvNorm = ImmersiveMapProjection.worldMercator(
            latitude: mvLat * .pi / 180.0,
            longitude: mvLng * .pi / 180.0
        )
        let z15Tile = Tile.containing(normalizedWorld: mvNorm, zoom: 15)
        let z14GroundTile = try XCTUnwrap(z15Tile.findParentTile(atZoom: 14))
        let z10DispTile = try XCTUnwrap(z15Tile.findParentTile(atZoom: 10))

        // Build a real 16x16 Terrarium PNG heightmap at z10 sloping across Mountain View
        // from -4m (for sea-level clamp testing) up to +185m (foothill slope).
        let gridSize = 16
        var pixels: [(UInt8, UInt8, UInt8)] = []
        pixels.reserveCapacity(gridSize * gridSize)
        for row in 0..<gridSize {
            for col in 0..<gridSize {
                let elevM: Double
                if row == 0 && col == 0 {
                    elevM = -4.0
                } else {
                    elevM = 20.0 + Double(col) * 6.5 + Double(row) * 4.5
                }
                let encoded = elevM + 32768.0
                let r = UInt8(max(0, min(255, Int(floor(encoded / 256.0)))))
                let g = UInt8(max(0, min(255, Int(floor(encoded)) % 256)))
                let b = UInt8(max(0, min(255, Int(floor((encoded - floor(encoded)) * 256.0)))))
                pixels.append((r, g, b))
            }
        }
        let pngData = try Self.makeTerrariumPNG(size: gridSize, pixels: pixels)

        let reliefSettings = changed(ImmersiveMapSettings.day.tiles.groundRelief) {
            $0.isEnabled = true
            $0.exaggeration = 1.5
            $0.minimumSourceZoom = 10
            $0.cameraTerrainZoom = 10
            $0.displacementMaximumZoom = 10
        }
        let groundState = makeTestRelief(device: device, settings: reliefSettings) { _ in .image(pngData) }

        // Wait for the z10 displacement terrain tile to load into GroundReliefStore.
        let deadline = Date().addingTimeInterval(5)
        while groundState.frame.relief(for: z15Tile, terrain: z10DispTile) == nil, Date() < deadline {
            groundState.store.request(tiles: [z10DispTile])
            Thread.sleep(forTimeInterval: 0.01)
        }
        let loadedGround = try XCTUnwrap(groundState.frame.relief(for: z15Tile, terrain: z10DispTile))

        // Build visible ground PlaceTile bound to the exact z10 displacement tile (matching FlatMapSurfaceDrawer).
        let groundMetalTile = MetalTile(tile: z14GroundTile, tileBuffers: try TileBuffersFixtures.makeEmptyTileBuffers())
        let groundPlacement = PlaceTile(
            metalTile: groundMetalTile,
            placeIn: VisibleTile(tile: z14GroundTile),
            terrain: z10DispTile,
            displacement: z10DispTile
        )
        let placements = [groundPlacement]

        // Verify EndureReliefResolver picks the exact placement.displacement tile.
        let resolvedDisp = try XCTUnwrap(EndureReliefResolver.displacement(
            for: z15Tile,
            placements: placements,
            relief: groundState.frame
        ))
        XCTAssertEqual(resolvedDisp, z10DispTile)

        // Exact tile size in metres and SW corner geo coordinates for z15Tile.
        let tileSizeM = EndureReliefResolver.tileSizeMeters(for: z15Tile)
        let tilesCount15 = Double(1 << 15)
        let swLatDeg = ImmersiveMapProjection.latitude(fromNormalizedWorldY: Double(z15Tile.y + 1) / tilesCount15) * 180.0 / .pi
        let swLngDeg = ImmersiveMapProjection.longitude(fromNormalizedWorldX: Double(z15Tile.x) / tilesCount15) * 180.0 / .pi

        // 20 buildings spread across the z15 tile (6 floats each: centroidE, centroidN, minE, minN, maxE, maxN).
        // Mix of small flat footprints and larger sloped footprints.
        var buildingAnchors: [Float] = []
        buildingAnchors.reserveCapacity(20 * 6)
        var buildingFootprints: [(cE: Float, cN: Float, minE: Float, minN: Float, maxE: Float, maxN: Float, heightM: Float)] = []
        for i in 0..<20 {
            let gx = Float(i % 5)
            let gy = Float(i / 5)
            let cE = tileSizeM * (0.12 + gx * 0.19)
            let cN = tileSizeM * (0.15 + gy * 0.22)
            let halfSpan: Float = (i % 3 == 0) ? 35.0 : 8.0
            let minE = max(1.0, cE - halfSpan)
            let maxE = min(tileSizeM - 1.0, cE + halfSpan)
            let minN = max(1.0, cN - halfSpan)
            let maxN = min(tileSizeM - 1.0, cN + halfSpan)
            let heightM = Float(9.0 + Double(i % 6) * 4.5)
            buildingFootprints.append((cE, cN, minE, minN, maxE, maxN, heightM))
            buildingAnchors.append(contentsOf: [cE, cN, minE, minN, maxE, maxN])
        }

        // 10 instanced props (`relativeToGround: true`) across Mountain View inside z15Tile.
        let propLatSpan = ImmersiveMapProjection.latitude(fromNormalizedWorldY: Double(z15Tile.y) / tilesCount15) * 180.0 / .pi - swLatDeg
        let propLngSpan = ImmersiveMapProjection.longitude(fromNormalizedWorldX: Double(z15Tile.x + 1) / tilesCount15) * 180.0 / .pi - swLngDeg
        var props: [EndureInstanceInput] = []
        for i in 0..<10 {
            let fx = 0.10 + Double(i % 5) * 0.20
            let fy = 0.20 + Double(i / 5) * 0.55
            let altM: Double = (i == 9) ? 5.0 : 0.0
            props.append(EndureInstanceInput(
                id: "mv-prop-\(i)",
                latitude: swLatDeg + propLatSpan * fy,
                longitude: swLngDeg + propLngSpan * fx,
                elevationMeters: altM,
                relativeToGround: true,
                clampSeaLevel: (i == 0)
            ))
        }

        let buildingLiftCache = EndureBuildingReliefLifts()
        let propCache = EndurePropGroundCache()

        struct CameraScenario {
            let label: String
            let zoom: Double
            let renderMapSize: Double
            let strength: Float
            let datumCenterOffsetNorm: SIMD2<Double>
        }

        let scenarios: [CameraScenario] = [
            CameraScenario(label: "NEAR (z16.5)", zoom: 16.5, renderMapSize: 512.0 * pow(2.0, 16.5), strength: 1.5, datumCenterOffsetNorm: SIMD2<Double>(0, 0)),
            CameraScenario(label: "FAR (z14.5)", zoom: 14.5, renderMapSize: 512.0 * pow(2.0, 14.5), strength: 1.25, datumCenterOffsetNorm: SIMD2<Double>(0.0004, -0.0003)),
        ]

        var maxErrByScenario: [String: Float] = [:]

        for scenario in scenarios {
            let camMerc = SIMD2<Double>(
                ImmersiveMapProjection.wrapNormalizedWorldX(mvNorm.x + scenario.datumCenterOffsetNorm.x),
                ImmersiveMapProjection.clampNormalizedWorldY(mvNorm.y + scenario.datumCenterOffsetNorm.y)
            )
            let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: camMerc)
            let datumM = loadedGround.metres(atTileUV: SIMD2<Float>(0.5, 0.5))

            groundState.setWorldScale(centerWorldMercator: camMerc, renderMapSize: scenario.renderMapSize)
            groundState.setDatum(metres: datumM)
            let frame = GroundReliefFrame(
                store: groundState.store,
                isActive: true,
                strength: scenario.strength,
                standingShare: 1.0,
                datumMetres: datumM,
                worldUnitsPerMetre: groundState.frame.worldUnitsPerMetre,
                hillshade: groundState.frame.hillshade,
                occlusionUniform: .zero,
                castsShadows: false,
                fromTileZoom: 10,
                collapseTileZoom: 18
            )
            let reliefWorldPerM = frame.strength * frame.worldUnitsPerMetre
            let tileU = Float(ImmersiveMapProjection.worldUnitsPerMeter(
                latitudeRadians: swLatDeg * .pi / 180.0,
                renderMapSize: scenario.renderMapSize
            ))

            // 1) Verify all 20 procedural buildings against the SAME placement.displacement terrain.
            let tileKey = "\(z15Tile.z)/\(z15Tile.x)/\(z15Tile.y)"
            let resolvedMap = buildingLiftCache.update(
                tiles: [(key: tileKey, tile: z15Tile, revision: 1, buildingAnchors: buildingAnchors)],
                placements: placements,
                relief: frame,
                device: device
            )
            let resolved = try XCTUnwrap(resolvedMap[tileKey])
            let liftBuf = try XCTUnwrap(resolved.buffer)
            XCTAssertEqual(resolved.liftCount, 20)
            XCTAssertEqual(ObjectIdentifier(try XCTUnwrap(resolved.ground).terrain), ObjectIdentifier(loadedGround.terrain))

            // Build the exact modelToWorld transform (uniform tile_u, originZ = 0).
            let cameraUniform = CameraUniform(matrix: matrix_identity_float4x4, eye: SIMD3<Float>(0, 0, 100 * tileU), padding: 0)
            let tileTransform = EndurePickMath.makeFlatTransform(
                originLat: swLatDeg,
                originLng: swLngDeg,
                originElevationMeters: 0,
                cameraUniform: cameraUniform,
                flatRenderPan: flatPan,
                renderMapSize: scenario.renderMapSize
            )
            XCTAssertEqual(tileTransform.modelToWorld.columns.1.z, tileU, accuracy: 1e-7,
                           "Building local height scale must be uniform tile_u, NEVER stretched by relief.strength")
            XCTAssertEqual(tileTransform.modelToWorld.columns.3.z, 0, accuracy: 1e-7,
                           "Building tile originZ must be 0")

            let gpuLifts = liftBuf.contents().bindMemory(to: SIMD2<Float>.self, capacity: 20)
            var maxBuildingErrorM: Float = 0

            for (i, fp) in buildingFootprints.enumerated() {
                let lift = gpuLifts[i]
                // Evaluate the exact same vertex math as EndureBuildings.metal:
                // Base vertex (in.pos.y = 0) uses lift.y; upper/ground-floor vertex (in.pos.y > 0.01) uses lift.x.
                let upperWorldZ = (tileTransform.modelToWorld * SIMD4<Float>(fp.cE, 0.02, fp.cN, 1.0)).z
                    + (lift.x - frame.datumMetres) * reliefWorldPerM - 0.02 * tileU
                let roofWorldZ = (tileTransform.modelToWorld * SIMD4<Float>(fp.cE, fp.heightM, fp.cN, 1.0)).z
                    + (lift.x - frame.datumMetres) * reliefWorldPerM
                let baseWorldZ = (tileTransform.modelToWorld * SIMD4<Float>(fp.cE, 0.0, fp.cN, 1.0)).z
                    + (lift.y - frame.datumMetres) * reliefWorldPerM

                // Verify architectural height is NEVER stretched by relief.strength!
                let renderedHeightM = (roofWorldZ - upperWorldZ) / tileU
                XCTAssertEqual(renderedHeightM, fp.heightM, accuracy: 1e-3, "Building height must not be exaggerated by relief.strength")

                // Drawn ground height from the EXACT same placement.displacement terrain tile:
                func groundMetres(_ eastM: Float, _ northM: Float) -> Float {
                    let uv = SIMD2<Float>(min(max(eastM / tileSizeM, 0), 1), min(max(1.0 - northM / tileSizeM, 0), 1))
                    return loadedGround.metres(atTileUV: uv)
                }
                let c0 = groundMetres(fp.minE, fp.minN)
                let c1 = groundMetres(fp.maxE, fp.minN)
                let c2 = groundMetres(fp.minE, fp.maxN)
                let c3 = groundMetres(fp.maxE, fp.maxN)
                let minCorner = min(min(c0, c1), min(c2, c3))
                let maxCorner = max(max(c0, c1), max(c2, c3))
                let expectedAnchorM = (maxCorner - minCorner > 0.5) ? maxCorner : groundMetres(fp.cE, fp.cN)
                let drawnGroundWorldZ = (expectedAnchorM - frame.datumMetres) * reliefWorldPerM

                let errM = abs(upperWorldZ - drawnGroundWorldZ) / reliefWorldPerM
                maxBuildingErrorM = max(maxBuildingErrorM, errM)

                // Verify base skirt sinks below lowest corner (never floats!).
                let minCornerWorldZ = (minCorner - frame.datumMetres) * reliefWorldPerM
                XCTAssertLessThan(baseWorldZ, minCornerWorldZ, "Building base must skirt below lowest footprint corner")
            }

            // 2) Verify all 10 relativeToGround props against the SAME placement.displacement terrain.
            propCache.beginFrame(isReliefActive: true)
            let camLatDeg = ImmersiveMapProjection.latitude(fromNormalizedWorldY: camMerc.y) * 180.0 / .pi
            let camLngDeg = ImmersiveMapProjection.longitude(fromNormalizedWorldX: camMerc.x) * 180.0 / .pi
            let batchTileU = Float(ImmersiveMapProjection.worldUnitsPerMeter(
                latitudeRadians: camLatDeg * .pi / 180.0,
                renderMapSize: scenario.renderMapSize
            ))
            let batchTransform = EndurePickMath.makeFlatTransform(
                originLat: camLatDeg,
                originLng: camLngDeg,
                originElevationMeters: 0,
                cameraUniform: cameraUniform,
                flatRenderPan: flatPan,
                renderMapSize: scenario.renderMapSize
            )
            XCTAssertEqual(batchTransform.modelToWorld.columns.1.z, batchTileU, accuracy: 1e-7)

            var maxPropErrorM: Float = 0
            for prop in props {
                let sampledM = try XCTUnwrap(propCache.sample(
                    latitude: prop.latitude,
                    longitude: prop.longitude,
                    placements: placements,
                    relief: frame
                ))
                let effectiveGroundM = prop.clampSeaLevel ? max(0, sampledM) : sampledM
                let propTileU = Float(ImmersiveMapProjection.worldUnitsPerMeter(
                    latitudeRadians: prop.latitude * .pi / 180.0,
                    renderMapSize: scenario.renderMapSize
                ))
                let targetWorldZ = Double(effectiveGroundM - frame.datumMetres) * Double(reliefWorldPerM)
                    + prop.elevationMeters * Double(propTileU)
                let upLocalM = targetWorldZ / Double(batchTileU)
                let (instModel, _) = EndurePickMath.makeInstanceMatrix(
                    input: prop,
                    anchorLat: camLatDeg,
                    anchorLng: camLngDeg,
                    anchorElevationMeters: 0,
                    cameraLat: camLatDeg,
                    cameraLng: camLngDeg,
                    overrideUpMeters: upLocalM
                )
                let baseWorldZ = (batchTransform.modelToWorld * (instModel * SIMD4<Float>(0, 0, 0, 1))).z
                let topWorldZ = (batchTransform.modelToWorld * (instModel * SIMD4<Float>(0, 10, 0, 1))).z
                // 10m tall prop must remain 10m tall (not stretched by strength).
                XCTAssertEqual((topWorldZ - baseWorldZ) / batchTileU, 10.0, accuracy: 1e-3)

                // Compare against exact drawnGroundZ + altitudeOffset at (prop.lat, prop.lng).
                let pNorm = ImmersiveMapProjection.worldMercator(
                    latitude: prop.latitude * .pi / 180.0,
                    longitude: prop.longitude * .pi / 180.0
                )
                let u = Float(pNorm.x * tilesCount15 - Double(z15Tile.x))
                let v = Float(pNorm.y * tilesCount15 - Double(z15Tile.y))
                var drawnGroundM = loadedGround.metres(atTileUV: SIMD2<Float>(u, v))
                if prop.clampSeaLevel { drawnGroundM = max(0, drawnGroundM) }
                let expectedBaseWorldZ = (drawnGroundM - frame.datumMetres) * reliefWorldPerM
                    + Float(prop.elevationMeters) * propTileU
                let errM = abs(baseWorldZ - expectedBaseWorldZ) / reliefWorldPerM
                maxPropErrorM = max(maxPropErrorM, errM)
            }
            propCache.endFrame()

            // 3) Verify ModelTileRenderSubsystem.reliefLiftWorldZ matches exact drawnGroundZ.
            let modelLiftZ = ModelTileRenderSubsystem.reliefLiftWorldZ(
                for: z15Tile,
                tileCenterXY: SIMD2<Float>(2048, 2048),
                placements: placements,
                relief: frame
            )
            let centerGroundWorldZ = (loadedGround.metres(atTileUV: SIMD2<Float>(0.5, 0.5)) - frame.datumMetres) * reliefWorldPerM
            let modelTileErrM = abs(modelLiftZ - centerGroundWorldZ) / reliefWorldPerM

            let overallMaxErr = max(max(maxBuildingErrorM, maxPropErrorM), modelTileErrM)
            maxErrByScenario[scenario.label] = overallMaxErr
            print("ENDURE_GROUNDING_PROOF [\(scenario.label)] maxBuildingErr=\(String(format: "%.6f", maxBuildingErrorM))m maxPropErr=\(String(format: "%.6f", maxPropErrorM))m modelTileErr=\(String(format: "%.6f", modelTileErrM))m overallMax=\(String(format: "%.6f", overallMaxErr))m")

            XCTAssertLessThanOrEqual(maxBuildingErrorM, 0.05, "\(scenario.label): 20 buildings must sit within 0.05 m of drawn ground")
            XCTAssertLessThanOrEqual(maxPropErrorM, 0.05, "\(scenario.label): 10 props must sit within 0.05 m of drawn ground")
            XCTAssertLessThanOrEqual(modelTileErrM, 0.05, "\(scenario.label): model tile landmark must sit within 0.05 m of drawn ground")
        }

        XCTAssertEqual(maxErrByScenario.count, 2)
    }

    // MARK: - 3. Lifted Procedural Building Picking & Shadow Reuse Signature Invalidation

    func testProceduralBuildingPickAccountsForCachedUpperLiftAndShadowReuseInvalidates() throws {
        // A) Ray-picking hits a procedural building lifted to 150m, NOT at z=0.
        let lat = 37.3861
        let lng = -122.0839
        let renderMapSize = 65536.0
        let merc = ImmersiveMapProjection.worldMercator(latitude: lat * .pi / 180.0, longitude: lng * .pi / 180.0)
        let flatPan = ImmersiveMapProjection.flatPan(fromCenterWorldMercator: merc)
        let upm = Float(ImmersiveMapProjection.worldUnitsPerMeter(latitudeRadians: lat * .pi / 180.0, renderMapSize: renderMapSize))

        // Side-on camera looking along +Y at z = 160m * upm (hits building lifted to 150..180m, misses z=0..30m!).
        let liftedCenterZ = 160.0 * upm
        let view = Matrix.lookAt(
            eye: SIMD3<Float>(0, -100 * upm, liftedCenterZ),
            center: SIMD3<Float>(0, 0, liftedCenterZ),
            up: SIMD3<Float>(0, 0, 1)
        )
        let proj = Matrix.perspectiveMatrix(fovRadians: 0.6, aspect: 1.0, near: 1 * upm, far: 500 * upm)
        let pv = proj * view

        let buildingTile = EndureProceduralBuildingTilePayload(
            key: "15/5270/12708",
            tile: Tile(x: 5270, y: 12708, z: 15),
            tileLat: lat,
            tileLng: lng,
            vertices: Data(),
            opaqueIndices: Data(),
            contactIndices: Data(),
            buildingPickSpans: [
                EndureBuildingPickSpan(
                    osmId: 424242,
                    seed: 0.77,
                    minMeters: SIMD3<Float>(-15, 0, -15),
                    maxMeters: SIMD3<Float>(15, 30, 15)
                )
            ],
            buildingAnchors: [0, 0, -15, -15, 15, 15],
            revision: 1
        )

        let liftedFrameState = EndurePickFrameState(
            projectionView: pv,
            inverseProjectionView: pv.inverse,
            cameraEyeWorld: SIMD3<Float>(0, -100 * upm, liftedCenterZ),
            flatRenderPan: flatPan,
            renderMapSize: renderMapSize,
            isFlatMode: true,
            reliefDatumMetres: 0,
            reliefStrength: 1.0,
            reliefUnitsPerMetre: upm,
            buildingUpperLiftsByTile: ["15/5270/12708": [150.0]]
        )

        let hit = EndurePickMath.pick(
            viewPoint: CGPoint(x: 50, y: 50),
            viewportSize: CGSize(width: 100, height: 100),
            frameState: liftedFrameState,
            instancedBatches: [:],
            buildingTiles: [buildingTile.key: buildingTile],
            waterTiles: [:],
            elevationSampler: nil,
            sceneModelHitTester: nil
        )
        if case let .proceduralBuilding(tileKey, osmId, _, _, _, _, modelId, landmarkSlug) = hit {
            XCTAssertEqual(tileKey, "15/5270/12708")
            XCTAssertEqual(osmId, 424242)
            XCTAssertNil(modelId)
            XCTAssertNil(landmarkSlug)
        } else {
            XCTFail("Expected lifted proceduralBuilding hit at z=160m, got \(String(describing: hit))")
        }

        // B) Shadow reuse invalidates when reliefVersion, datumMetres, or strength changes.
        let device = try MetalTestEnvironment.requireDevice(needsReadback: false)
        let texDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: 16, height: 16, mipmapped: false)
        texDesc.usage = [.renderTarget, .shaderRead]
        let shadowTex = try XCTUnwrap(device.makeTexture(descriptor: texDesc))

        let reuse = ShadowMapReuseController()
        let sig0 = EndureShadowSignature(reliefVersion: 1, datumMetres: 40, strength: 1.5, worldUnitsPerMetre: 0.01, castersHash: 123)
        XCTAssertTrue(reuse.planShadowRender(casterKeys: [], hasModelCasters: false, endureSignature: sig0, texture: shadowTex))
        XCTAssertFalse(reuse.planShadowRender(casterKeys: [], hasModelCasters: false, endureSignature: sig0, texture: shadowTex),
                       "Identical EndureShadowSignature must reuse shadow map")

        let sigVersion = EndureShadowSignature(reliefVersion: 2, datumMetres: 40, strength: 1.5, worldUnitsPerMetre: 0.01, castersHash: 123)
        XCTAssertTrue(reuse.planShadowRender(casterKeys: [], hasModelCasters: false, endureSignature: sigVersion, texture: shadowTex),
                      "Changing relief.version must invalidate Endure shadow map")

        let sigDatum = EndureShadowSignature(reliefVersion: 2, datumMetres: 55, strength: 1.5, worldUnitsPerMetre: 0.01, castersHash: 123)
        XCTAssertTrue(reuse.planShadowRender(casterKeys: [], hasModelCasters: false, endureSignature: sigDatum, texture: shadowTex),
                      "Changing datumMetres must invalidate Endure shadow map")

        let sigStrength = EndureShadowSignature(reliefVersion: 2, datumMetres: 55, strength: 1.0, worldUnitsPerMetre: 0.01, castersHash: 123)
        XCTAssertTrue(reuse.planShadowRender(casterKeys: [], hasModelCasters: false, endureSignature: sigStrength, texture: shadowTex),
                      "Changing relief strength must invalidate Endure shadow map")
    }

    // MARK: - Helpers

    private static func makeTerrariumPNG(size: Int, pixels: [(UInt8, UInt8, UInt8)]) throws -> Data {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(pixels.count * 4)
        for p in pixels {
            bytes += [p.0, p.1, p.2, 255]
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        let image = try XCTUnwrap(CGImage(
            width: size,
            height: size,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: size * 4,
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ))
        let data = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return data as Data
    }
}
