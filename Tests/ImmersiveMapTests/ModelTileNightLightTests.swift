// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

@testable import ImmersiveMap
import Metal
@testable import ModelTileFormat
import ModelTileFormatTestSupport
import simd
import XCTest

final class ModelTileNightLightTests: XCTestCase {
    /// Verifies the 16-byte IMMT vertex bytes 14 (nightEmissive) and 15 (nightFloodlight)
    /// end-to-end on the real Metal GPU via ModelTileMesh + ModelTilePipeline + ModelTileDrawer:
    /// 1. Byte 14 = 255 on a neutral window albedo glows warm amber at night and is unchanged in daylight.
    /// 2. Byte 15 = 255 (_FLOODLIGHT = 1.0) adds warm floodlight wash at night and is unchanged in daylight.
    /// 3. Bytes 14..15 = 0, 0 (v4 tile) renders identically to before in both daylight and night.
    /// 4. Byte 14 = 255 on a saturated neon albedo produces neon glow at night and is unchanged in daylight.
    func testPerVertexNightEmissiveAndFloodlightRenderOnMetalGPU() async throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        guard ModelTileMesh.isSupported(device: device) else {
            throw XCTSkip("This GPU has no ASTC textures")
        }
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // Helper to build a CCW quad in tile XY at Z = 0.
        func ccwQuad(x0: Float, y0: Float, x1: Float, y1: Float) -> [[SIMD3<Float>]] {
            [
                [SIMD3(x0, y0, 0), SIMD3(x1, y0, 0), SIMD3(x1, y1, 0)],
                [SIMD3(x0, y0, 0), SIMD3(x1, y1, 0), SIMD3(x0, y1, 0)],
            ]
        }

        // Neutral cool window/stone albedo (chroma 0.10 < 0.18 -> warmWindow when emissive).
        let windowBase = SIMD3<Float>(0.25, 0.28, 0.35)
        // Saturated red neon albedo (chroma 0.65 >= 0.18 -> neonGlow when emissive).
        let neonBase = SIMD3<Float>(0.80, 0.15, 0.20)

        var fixture = ModelTileFixture()
        fixture.layerCount = 2
        fixture.layerBlocks = [
            ModelTileFixture.solidBlock(r: windowBase.x, g: windowBase.y, b: windowBase.z),
            ModelTileFixture.solidBlock(r: neonBase.x, g: neonBase.y, b: neonBase.z),
        ]
        // 4 quadrants inside [0, 100] x [0, 100]:
        //   Bottom-left  [5..45,  5..45]: v4 control (bytes 14..15 = 0, 0)
        //   Bottom-right [55..95, 5..45]: window emissive (byte 14 = 255, byte 15 = 0)
        //   Top-left     [5..45, 55..95]: floodlight (byte 14 = 0, byte 15 = 255)
        //   Top-right    [55..95,55..95]: neon emissive (byte 14 = 255, byte 15 = 0, layer 1)
        fixture.models = [
            ModelTileFixture.Model(
                id: "photo_v4_control",
                triangles: ccwQuad(x0: 5, y0: 5, x1: 45, y1: 45),
                layer: 0,
                nightEmissive: 0,
                nightFloodlight: 0
            ),
            ModelTileFixture.Model(
                id: "bm_window_emissive",
                triangles: ccwQuad(x0: 55, y0: 5, x1: 95, y1: 45),
                layer: 0,
                nightEmissive: 255,
                nightFloodlight: 0
            ),
            ModelTileFixture.Model(
                id: "bm_floodlight",
                triangles: ccwQuad(x0: 5, y0: 55, x1: 45, y1: 95),
                layer: 0,
                nightEmissive: 0,
                nightFloodlight: 255
            ),
            ModelTileFixture.Model(
                id: "bm_neon_emissive",
                triangles: ccwQuad(x0: 55, y0: 55, x1: 95, y1: 95),
                layer: 1,
                nightEmissive: 255,
                nightFloodlight: 0
            ),
        ]

        let data = fixture.serialized()
        let contents = try ModelTileContents(decoding: data)
        let schema = ImmersiveMapSettings.day.mapStyle.schema
        let mesh = try await ModelTileMesh.make(contents: contents,
                                                data: data,
                                                fileURL: nil,
                                                device: device,
                                                schema: schema)

        let pipeline = ModelTilePipeline(metalDevice: device,
                                         pixelFormat: .bgra8Unorm,
                                         library: library,
                                         sampleCount: 1)
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .lessEqual
        depthDesc.isDepthWriteEnabled = true
        let surfaceMaskState = try XCTUnwrap(device.makeDepthStencilState(descriptor: depthDesc))
        let depthDisabledDesc = MTLDepthStencilDescriptor()
        depthDisabledDesc.depthCompareFunction = .always
        depthDisabledDesc.isDepthWriteEnabled = false
        let depthDisabledState = try XCTUnwrap(device.makeDepthStencilState(descriptor: depthDisabledDesc))

        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "NightLightTestShadowFallback")
        let shadowBinding = ShadowReceiverBinding(uniform: .disabled, texture: shadowFallback)

        let width = 128
        let height = 128
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
                                                                 width: width,
                                                                 height: height,
                                                                 mipmapped: false)
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        let colorTex = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))

        let depthTexDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .mapDepthStencil,
                                                                    width: width,
                                                                    height: height,
                                                                    mipmapped: false)
        depthTexDesc.usage = [.renderTarget]
        depthTexDesc.storageMode = .private
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthTexDesc))

        // Map world X,Y in [0, 100] -> NDC [-1, 1]; Z in [-10, 10] -> [0, 1].
        let ortho = simd_float4x4(columns: (
            SIMD4<Float>(0.02, 0, 0, 0),
            SIMD4<Float>(0, 0.02, 0, 0),
            SIMD4<Float>(0, 0, -0.05, 0),
            SIMD4<Float>(-1.0, -1.0, 0.5, 1.0)
        ))
        let cameraUniform = CameraUniform(matrix: ortho, eye: SIMD3<Float>(50, 50, 100), padding: 0)
        let drawItem = ModelTileDrawItem(mesh: mesh, modelMatrix: mesh.positionMatrix)

        func render(nightFactor: Float) throws -> [UInt8] {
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
            ModelTileDrawer.draw(renderEncoder: enc,
                                 cameraUniform: cameraUniform,
                                 shadowBinding: shadowBinding,
                                 items: [drawItem],
                                 depthBias: 0,
                                 nightFactor: nightFactor,
                                 pipeline: pipeline,
                                 surfaceMaskState: surfaceMaskState,
                                 depthDisabledState: depthDisabledState)
            enc.endEncoding()
            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
            XCTAssertNil(cmdBuf.error)

            var pixels = [UInt8](repeating: 0, count: width * height * 4)
            colorTex.getBytes(&pixels,
                              bytesPerRow: width * 4,
                              from: MTLRegionMake2D(0, 0, width, height),
                              mipmapLevel: 0)
            return pixels
        }

        // Sample center of each quadrant in BGRA8 (Note: Metal texture Y=0 is top = NDC +1 = world Y=100).
        func sampleRGB(_ pixels: [UInt8], worldX: Float, worldY: Float) -> SIMD3<Float> {
            let px = Int((worldX / 100.0) * Float(width))
            let py = Int(((100.0 - worldY) / 100.0) * Float(height))
            let o = (py * width + px) * 4
            return SIMD3<Float>(Float(pixels[o + 2]) / 255.0,
                                Float(pixels[o + 1]) / 255.0,
                                Float(pixels[o + 0]) / 255.0)
        }

        let dayPixels = try render(nightFactor: 0.0)
        let nightPixels = try render(nightFactor: 1.0)

        let v4Day = sampleRGB(dayPixels, worldX: 25, worldY: 25)
        let winDay = sampleRGB(dayPixels, worldX: 75, worldY: 25)
        let floodDay = sampleRGB(dayPixels, worldX: 25, worldY: 75)
        let neonDay = sampleRGB(dayPixels, worldX: 75, worldY: 75)

        let v4Night = sampleRGB(nightPixels, worldX: 25, worldY: 25)
        let winNight = sampleRGB(nightPixels, worldX: 75, worldY: 25)
        let floodNight = sampleRGB(nightPixels, worldX: 25, worldY: 75)
        let neonNight = sampleRGB(nightPixels, worldX: 75, worldY: 75)

        // 1. Daylight: bytes 14 & 15 must have ZERO effect (identical to v4 control).
        let tol: Float = 0.02
        XCTAssertEqual(v4Day.x, windowBase.x, accuracy: tol)
        XCTAssertEqual(v4Day.y, windowBase.y, accuracy: tol)
        XCTAssertEqual(v4Day.z, windowBase.z, accuracy: tol)

        XCTAssertEqual(winDay.x, v4Day.x, accuracy: 1e-4, "Window emissive must be unchanged in daylight")
        XCTAssertEqual(winDay.y, v4Day.y, accuracy: 1e-4, "Window emissive must be unchanged in daylight")
        XCTAssertEqual(winDay.z, v4Day.z, accuracy: 1e-4, "Window emissive must be unchanged in daylight")

        XCTAssertEqual(floodDay.x, v4Day.x, accuracy: 1e-4, "Floodlight must be unchanged in daylight")
        XCTAssertEqual(floodDay.y, v4Day.y, accuracy: 1e-4, "Floodlight must be unchanged in daylight")
        XCTAssertEqual(floodDay.z, v4Day.z, accuracy: 1e-4, "Floodlight must be unchanged in daylight")

        XCTAssertEqual(neonDay.x, neonBase.x, accuracy: tol)
        XCTAssertEqual(neonDay.y, neonBase.y, accuracy: tol)
        XCTAssertEqual(neonDay.z, neonBase.z, accuracy: tol)

        // 2. Night v4 control (bytes 14..15 = 0, 0): identical to existing night-cool formula.
        let nightCool = SIMD3<Float>(1 - 0.65 * (1 - 0.42),
                                     1 - 0.65 * (1 - 0.46),
                                     1 - 0.65 * (1 - 0.58))
        let expectedV4Night = windowBase * nightCool
        XCTAssertEqual(v4Night.x, expectedV4Night.x, accuracy: tol)
        XCTAssertEqual(v4Night.y, expectedV4Night.y, accuracy: tol)
        XCTAssertEqual(v4Night.z, expectedV4Night.z, accuracy: tol)

        // 3. Night window emissive (byte 14 = 255): glows warm amber (1.0, 0.84, 0.56) * 0.92.
        let expectedWarmWindow = SIMD3<Float>(1.0, 0.84, 0.56) * 0.92
        XCTAssertEqual(winNight.x, expectedWarmWindow.x, accuracy: tol, "Window must glow warm amber R at night")
        XCTAssertEqual(winNight.y, expectedWarmWindow.y, accuracy: tol, "Window must glow warm amber G at night")
        XCTAssertEqual(winNight.z, expectedWarmWindow.z, accuracy: tol, "Window must glow warm amber B at night")
        XCTAssertGreaterThan(winNight.x, winNight.y)
        XCTAssertGreaterThan(winNight.y, winNight.z)

        // 4. Night floodlight (byte 15 = 255): adds base.rgb * (0.75, 0.66, 0.52).
        let expectedFloodNight = expectedV4Night + windowBase * SIMD3<Float>(0.75, 0.66, 0.52)
        XCTAssertEqual(floodNight.x, expectedFloodNight.x, accuracy: tol, "Floodlight must add warm wash R at night")
        XCTAssertEqual(floodNight.y, expectedFloodNight.y, accuracy: tol, "Floodlight must add warm wash G at night")
        XCTAssertEqual(floodNight.z, expectedFloodNight.z, accuracy: tol, "Floodlight must add warm wash B at night")
        XCTAssertGreaterThan(floodNight.x, v4Night.x + 0.12)

        // 5. Night neon emissive (byte 14 = 255, saturated base): max(base * 1.45, 0.35), clamped to [0, 1].
        let expectedNeonNight = simd_clamp(simd_max(neonBase * 1.45, SIMD3<Float>(repeating: 0.35)),
                                           SIMD3<Float>(repeating: 0),
                                           SIMD3<Float>(repeating: 1))
        XCTAssertEqual(neonNight.x, expectedNeonNight.x, accuracy: tol, "Neon must glow R at night")
        XCTAssertEqual(neonNight.y, expectedNeonNight.y, accuracy: tol, "Neon must glow G at night")
        XCTAssertEqual(neonNight.z, expectedNeonNight.z, accuracy: tol, "Neon must glow B at night")
    }

    /// Verifies IMMT byte 14 emissive classes and vertical-face window masking on the real Metal GPU:
    /// 1. Class 1 (`window*`) on an axis-aligned vertical wall AND an angled 45-deg vertical wall
    ///    renders a deterministic mix of lit (~35-45%) and unlit (~55-65%) 3.0 m x 3.5 m cells.
    /// 2. Class 1 (`window*`) on a horizontal top face (`normal_up = 1.0`) renders ZERO emissive.
    /// 3. Classes 2 (`neon*`), 3 (`entrance`), 4 (`lamp*`) render solid amber unchanged.
    /// 4. Unknown non-zero classes (`7` and `255`) fall back to solid amber (v4/v5 compatibility).
    func testEmissiveClassesAndVerticalWindowMaskOnMetalGPU() async throws {
        let device = try MetalTestEnvironment.requireDevice(needsReadback: true)
        guard ModelTileMesh.isSupported(device: device) else {
            throw XCTSkip("This GPU has no ASTC textures")
        }
        let bundle = try ImmersiveMapResourceBundle.bundle()
        let library = try RendererSetup.makeLibrary(metalDevice: device, bundle: bundle)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        let pipeline = ModelTilePipeline(metalDevice: device,
                                         pixelFormat: .bgra8Unorm,
                                         library: library,
                                         sampleCount: 1)
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .lessEqual
        depthDesc.isDepthWriteEnabled = true
        let surfaceMaskState = try XCTUnwrap(device.makeDepthStencilState(descriptor: depthDesc))
        let depthDisabledDesc = MTLDepthStencilDescriptor()
        depthDisabledDesc.depthCompareFunction = .always
        depthDisabledDesc.isDepthWriteEnabled = false
        let depthDisabledState = try XCTUnwrap(device.makeDepthStencilState(descriptor: depthDisabledDesc))
        let shadowFallback = FallbackDepthTexture.make(device: device,
                                                       pixelFormat: ShadowCascadeAtlas.depthPixelFormat,
                                                       arrayLength: ShadowCascadeAtlas.sliceCount,
                                                       label: "WindowMaskTestShadowFallback")
        let shadowBinding = ShadowReceiverBinding(uniform: .disabled, texture: shadowFallback)
        let schema = ImmersiveMapSettings.day.mapStyle.schema

        let windowBase = SIMD3<Float>(0.25, 0.28, 0.35)
        let nightCool = SIMD3<Float>(1 - 0.65 * (1 - 0.42),
                                     1 - 0.65 * (1 - 0.46),
                                     1 - 0.65 * (1 - 0.58))
        let expectedUnlitNight = windowBase * nightCool
        let expectedWarmAmber = SIMD3<Float>(1.0, 0.84, 0.56) * 0.92
        let tol: Float = 0.03

        func isClose(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Bool {
            abs(a.x - b.x) <= tol && abs(a.y - b.y) <= tol && abs(a.z - b.z) <= tol
        }

        func submitAndReadback(mesh: ModelTileMesh,
                               width: Int,
                               height: Int,
                               cameraMatrix: simd_float4x4,
                               eye: SIMD3<Float>,
                               nightFactor: Float) throws -> [UInt8] {
            let colorDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
                                                                     width: width,
                                                                     height: height,
                                                                     mipmapped: false)
            colorDesc.usage = [.renderTarget, .shaderRead]
            colorDesc.storageMode = .shared
            let colorTex = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))

            let depthTexDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .mapDepthStencil,
                                                                        width: width,
                                                                        height: height,
                                                                        mipmapped: false)
            depthTexDesc.usage = [.renderTarget]
            depthTexDesc.storageMode = .private
            let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthTexDesc))

            let cameraUniform = CameraUniform(matrix: cameraMatrix, eye: eye, padding: 0)
            // Tile units == metres directly in these synthetic metric fixtures.
            let drawItem = ModelTileDrawItem(mesh: mesh, modelMatrix: mesh.positionMatrix, metersPerTileUnit: 1.0)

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
            ModelTileDrawer.draw(renderEncoder: enc,
                                 cameraUniform: cameraUniform,
                                 shadowBinding: shadowBinding,
                                 items: [drawItem],
                                 depthBias: 0,
                                 nightFactor: nightFactor,
                                 pipeline: pipeline,
                                 surfaceMaskState: surfaceMaskState,
                                 depthDisabledState: depthDisabledState)
            enc.endEncoding()
            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()
            XCTAssertNil(cmdBuf.error)

            var pixels = [UInt8](repeating: 0, count: width * height * 4)
            colorTex.getBytes(&pixels,
                              bytesPerRow: width * 4,
                              from: MTLRegionMake2D(0, 0, width, height),
                              mipmapLevel: 0)
            return pixels
        }

        func renderFixture(_ fixture: ModelTileFixture,
                           width: Int,
                           height: Int,
                           cameraMatrix: simd_float4x4,
                           eye: SIMD3<Float>,
                           nightFactor: Float) async throws -> [UInt8] {
            let data = fixture.serialized()
            let contents = try ModelTileContents(decoding: data)
            let mesh = try await ModelTileMesh.make(contents: contents,
                                                    data: data,
                                                    fileURL: nil,
                                                    device: device,
                                                    schema: schema)
            return try submitAndReadback(mesh: mesh,
                                         width: width,
                                         height: height,
                                         cameraMatrix: cameraMatrix,
                                         eye: eye,
                                         nightFactor: nightFactor)
        }

        func readRGB(_ pixels: [UInt8], width: Int, px: Int, py: Int) -> SIMD3<Float> {
            let o = (py * width + px) * 4
            return SIMD3<Float>(Float(pixels[o + 2]) / 255.0,
                                Float(pixels[o + 1]) / 255.0,
                                Float(pixels[o + 0]) / 255.0)
        }

        // --- Part 1A: Class 1 on an axis-aligned south-facing vertical wall (60 m x 70 m = 20 bays x 20 floors) ---
        var wallFixture = ModelTileFixture()
        wallFixture.layerCount = 1
        wallFixture.layerBlocks = [
            ModelTileFixture.solidBlock(r: windowBase.x, g: windowBase.y, b: windowBase.z),
        ]
        // CCW when viewed from south (-Y looking +Y): (0,0,0) -> (60,0,0) -> (60,0,70) -> (0,0,70), normal (0, -1, 0).
        wallFixture.models = [
            ModelTileFixture.Model(
                id: "bm_salesforce_tower_test",
                triangles: [
                    [SIMD3(0, 0, 0), SIMD3(60, 0, 0), SIMD3(60, 0, 70)],
                    [SIMD3(0, 0, 0), SIMD3(60, 0, 70), SIMD3(0, 0, 70)],
                ],
                layer: 0,
                normal: SIMD3<Int8>(0, -127, 0),
                nightEmissive: 1,
                nightFloodlight: 0
            ),
        ]
        // Ortho camera looking north (+Y) from Y = -50: maps X [0,60] -> NDC [-1,1], Z [0,70] -> NDC [-1,1], Y [-10,10] -> [0,1].
        let wallWidth = 240
        let wallHeight = 280
        let frontOrtho = simd_float4x4(columns: (
            SIMD4<Float>(2.0 / 60.0, 0, 0, 0),
            SIMD4<Float>(0, 0, 0.05, 0),
            SIMD4<Float>(0, 2.0 / 70.0, 0, 0),
            SIMD4<Float>(-1.0, -1.0, 0.5, 1.0)
        ))
        let wallPixels = try await renderFixture(wallFixture,
                                                 width: wallWidth,
                                                 height: wallHeight,
                                                 cameraMatrix: frontOrtho,
                                                 eye: SIMD3<Float>(30, -50, 35),
                                                 nightFactor: 1.0)

        var axisLitCells = 0
        var axisUnlitCells = 0
        var axisPattern: [Bool] = []
        axisPattern.reserveCapacity(400)
        for floorIdx in 0..<20 {
            for bayIdx in 0..<20 {
                let px = Int(((Float(bayIdx) + 0.5) / 20.0) * Float(wallWidth))
                let py = Int((1.0 - (Float(floorIdx) + 0.5) / 20.0) * Float(wallHeight))
                let rgb = readRGB(wallPixels, width: wallWidth, px: px, py: py)
                if isClose(rgb, expectedWarmAmber) {
                    axisLitCells += 1
                    axisPattern.append(true)
                } else if isClose(rgb, expectedUnlitNight) {
                    axisUnlitCells += 1
                    axisPattern.append(false)
                } else {
                    XCTFail("Unexpected vertical wall cell RGB \(rgb) at bay=\(bayIdx) floor=\(floorIdx)")
                }
            }
        }
        let axisTotal = axisLitCells + axisUnlitCells
        XCTAssertEqual(axisTotal, 400)
        let axisLitRatio = Float(axisLitCells) / Float(axisTotal)
        let axisUnlitRatio = Float(axisUnlitCells) / Float(axisTotal)
        XCTAssertGreaterThanOrEqual(axisLitRatio, 0.35, "Class 1 axis-aligned wall lit ratio \(axisLitRatio) must be >= 0.35")
        XCTAssertLessThanOrEqual(axisLitRatio, 0.45, "Class 1 axis-aligned wall lit ratio \(axisLitRatio) must be <= 0.45")
        XCTAssertGreaterThanOrEqual(axisUnlitRatio, 0.55)
        XCTAssertLessThanOrEqual(axisUnlitRatio, 0.65)

        // --- Part 1B: Class 1 on an angled 45-degree vertical wall (181 Fremont style, length = 60 m, height = 70 m) ---
        let diag = Float(60.0 / sqrt(2.0))
        var angledFixture = ModelTileFixture()
        angledFixture.layerCount = 1
        angledFixture.layerBlocks = [
            ModelTileFixture.solidBlock(r: windowBase.x, g: windowBase.y, b: windowBase.z),
        ]
        // Wall along tangent (+1/sqrt2, +1/sqrt2, 0), outward normal (+1/sqrt2, -1/sqrt2, 0) -> (90, -90, 0).
        angledFixture.models = [
            ModelTileFixture.Model(
                id: "bm_181_fremont_angled_test",
                triangles: [
                    [SIMD3(0, 0, 0), SIMD3(diag, diag, 0), SIMD3(diag, diag, 70)],
                    [SIMD3(0, 0, 0), SIMD3(diag, diag, 70), SIMD3(0, 0, 70)],
                ],
                layer: 0,
                normal: SIMD3<Int8>(90, -90, 0),
                nightEmissive: 1,
                nightFloodlight: 0
            ),
        ]
        // Ortho camera aligned with the 45-deg face: right = (1/sqrt2, 1/sqrt2, 0), up = (0, 0, 1), depth = (-1/sqrt2, 1/sqrt2, 0).
        let invSqrt2 = Float(1.0 / sqrt(2.0))
        let angledOrtho = simd_float4x4(columns: (
            SIMD4<Float>(invSqrt2 * (2.0 / 60.0), 0, -invSqrt2 * 0.05, 0),
            SIMD4<Float>(invSqrt2 * (2.0 / 60.0), 0,  invSqrt2 * 0.05, 0),
            SIMD4<Float>(0, 2.0 / 70.0, 0, 0),
            SIMD4<Float>(-1.0, -1.0, 0.5, 1.0)
        ))
        let angledPixels = try await renderFixture(angledFixture,
                                                   width: wallWidth,
                                                   height: wallHeight,
                                                   cameraMatrix: angledOrtho,
                                                   eye: SIMD3<Float>(diag + 50, -50, 35),
                                                   nightFactor: 1.0)
        var angledLitCells = 0
        var angledUnlitCells = 0
        var angledPattern: [Bool] = []
        angledPattern.reserveCapacity(400)
        for floorIdx in 0..<20 {
            for bayIdx in 0..<20 {
                let px = Int(((Float(bayIdx) + 0.5) / 20.0) * Float(wallWidth))
                let py = Int((1.0 - (Float(floorIdx) + 0.5) / 20.0) * Float(wallHeight))
                let rgb = readRGB(angledPixels, width: wallWidth, px: px, py: py)
                if isClose(rgb, expectedWarmAmber) {
                    angledLitCells += 1
                    angledPattern.append(true)
                } else if isClose(rgb, expectedUnlitNight) {
                    angledUnlitCells += 1
                    angledPattern.append(false)
                } else {
                    XCTFail("Unexpected angled wall cell RGB \(rgb) at bay=\(bayIdx) floor=\(floorIdx)")
                }
            }
        }
        XCTAssertNotEqual(axisPattern, angledPattern, "Different model_id hashes must produce distinct window patterns")
        let angledLitRatio = Float(angledLitCells) / 400.0
        XCTAssertEqual(angledLitCells + angledUnlitCells, 400)
        XCTAssertGreaterThanOrEqual(angledLitRatio, 0.35, "Class 1 angled 45-deg wall lit ratio \(angledLitRatio) must be >= 0.35")
        XCTAssertLessThanOrEqual(angledLitRatio, 0.45, "Class 1 angled 45-deg wall lit ratio \(angledLitRatio) must be <= 0.45")

        // --- Part 2 & 3 & 4: Horizontal roof (class 1 = NO emissive) + classes 0, 2, 3, 4, 7, 255 ---
        func topQuad(x0: Float, y0: Float, x1: Float, y1: Float) -> [[SIMD3<Float>]] {
            [
                [SIMD3(x0, y0, 0), SIMD3(x1, y0, 0), SIMD3(x1, y1, 0)],
                [SIMD3(x0, y0, 0), SIMD3(x1, y1, 0), SIMD3(x0, y1, 0)],
            ]
        }
        // 7 horizontal patches across X in [0, 140], Y in [0, 20], all with upward normal (0, 0, +127):
        //   0: class 0 (none)
        //   1: class 1 (window* on horizontal top face -> MUST have ZERO emissive)
        //   2: class 2 (neon* -> solid amber on neutral albedo)
        //   3: class 3 (entrance -> solid amber)
        //   4: class 4 (lamp* -> solid amber)
        //   5: class 7 (unknown >4 -> v4/v5 solid amber fallback)
        //   6: class 255 (v5 legacy -> solid amber fallback)
        let classes: [(String, UInt8)] = [
            ("cls0_none", 0),
            ("cls1_roof", 1),
            ("cls2_neon", 2),
            ("cls3_entrance", 3),
            ("cls4_lamp", 4),
            ("cls7_unknown", 7),
            ("cls255_legacy", 255),
        ]
        var classFixture = ModelTileFixture()
        classFixture.layerCount = 1
        classFixture.layerBlocks = [
            ModelTileFixture.solidBlock(r: windowBase.x, g: windowBase.y, b: windowBase.z),
        ]
        classFixture.models = classes.enumerated().map { idx, entry in
            let x0 = Float(idx) * 20.0 + 2.0
            let x1 = Float(idx + 1) * 20.0 - 2.0
            return ModelTileFixture.Model(
                id: entry.0,
                triangles: topQuad(x0: x0, y0: 2, x1: x1, y1: 18),
                layer: 0,
                normal: SIMD3<Int8>(0, 0, 127),
                nightEmissive: entry.1,
                nightFloodlight: 0
            )
        }
        let stripW = 280
        let stripH = 40
        let topOrtho = simd_float4x4(columns: (
            SIMD4<Float>(2.0 / 140.0, 0, 0, 0),
            SIMD4<Float>(0, 2.0 / 20.0, 0, 0),
            SIMD4<Float>(0, 0, -0.05, 0),
            SIMD4<Float>(-1.0, -1.0, 0.5, 1.0)
        ))
        let stripPixels = try await renderFixture(classFixture,
                                                  width: stripW,
                                                  height: stripH,
                                                  cameraMatrix: topOrtho,
                                                  eye: SIMD3<Float>(70, 10, 100),
                                                  nightFactor: 1.0)
        var roofEmissivePixels = 0
        var roofSampledPixels = 0
        for (idx, entry) in classes.enumerated() {
            let xStart = idx * 40 + 8
            let xEnd = (idx + 1) * 40 - 8
            for py in 10..<30 {
                for px in xStart..<xEnd {
                    let rgb = readRGB(stripPixels, width: stripW, px: px, py: py)
                    if entry.1 == 0 || entry.1 == 1 {
                        if entry.1 == 1 {
                            roofSampledPixels += 1
                            if isClose(rgb, expectedWarmAmber) { roofEmissivePixels += 1 }
                        }
                        XCTAssertTrue(isClose(rgb, expectedUnlitNight),
                                      "Class \(entry.1) (\(entry.0)) on horizontal face must have ZERO emissive; got \(rgb), expected \(expectedUnlitNight)")
                    } else {
                        XCTAssertTrue(isClose(rgb, expectedWarmAmber),
                                      "Class \(entry.1) (\(entry.0)) must render solid amber; got \(rgb), expected \(expectedWarmAmber)")
                    }
                }
            }
        }
        XCTAssertEqual(roofEmissivePixels, 0)
        XCTAssertGreaterThan(roofSampledPixels, 0)

        print("WINDOW_MASK_PROOF axis_wall=\(axisLitCells)/\(axisTotal) (\(String(format: "%.1f", axisLitRatio * 100))% lit, \(String(format: "%.1f", axisUnlitRatio * 100))% unlit) angled_45_wall=\(angledLitCells)/400 (\(String(format: "%.1f", angledLitRatio * 100))% lit) roof_class1_emissive=\(roofEmissivePixels)/\(roofSampledPixels) solid_classes=[2,3,4,7,255]:OK")
    }
}
