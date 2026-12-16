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
}
