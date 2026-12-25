// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import Metal

/// Shared immutable Metal render pipelines, depth-stencil states, and fallback
/// textures for all Endure 3D World Subsystems. Built once per sample count by
/// `SharedRenderResources` off the main thread.
struct EndureSharedResources: SharedGPUResources {
    let pixelFormat: MTLPixelFormat
    let buildingPipeline: MTLRenderPipelineState
    let buildingDayPipeline: MTLRenderPipelineState
    let buildingNightPipeline: MTLRenderPipelineState
    let buildingReflPipeline: MTLRenderPipelineState
    let buildingDayReflPipeline: MTLRenderPipelineState
    let buildingNightReflPipeline: MTLRenderPipelineState
    let buildingShadowPipeline: MTLRenderPipelineState
    let contactPipeline: MTLRenderPipelineState
    let instancedPipeline: MTLRenderPipelineState
    let instancedReflPipeline: MTLRenderPipelineState
    let instancedShadowPipeline: MTLRenderPipelineState
    let kitTilePipeline: MTLRenderPipelineState
    let kitTileNightPipeline: MTLRenderPipelineState
    let kitTileReflPipeline: MTLRenderPipelineState
    let kitTileNightReflPipeline: MTLRenderPipelineState
    let kitTileShadowPipeline: MTLRenderPipelineState
    let waterPipeline: MTLRenderPipelineState
    let precipPipeline: MTLRenderPipelineState
    let cloudsPipeline: MTLRenderPipelineState
    let lightningPipeline: MTLRenderPipelineState
    let routePipeline: MTLRenderPipelineState
    let volumePipeline: MTLRenderPipelineState
    let rasterOverlayPipeline: MTLRenderPipelineState
    let userLocationPipeline: MTLRenderPipelineState
    let postSsaoPipeline: MTLRenderPipelineState
    let postBloomBlurPipeline: MTLRenderPipelineState
    let postBloomCompositePipeline: MTLRenderPipelineState
    let lightsPipeline: MTLRenderPipelineState

    /// Scene depth write + raises `TileSourceStencilPriority.surfaceMaskBit` (0x80)
    /// so horizon haze & flat roads respect Endure procedural buildings & kits.
    let surfaceMaskState: MTLDepthStencilState
    /// Depth test (`.lessEqual`), no depth write: contact rings, water, routes, volumes, weather.
    let depthReadOnlyState: MTLDepthStencilState
    /// Depth test & write, no stencil: shadow caster & planar reflection passes.
    let shadowDepthState: MTLDepthStencilState

    /// 1x1 white RGBA fallback texture bound when a custom palette, facade atlas,
    /// or prop texture has not been uploaded yet.
    let fallbackWhiteTexture: MTLTexture
    /// 1x1 opaque black RGBA fallback texture bound to bloom aux when bloom is off.
    let fallbackBlackTexture: MTLTexture
    /// 1x1 transparent black RGBA fallback texture bound to water reflection when inactive.
    let fallbackTransparentTexture: MTLTexture
    /// 1x1 neutral facade atlas fallback (opaque warm gray wall, alpha = 0 = non-glass).
    let fallbackFacadeTexture: MTLTexture
    /// 1x1 white sRGB fallback texture bound when a kit palette has not been uploaded yet.
    let fallbackKitPaletteTexture: MTLTexture
    /// 1x1 zero R16Float fallback texture bound to vertex `reliefHeights` when relief is off or pending.
    let fallbackReliefTexture: MTLTexture
    /// Single zero `(upperLiftM, baseLiftM)` fallback buffer bound when a tile has no per-building lifts.
    let fallbackBuildingLiftBuffer: MTLBuffer
    /// Static Z-up unit upper-hemisphere dome mesh (`rings = 10, sectors = 24`) for `endure_weather_vs_clouds`.
    let cloudDomeVertexBuffer: MTLBuffer
    let cloudDomeIndexBuffer: MTLBuffer
    let cloudDomeIndexCount: Int
    /// Static 6-vertex unit quad buffer (`pos: 0..1`, `uv: 0..1 / 1..0`, 20B) for `endure_raster_overlay_vs_raster`.
    let rasterQuadVertexBuffer: MTLBuffer

    static func make(_ build: SharedGPUResourceBuild) -> EndureSharedResources {
        let device = build.device
        let library = build.library
        let pixelFormat = build.pixelFormat
        let sampleCount = build.sampleCount

        func makeWorldDescriptor(vertex: String,
                                 fragment: String,
                                 vertexDescriptor: MTLVertexDescriptor?,
                                 blending: Bool,
                                 additive: Bool = false) -> MTLRenderPipelineDescriptor {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = library.makeFunction(name: vertex)
            desc.fragmentFunction = library.makeFunction(name: fragment)
            desc.vertexDescriptor = vertexDescriptor
            desc.rasterSampleCount = sampleCount
            desc.colorAttachments[0].pixelFormat = pixelFormat
            desc.depthAttachmentPixelFormat = .mapDepthStencil
            desc.stencilAttachmentPixelFormat = .mapDepthStencil
            if additive {
                let ca = desc.colorAttachments[0]!
                ca.isBlendingEnabled = true
                ca.rgbBlendOperation = .add
                ca.alphaBlendOperation = .add
                ca.sourceRGBBlendFactor = .sourceAlpha
                ca.destinationRGBBlendFactor = .one
                ca.sourceAlphaBlendFactor = .one
                ca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            } else if blending {
                desc.colorAttachments[0].setAlphaBlending()
            }
            return desc
        }

        func makeShadowDescriptor(vertex: String,
                                  vertexDescriptor: MTLVertexDescriptor) -> MTLRenderPipelineDescriptor {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = library.makeFunction(name: vertex)
            desc.fragmentFunction = nil
            desc.vertexDescriptor = vertexDescriptor
            desc.rasterSampleCount = 1
            desc.depthAttachmentPixelFormat = ShadowCascadeAtlas.depthPixelFormat
            desc.inputPrimitiveTopology = .triangle
            return desc
        }

        func makeReflectionDescriptor(vertex: String,
                                      fragment: String,
                                      vertexDescriptor: MTLVertexDescriptor?) -> MTLRenderPipelineDescriptor {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = library.makeFunction(name: vertex)
            desc.fragmentFunction = library.makeFunction(name: fragment)
            desc.vertexDescriptor = vertexDescriptor
            desc.rasterSampleCount = 1
            desc.colorAttachments[0].pixelFormat = pixelFormat
            desc.depthAttachmentPixelFormat = .depth32Float
            return desc
        }

        let buildingVD = EndureVertexDescriptors.building()
        let instancedVD = EndureVertexDescriptors.instanced()
        let kitTileVD = EndureVertexDescriptors.kitTile()
        let waterVD = EndureVertexDescriptors.water()
        let routeVD = EndureVertexDescriptors.route()
        let volumeVD = EndureVertexDescriptors.volume()
        let cloudDomeVD = EndureVertexDescriptors.cloudDome()
        let rasterOverlayVD = EndureVertexDescriptors.rasterOverlay()
        let lightningVD = EndureVertexDescriptors.lightning()
        let lightInstVD = EndureVertexDescriptors.lightInstance()

        let buildingPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_buildings_vs_main",
                                            fragment: "endure_buildings_fs_main",
                                            vertexDescriptor: buildingVD,
                                            blending: false))
        let buildingDayPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_buildings_vs_main",
                                            fragment: "endure_buildings_day_fs_main",
                                            vertexDescriptor: buildingVD,
                                            blending: false))
        let buildingNightPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_buildings_vs_main",
                                            fragment: "endure_buildings_night_fs_main",
                                            vertexDescriptor: buildingVD,
                                            blending: false))
        let buildingReflPipeline = try! device.makeRenderPipelineState(
            descriptor: makeReflectionDescriptor(vertex: "endure_buildings_vs_main",
                                                 fragment: "endure_buildings_fs_main",
                                                 vertexDescriptor: buildingVD))
        let buildingDayReflPipeline = try! device.makeRenderPipelineState(
            descriptor: makeReflectionDescriptor(vertex: "endure_buildings_vs_main",
                                                 fragment: "endure_buildings_day_fs_main",
                                                 vertexDescriptor: buildingVD))
        let buildingNightReflPipeline = try! device.makeRenderPipelineState(
            descriptor: makeReflectionDescriptor(vertex: "endure_buildings_vs_main",
                                                 fragment: "endure_buildings_night_fs_main",
                                                 vertexDescriptor: buildingVD))
        let buildingShadowPipeline = try! device.makeRenderPipelineState(
            descriptor: makeShadowDescriptor(vertex: "endure_buildings_vs_shadow",
                                             vertexDescriptor: buildingVD))
        let contactPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_buildings_vs_contact",
                                            fragment: "endure_buildings_fs_contact",
                                            vertexDescriptor: buildingVD,
                                            blending: true))
        let instancedPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_kits_vs_main",
                                            fragment: "endure_kits_fs_main",
                                            vertexDescriptor: instancedVD,
                                            blending: false))
        let instancedReflPipeline = try! device.makeRenderPipelineState(
            descriptor: makeReflectionDescriptor(vertex: "endure_kits_vs_main",
                                                 fragment: "endure_kits_fs_main",
                                                 vertexDescriptor: instancedVD))
        let instancedShadowPipeline = try! device.makeRenderPipelineState(
            descriptor: makeShadowDescriptor(vertex: "endure_kits_vs_shadow",
                                             vertexDescriptor: instancedVD))
        let kitTilePipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_kit_tiles_vs_main",
                                            fragment: "endure_kit_tiles_fs_main",
                                            vertexDescriptor: kitTileVD,
                                            blending: false))
        let kitTileNightPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_kit_tiles_vs_main",
                                            fragment: "endure_kit_tiles_night_fs_main",
                                            vertexDescriptor: kitTileVD,
                                            blending: false))
        let kitTileReflPipeline = try! device.makeRenderPipelineState(
            descriptor: makeReflectionDescriptor(vertex: "endure_kit_tiles_vs_main",
                                                 fragment: "endure_kit_tiles_fs_main",
                                                 vertexDescriptor: kitTileVD))
        let kitTileNightReflPipeline = try! device.makeRenderPipelineState(
            descriptor: makeReflectionDescriptor(vertex: "endure_kit_tiles_vs_main",
                                                 fragment: "endure_kit_tiles_night_fs_main",
                                                 vertexDescriptor: kitTileVD))
        let kitTileShadowPipeline = try! device.makeRenderPipelineState(
            descriptor: makeShadowDescriptor(vertex: "endure_kit_tiles_vs_shadow",
                                             vertexDescriptor: kitTileVD))
        let waterPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_water_vs_main",
                                            fragment: "endure_water_fs_main",
                                            vertexDescriptor: waterVD,
                                            blending: true))
        let precipPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_weather_vs_precip",
                                            fragment: "endure_weather_fs_precip",
                                            vertexDescriptor: nil,
                                            blending: true))
        let cloudsPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_weather_vs_clouds",
                                            fragment: "endure_weather_fs_clouds",
                                            vertexDescriptor: cloudDomeVD,
                                            blending: true))
        let lightningPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_weather_vs_lightning",
                                            fragment: "endure_weather_fs_lightning",
                                            vertexDescriptor: lightningVD,
                                            blending: true,
                                            additive: true))
        let routePipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_overlays_vs_route",
                                            fragment: "endure_overlays_fs_route",
                                            vertexDescriptor: routeVD,
                                            blending: true))
        let volumePipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_overlays_vs_volume",
                                            fragment: "endure_overlays_fs_volume",
                                            vertexDescriptor: volumeVD,
                                            blending: true))
        let rasterOverlayPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endure_raster_overlay_vs_raster",
                                            fragment: "endure_raster_overlay_fs_raster",
                                            vertexDescriptor: rasterOverlayVD,
                                            blending: true))
        let userLocationPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endureUserLocationVertex",
                                            fragment: "endureUserLocationFragment",
                                            vertexDescriptor: nil,
                                            blending: true))

        // Post-processing pipelines (`endure_post.metal`: SSAO multiply, separable bloom blur, bloom composite)
        let ssaoDesc = MTLRenderPipelineDescriptor()
        ssaoDesc.vertexFunction = library.makeFunction(name: "endure_post_vs_fullscreen")
        ssaoDesc.fragmentFunction = library.makeFunction(name: "endure_post_fs_ssao")
        ssaoDesc.rasterSampleCount = 1
        ssaoDesc.colorAttachments[0].pixelFormat = pixelFormat
        ssaoDesc.colorAttachments[0].isBlendingEnabled = true
        ssaoDesc.colorAttachments[0].rgbBlendOperation = .add
        ssaoDesc.colorAttachments[0].alphaBlendOperation = .add
        ssaoDesc.colorAttachments[0].sourceRGBBlendFactor = .destinationColor
        ssaoDesc.colorAttachments[0].destinationRGBBlendFactor = .zero
        ssaoDesc.colorAttachments[0].sourceAlphaBlendFactor = .zero
        ssaoDesc.colorAttachments[0].destinationAlphaBlendFactor = .one
        let postSsaoPipeline = try! device.makeRenderPipelineState(descriptor: ssaoDesc)

        let bloomBlurDesc = MTLRenderPipelineDescriptor()
        bloomBlurDesc.vertexFunction = library.makeFunction(name: "endure_post_vs_fullscreen")
        bloomBlurDesc.fragmentFunction = library.makeFunction(name: "endure_post_fs_bloom_blur")
        bloomBlurDesc.rasterSampleCount = 1
        bloomBlurDesc.colorAttachments[0].pixelFormat = .rgba8Unorm
        let postBloomBlurPipeline = try! device.makeRenderPipelineState(descriptor: bloomBlurDesc)

        let bloomCompDesc = MTLRenderPipelineDescriptor()
        bloomCompDesc.vertexFunction = library.makeFunction(name: "endure_post_vs_fullscreen")
        bloomCompDesc.fragmentFunction = library.makeFunction(name: "endure_post_fs_bloom_composite")
        bloomCompDesc.rasterSampleCount = 1
        bloomCompDesc.colorAttachments[0].pixelFormat = pixelFormat
        let postBloomCompositePipeline = try! device.makeRenderPipelineState(descriptor: bloomCompDesc)

        // Night lamp light pools (`endure_lights.metal`, additive blend onto resolved scene color)
        let lightsDesc = MTLRenderPipelineDescriptor()
        lightsDesc.vertexFunction = library.makeFunction(name: "endure_lights_vs_main")
        lightsDesc.fragmentFunction = library.makeFunction(name: "endure_lights_fs_main")
        lightsDesc.vertexDescriptor = lightInstVD
        lightsDesc.rasterSampleCount = 1
        lightsDesc.colorAttachments[0].pixelFormat = pixelFormat
        lightsDesc.colorAttachments[0].isBlendingEnabled = true
        lightsDesc.colorAttachments[0].rgbBlendOperation = .add
        lightsDesc.colorAttachments[0].alphaBlendOperation = .add
        lightsDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        lightsDesc.colorAttachments[0].destinationRGBBlendFactor = .one
        lightsDesc.colorAttachments[0].sourceAlphaBlendFactor = .one
        lightsDesc.colorAttachments[0].destinationAlphaBlendFactor = .one
        let lightsPipeline = try! device.makeRenderPipelineState(descriptor: lightsDesc)

        // Depth-stencil states matching world pass & shadow passes.
        let surfaceMaskDesc = CommonDepthStates.sceneDescriptor()
        surfaceMaskDesc.frontFaceStencil = TilePriorityDepthStates.surfaceMaskWriteStencil(compare: .always)
        surfaceMaskDesc.backFaceStencil = TilePriorityDepthStates.surfaceMaskWriteStencil(compare: .always)
        let surfaceMaskState = device.makeDepthStencilState(descriptor: surfaceMaskDesc)!
        let depthReadOnlyState = device.makeDepthStencilState(descriptor: CommonDepthStates.sceneReadOnlyDescriptor())!
        let shadowDepthState = device.makeDepthStencilState(descriptor: CommonDepthStates.sceneDescriptor())!

        let fallbackWhiteTexture = makeSolidRGBA8Texture(device: device, rgba: [255, 255, 255, 255], label: "EndureFallbackWhite")
        let fallbackBlackTexture = makeSolidRGBA8Texture(device: device, rgba: [0, 0, 0, 255], label: "EndureFallbackBlack")
        let fallbackTransparentTexture = makeSolidRGBA8Texture(device: device, rgba: [0, 0, 0, 0], label: "EndureFallbackTransparent")
        let fallbackFacadeTexture = makeSRGBRGBA8Texture(device: device,
                                                         data: Data([200, 196, 188, 0]),
                                                         width: 1,
                                                         height: 1,
                                                         label: "EndureFallbackFacade")!
        let fallbackKitPaletteTexture = makeSRGBRGBA8Texture(device: device,
                                                             data: Data([255, 255, 255, 255]),
                                                             width: 1,
                                                             height: 1,
                                                             label: "EndureFallbackKitPalette")!
        let fallbackReliefTexture = makeZeroR16FloatTexture(device: device, label: "EndureFallbackRelief")
        var zeroLift = SIMD2<Float>(0, 0)
        let fallbackBuildingLiftBuffer = device.makeBuffer(
            bytes: &zeroLift,
            length: MemoryLayout<SIMD2<Float>>.stride,
            options: .storageModeShared
        )!
        fallbackBuildingLiftBuffer.label = "EndureFallbackBuildingLift"

        let (cloudDomeVB, cloudDomeIB, cloudDomeCount) = makeCloudDomeBuffers(device: device)
        let rasterQuadVB = makeRasterQuadBuffer(device: device)

        return EndureSharedResources(
            pixelFormat: pixelFormat,
            buildingPipeline: buildingPipeline,
            buildingDayPipeline: buildingDayPipeline,
            buildingNightPipeline: buildingNightPipeline,
            buildingReflPipeline: buildingReflPipeline,
            buildingDayReflPipeline: buildingDayReflPipeline,
            buildingNightReflPipeline: buildingNightReflPipeline,
            buildingShadowPipeline: buildingShadowPipeline,
            contactPipeline: contactPipeline,
            instancedPipeline: instancedPipeline,
            instancedReflPipeline: instancedReflPipeline,
            instancedShadowPipeline: instancedShadowPipeline,
            kitTilePipeline: kitTilePipeline,
            kitTileNightPipeline: kitTileNightPipeline,
            kitTileReflPipeline: kitTileReflPipeline,
            kitTileNightReflPipeline: kitTileNightReflPipeline,
            kitTileShadowPipeline: kitTileShadowPipeline,
            waterPipeline: waterPipeline,
            precipPipeline: precipPipeline,
            cloudsPipeline: cloudsPipeline,
            lightningPipeline: lightningPipeline,
            routePipeline: routePipeline,
            volumePipeline: volumePipeline,
            rasterOverlayPipeline: rasterOverlayPipeline,
            userLocationPipeline: userLocationPipeline,
            postSsaoPipeline: postSsaoPipeline,
            postBloomBlurPipeline: postBloomBlurPipeline,
            postBloomCompositePipeline: postBloomCompositePipeline,
            lightsPipeline: lightsPipeline,
            surfaceMaskState: surfaceMaskState,
            depthReadOnlyState: depthReadOnlyState,
            shadowDepthState: shadowDepthState,
            fallbackWhiteTexture: fallbackWhiteTexture,
            fallbackBlackTexture: fallbackBlackTexture,
            fallbackTransparentTexture: fallbackTransparentTexture,
            fallbackFacadeTexture: fallbackFacadeTexture,
            fallbackKitPaletteTexture: fallbackKitPaletteTexture,
            fallbackReliefTexture: fallbackReliefTexture,
            fallbackBuildingLiftBuffer: fallbackBuildingLiftBuffer,
            cloudDomeVertexBuffer: cloudDomeVB,
            cloudDomeIndexBuffer: cloudDomeIB,
            cloudDomeIndexCount: cloudDomeCount,
            rasterQuadVertexBuffer: rasterQuadVB
        )
    }

    /// Builds a static Z-up unit upper-hemisphere dome mesh (`rings = 10, sectors = 24`)
    /// matching Core's `endure-weather.wgsl` cloud dome vertex input (`domePos`).
    private static func makeCloudDomeBuffers(device: MTLDevice,
                                             rings: Int = 10,
                                             sectors: Int = 24) -> (MTLBuffer, MTLBuffer, Int) {
        var vertices: [EndureCloudDomeVertex] = []
        vertices.reserveCapacity((rings + 1) * (sectors + 1))
        for r in 0...rings {
            let elev = (Float(r) / Float(rings)) * (Float.pi * 0.5)
            let cosE = cos(elev)
            let sinE = sin(elev)
            for s in 0...sectors {
                let az = (Float(s) / Float(sectors)) * (Float.pi * 2.0)
                vertices.append(EndureCloudDomeVertex(
                    px: cosE * cos(az),
                    py: cosE * sin(az),
                    pz: sinE
                ))
            }
        }
        var indices: [UInt16] = []
        indices.reserveCapacity(rings * sectors * 6)
        let stride = sectors + 1
        for r in 0..<rings {
            for s in 0..<sectors {
                let a = UInt16(r * stride + s)
                let b = UInt16(r * stride + s + 1)
                let c = UInt16((r + 1) * stride + s)
                let d = UInt16((r + 1) * stride + s + 1)
                indices.append(contentsOf: [a, c, b, b, c, d])
            }
        }
        let vb = device.makeBuffer(
            bytes: vertices,
            length: vertices.count * MemoryLayout<EndureCloudDomeVertex>.stride,
            options: .storageModeShared
        )!
        vb.label = "EndureCloudDomeVertices"
        let ib = device.makeBuffer(
            bytes: indices,
            length: indices.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared
        )!
        ib.label = "EndureCloudDomeIndices"
        return (vb, ib, indices.count)
    }

    /// Builds a static 6-vertex Z-up unit quad (`pos: [0..1] x [0..1]`, `uv: (0..1, 1..0)`)
    /// for `endure_raster_overlay_vs_raster`.
    private static func makeRasterQuadBuffer(device: MTLDevice) -> MTLBuffer {
        let vertices: [EndureRasterOverlayVertex] = [
            EndureRasterOverlayVertex(px: 0, py: 0, pz: 0, u: 0, v: 1),
            EndureRasterOverlayVertex(px: 1, py: 0, pz: 0, u: 1, v: 1),
            EndureRasterOverlayVertex(px: 1, py: 1, pz: 0, u: 1, v: 0),
            EndureRasterOverlayVertex(px: 0, py: 0, pz: 0, u: 0, v: 1),
            EndureRasterOverlayVertex(px: 1, py: 1, pz: 0, u: 1, v: 0),
            EndureRasterOverlayVertex(px: 0, py: 1, pz: 0, u: 0, v: 0)
        ]
        let vb = device.makeBuffer(
            bytes: vertices,
            length: vertices.count * MemoryLayout<EndureRasterOverlayVertex>.stride,
            options: .storageModeShared
        )!
        vb.label = "EndureRasterQuadVertices"
        return vb
    }

    static func makeSolidRGBA8Texture(device: MTLDevice, rgba: [UInt8], label: String) -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm,
                                                            width: 1,
                                                            height: 1,
                                                            mipmapped: false)
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        let tex = device.makeTexture(descriptor: desc)!
        tex.label = label
        rgba.withUnsafeBytes { raw in
            tex.replace(region: MTLRegionMake2D(0, 0, 1, 1),
                        mipmapLevel: 0,
                        withBytes: raw.baseAddress!,
                        bytesPerRow: 4)
        }
        return tex
    }

    static func makeRGBA8Texture(device: MTLDevice,
                                 data: Data,
                                 width: Int,
                                 height: Int,
                                 label: String) -> MTLTexture? {
        guard width > 0, height > 0, data.count >= width * height * 4 else { return nil }
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm,
                                                            width: width,
                                                            height: height,
                                                            mipmapped: false)
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        tex.label = label
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            tex.replace(region: MTLRegionMake2D(0, 0, width, height),
                        mipmapLevel: 0,
                        withBytes: base,
                        bytesPerRow: width * 4)
        }
        return tex
    }

    static func makeSRGBRGBA8Texture(device: MTLDevice,
                                     data: Data,
                                     width: Int,
                                     height: Int,
                                     label: String) -> MTLTexture? {
        guard width > 0, height > 0, data.count >= width * height * 4 else { return nil }
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm_srgb,
                                                            width: width,
                                                            height: height,
                                                            mipmapped: false)
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        tex.label = label
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            tex.replace(region: MTLRegionMake2D(0, 0, width, height),
                        mipmapLevel: 0,
                        withBytes: base,
                        bytesPerRow: width * 4)
        }
        return tex
    }

    /// Creates an sRGB RGBA8 texture with a full CPU-generated straight-alpha linear
    /// mipmap chain (matching Core `create_srgb_straight_alpha_mipmapped_texture`) so
    /// `alpha == 0` masonry RGB is never premultiplied or darkened during downsampling,
    /// while straight alpha averages cleanly across distant small windows.
    static func makeSRGBStraightAlphaMipmappedTexture(device: MTLDevice,
                                                       data: Data,
                                                       width: Int,
                                                       height: Int,
                                                       label: String) -> (texture: MTLTexture, byteSize: Int)? {
        guard width > 0, height > 0, data.count >= width * height * 4 else { return nil }
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm_srgb,
                                                            width: width,
                                                            height: height,
                                                            mipmapped: true)
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        tex.label = label

        @inline(__always)
        func srgbToLinear(_ u: UInt8) -> Float {
            let x = Float(u) / 255.0
            return x <= 0.04045 ? (x / 12.92) : pow((x + 0.055) / 1.055, 2.4)
        }
        @inline(__always)
        func linearToSrgb(_ lin: Float) -> UInt8 {
            let x = max(0.0, min(lin, 1.0))
            let s = x <= 0.0031308 ? (x * 12.92) : (1.055 * pow(x, 1.0 / 2.4) - 0.055)
            return UInt8(max(0, min(255, Int((s * 255.0).rounded()))))
        }

        let level0Count = width * height * 4
        var current = [UInt8](repeating: 0, count: level0Count)
        data.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                current.withUnsafeMutableBytes { dst in
                    dst.baseAddress?.copyMemory(from: base, byteCount: level0Count)
                }
            }
        }

        var curW = width
        var curH = height
        var level = 0
        var totalBytes = 0

        while true {
            current.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                tex.replace(region: MTLRegionMake2D(0, 0, curW, curH),
                            mipmapLevel: level,
                            withBytes: base,
                            bytesPerRow: curW * 4)
            }
            totalBytes += curW * curH * 4
            if curW == 1 && curH == 1 {
                break
            }
            let nextW = max(curW / 2, 1)
            let nextH = max(curH / 2, 1)
            var next = [UInt8](repeating: 0, count: nextW * nextH * 4)
            for y in 0..<nextH {
                let sy0 = min(y * 2, curH - 1)
                let sy1 = min(y * 2 + 1, curH - 1)
                for x in 0..<nextW {
                    let sx0 = min(x * 2, curW - 1)
                    let sx1 = min(x * 2 + 1, curW - 1)
                    let i00 = (sy0 * curW + sx0) * 4
                    let i10 = (sy0 * curW + sx1) * 4
                    let i01 = (sy1 * curW + sx0) * 4
                    let i11 = (sy1 * curW + sx1) * 4
                    let r = (srgbToLinear(current[i00]) + srgbToLinear(current[i10])
                             + srgbToLinear(current[i01]) + srgbToLinear(current[i11])) * 0.25
                    let g = (srgbToLinear(current[i00 + 1]) + srgbToLinear(current[i10 + 1])
                             + srgbToLinear(current[i01 + 1]) + srgbToLinear(current[i11 + 1])) * 0.25
                    let b = (srgbToLinear(current[i00 + 2]) + srgbToLinear(current[i10 + 2])
                             + srgbToLinear(current[i01 + 2]) + srgbToLinear(current[i11 + 2])) * 0.25
                    let a = (Float(current[i00 + 3]) + Float(current[i10 + 3])
                             + Float(current[i01 + 3]) + Float(current[i11 + 3])) * 0.25
                    let dst = (y * nextW + x) * 4
                    next[dst] = linearToSrgb(r)
                    next[dst + 1] = linearToSrgb(g)
                    next[dst + 2] = linearToSrgb(b)
                    next[dst + 3] = UInt8(max(0, min(255, Int(a.rounded()))))
                }
            }
            current = next
            curW = nextW
            curH = nextH
            level += 1
        }
        return (tex, totalBytes)
    }

    static func makeZeroR16FloatTexture(device: MTLDevice, label: String) -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float,
                                                            width: 1,
                                                            height: 1,
                                                            mipmapped: false)
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        let tex = device.makeTexture(descriptor: desc)!
        tex.label = label
        var zeroHalf: UInt16 = 0
        withUnsafeBytes(of: &zeroHalf) { raw in
            tex.replace(region: MTLRegionMake2D(0, 0, 1, 1),
                        mipmapLevel: 0,
                        withBytes: raw.baseAddress!,
                        bytesPerRow: 2)
        }
        return tex
    }
}
