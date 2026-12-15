// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import Metal

/// Shared immutable Metal render pipelines, depth-stencil states, and fallback
/// textures for all Endure 3D World Subsystems. Built once per sample count by
/// `SharedRenderResources` off the main thread.
struct EndureSharedResources: SharedGPUResources {
    let buildingPipeline: MTLRenderPipelineState
    let buildingShadowPipeline: MTLRenderPipelineState
    let contactPipeline: MTLRenderPipelineState
    let instancedPipeline: MTLRenderPipelineState
    let instancedShadowPipeline: MTLRenderPipelineState
    let kitTilePipeline: MTLRenderPipelineState
    let kitTileNightPipeline: MTLRenderPipelineState
    let kitTileShadowPipeline: MTLRenderPipelineState
    let waterPipeline: MTLRenderPipelineState
    let precipPipeline: MTLRenderPipelineState
    let cloudsPipeline: MTLRenderPipelineState
    let lightningPipeline: MTLRenderPipelineState
    let routePipeline: MTLRenderPipelineState
    let volumePipeline: MTLRenderPipelineState
    let rasterOverlayPipeline: MTLRenderPipelineState
    let userLocationPipeline: MTLRenderPipelineState
    let bloomPipeline: MTLRenderPipelineState
    let ssaoPipeline: MTLRenderPipelineState

    /// Scene depth write + raises `TileSourceStencilPriority.surfaceMaskBit` (0x80)
    /// so horizon haze & flat roads respect Endure procedural buildings & kits.
    let surfaceMaskState: MTLDepthStencilState
    /// Depth test (`.lessEqual`), no depth write: contact rings, water, routes, volumes, weather.
    let depthReadOnlyState: MTLDepthStencilState
    /// Depth test & write, no stencil: shadow caster passes.
    let shadowDepthState: MTLDepthStencilState

    /// 1x1 white RGBA fallback texture bound when a custom palette, facade atlas,
    /// or prop texture has not been uploaded yet.
    let fallbackWhiteTexture: MTLTexture
    /// 1x1 neutral facade atlas fallback (opaque warm gray wall, alpha = 0 = non-glass).
    let fallbackFacadeTexture: MTLTexture
    /// 1x1 white sRGB fallback texture bound when a kit palette has not been uploaded yet.
    let fallbackKitPaletteTexture: MTLTexture
    /// 1x1 zero R16Float fallback texture bound to vertex `reliefHeights` when relief is off or pending.
    let fallbackReliefTexture: MTLTexture
    /// Single zero `(upperLiftM, baseLiftM)` fallback buffer bound when a tile has no per-building lifts.
    let fallbackBuildingLiftBuffer: MTLBuffer
    /// Linear clamp-to-edge normalized sampler for vertex `reliefHeights` sampling.
    let reliefSampler: MTLSamplerState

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

        func makePostDescriptor(fragment: String) -> MTLRenderPipelineDescriptor {
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = library.makeFunction(name: "endurePostVertex")
            desc.fragmentFunction = library.makeFunction(name: fragment)
            desc.rasterSampleCount = 1
            desc.colorAttachments[0].pixelFormat = pixelFormat
            return desc
        }

        let buildingVD = EndureVertexDescriptors.building()
        let instancedVD = EndureVertexDescriptors.instanced()
        let kitTileVD = EndureVertexDescriptors.kitTile()
        let waterVD = EndureVertexDescriptors.water()
        let routeVD = EndureVertexDescriptors.route()
        let volumeVD = EndureVertexDescriptors.volume()
        let lightningVD = EndureVertexDescriptors.lightning()

        func makeKitTileWorldDescriptor(forceNightLit: Bool) -> MTLRenderPipelineDescriptor {
            let desc = MTLRenderPipelineDescriptor()
            let constants = MTLFunctionConstantValues()
            var flag = forceNightLit
            constants.setConstantValue(&flag, type: .bool, index: 0)
            desc.vertexFunction = library.makeFunction(name: "endureKitTileVertex")
            desc.fragmentFunction = try! library.makeFunction(name: "endureKitTileFragment", constantValues: constants)
            desc.vertexDescriptor = kitTileVD
            desc.rasterSampleCount = sampleCount
            desc.colorAttachments[0].pixelFormat = pixelFormat
            desc.depthAttachmentPixelFormat = .mapDepthStencil
            desc.stencilAttachmentPixelFormat = .mapDepthStencil
            return desc
        }

        let buildingPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endureBuildingVertex",
                                            fragment: "endureBuildingFragment",
                                            vertexDescriptor: buildingVD,
                                            blending: false))
        let buildingShadowPipeline = try! device.makeRenderPipelineState(
            descriptor: makeShadowDescriptor(vertex: "endureBuildingShadowVertex",
                                             vertexDescriptor: buildingVD))
        let contactPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endureContactVertex",
                                            fragment: "endureContactFragment",
                                            vertexDescriptor: buildingVD,
                                            blending: true))
        let instancedPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endureInstancedVertex",
                                            fragment: "endureInstancedFragment",
                                            vertexDescriptor: instancedVD,
                                            blending: false))
        let instancedShadowPipeline = try! device.makeRenderPipelineState(
            descriptor: makeShadowDescriptor(vertex: "endureInstancedShadowVertex",
                                             vertexDescriptor: instancedVD))
        let kitTilePipeline = try! device.makeRenderPipelineState(
            descriptor: makeKitTileWorldDescriptor(forceNightLit: false))
        let kitTileNightPipeline = try! device.makeRenderPipelineState(
            descriptor: makeKitTileWorldDescriptor(forceNightLit: true))
        let kitTileShadowPipeline = try! device.makeRenderPipelineState(
            descriptor: makeShadowDescriptor(vertex: "endureKitTileShadowVertex",
                                             vertexDescriptor: kitTileVD))
        let waterPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endureWaterVertex",
                                            fragment: "endureWaterFragment",
                                            vertexDescriptor: waterVD,
                                            blending: true))
        let precipPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endurePrecipVertex",
                                            fragment: "endurePrecipFragment",
                                            vertexDescriptor: nil,
                                            blending: true))
        let cloudsPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endureCloudsVertex",
                                            fragment: "endureCloudsFragment",
                                            vertexDescriptor: nil,
                                            blending: true))
        let lightningPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endureLightningVertex",
                                            fragment: "endureLightningFragment",
                                            vertexDescriptor: lightningVD,
                                            blending: true,
                                            additive: true))
        let routePipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endureRouteVertex",
                                            fragment: "endureRouteFragment",
                                            vertexDescriptor: routeVD,
                                            blending: true))
        let volumePipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endureVolumeVertex",
                                            fragment: "endureVolumeFragment",
                                            vertexDescriptor: volumeVD,
                                            blending: true))
        let rasterOverlayPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endureRasterOverlayVertex",
                                            fragment: "endureRasterOverlayFragment",
                                            vertexDescriptor: nil,
                                            blending: true))
        let userLocationPipeline = try! device.makeRenderPipelineState(
            descriptor: makeWorldDescriptor(vertex: "endureUserLocationVertex",
                                            fragment: "endureUserLocationFragment",
                                            vertexDescriptor: nil,
                                            blending: true))
        let bloomPipeline = try! device.makeRenderPipelineState(
            descriptor: makePostDescriptor(fragment: "endureBloomFragment"))
        let ssaoPipeline = try! device.makeRenderPipelineState(
            descriptor: makePostDescriptor(fragment: "endureSsaoFragment"))

        // Depth-stencil states matching world pass & shadow passes.
        let surfaceMaskDesc = CommonDepthStates.sceneDescriptor()
        surfaceMaskDesc.frontFaceStencil = TilePriorityDepthStates.surfaceMaskWriteStencil(compare: .always)
        surfaceMaskDesc.backFaceStencil = TilePriorityDepthStates.surfaceMaskWriteStencil(compare: .always)
        let surfaceMaskState = device.makeDepthStencilState(descriptor: surfaceMaskDesc)!
        let depthReadOnlyState = device.makeDepthStencilState(descriptor: CommonDepthStates.sceneReadOnlyDescriptor())!
        let shadowDepthState = device.makeDepthStencilState(descriptor: CommonDepthStates.sceneDescriptor())!

        let fallbackWhiteTexture = makeSolidRGBA8Texture(device: device, rgba: [255, 255, 255, 255], label: "EndureFallbackWhite")
        let fallbackFacadeTexture = makeSolidRGBA8Texture(device: device, rgba: [200, 196, 188, 0], label: "EndureFallbackFacade")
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
        let reliefSamplerDesc = MTLSamplerDescriptor()
        reliefSamplerDesc.minFilter = .linear
        reliefSamplerDesc.magFilter = .linear
        reliefSamplerDesc.mipFilter = .notMipmapped
        reliefSamplerDesc.sAddressMode = .clampToEdge
        reliefSamplerDesc.tAddressMode = .clampToEdge
        reliefSamplerDesc.normalizedCoordinates = true
        let reliefSampler = device.makeSamplerState(descriptor: reliefSamplerDesc)!

        return EndureSharedResources(
            buildingPipeline: buildingPipeline,
            buildingShadowPipeline: buildingShadowPipeline,
            contactPipeline: contactPipeline,
            instancedPipeline: instancedPipeline,
            instancedShadowPipeline: instancedShadowPipeline,
            kitTilePipeline: kitTilePipeline,
            kitTileNightPipeline: kitTileNightPipeline,
            kitTileShadowPipeline: kitTileShadowPipeline,
            waterPipeline: waterPipeline,
            precipPipeline: precipPipeline,
            cloudsPipeline: cloudsPipeline,
            lightningPipeline: lightningPipeline,
            routePipeline: routePipeline,
            volumePipeline: volumePipeline,
            rasterOverlayPipeline: rasterOverlayPipeline,
            userLocationPipeline: userLocationPipeline,
            bloomPipeline: bloomPipeline,
            ssaoPipeline: ssaoPipeline,
            surfaceMaskState: surfaceMaskState,
            depthReadOnlyState: depthReadOnlyState,
            shadowDepthState: shadowDepthState,
            fallbackWhiteTexture: fallbackWhiteTexture,
            fallbackFacadeTexture: fallbackFacadeTexture,
            fallbackKitPaletteTexture: fallbackKitPaletteTexture,
            fallbackReliefTexture: fallbackReliefTexture,
            fallbackBuildingLiftBuffer: fallbackBuildingLiftBuffer,
            reliefSampler: reliefSampler
        )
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
