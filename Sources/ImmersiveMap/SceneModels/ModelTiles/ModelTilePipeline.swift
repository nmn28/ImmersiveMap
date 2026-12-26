// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import Metal
import ModelTileFormat

/// The pipelines the models of the model tiles draw with (ModelTile.metal):
/// the opaque world-pass pipeline, its variant that drops the fragments
/// below the ground for a tile coming up out of it, and the shadow caster
/// pipeline, over the vertex a model tile carries, in the tile's space.
final class ModelTilePipeline {
    let pipelineState: MTLRenderPipelineState
    /// The opaque pipeline with `kModelTileClipsBelowGround` on: the draw
    /// of a tile still rising out of the ground (`ExtrusionRise`).
    let belowGroundClippedPipelineState: MTLRenderPipelineState
    /// Half-res planar water reflection pipeline (`sampleCount = 1`, `.depth32Float`,
    /// no stencil, `kModelTileClipsBelowGround` on to clip below `waterClipZ`).
    let reflectionPipelineState: MTLRenderPipelineState
    /// Depth-only replay into the shadow map.
    let shadowPipelineState: MTLRenderPipelineState
    let baseColorSampler: MTLSamplerState

    init(metalDevice: MTLDevice,
         pixelFormat: MTLPixelFormat,
         library: MTLLibrary,
         sampleCount: Int = 1) {
        // The vertex of a model tile, as the baker wrote it.
        let vertexDescriptor = MTLVertexDescriptor()
        // A place in the tile's bounding box: the tile's draw puts it into
        // tile space (`ModelTileContents.positionMatrix`).
        vertexDescriptor.attributes[0].format = .ushort3Normalized
        vertexDescriptor.attributes[0].offset = 0
        vertexDescriptor.attributes[0].bufferIndex = 0
        vertexDescriptor.attributes[1].format = .char3Normalized
        vertexDescriptor.attributes[1].offset = ModelTileContents.normalOffset
        vertexDescriptor.attributes[1].bufferIndex = 0
        vertexDescriptor.attributes[2].format = .uchar
        vertexDescriptor.attributes[2].offset = ModelTileContents.layerOffset
        vertexDescriptor.attributes[2].bufferIndex = 0
        vertexDescriptor.attributes[3].format = .ushort2Normalized
        vertexDescriptor.attributes[3].offset = ModelTileContents.textureCoordinateOffset
        vertexDescriptor.attributes[3].bufferIndex = 0
        // Byte 14: integer emissive class (0 = none, 1 = window*, 2 = neon*,
        // 3 = entrance, 4 = lamp*, >4 = legacy solid).
        vertexDescriptor.attributes[4].format = .uchar
        vertexDescriptor.attributes[4].offset = ModelTileContents.nightLightOffset
        vertexDescriptor.attributes[4].bufferIndex = 0
        // Byte 15: unsigned normalized night floodlight intensity (0...255 -> 0...1).
        vertexDescriptor.attributes[5].format = .ucharNormalized
        vertexDescriptor.attributes[5].offset = ModelTileContents.nightLightOffset + 1
        vertexDescriptor.attributes[5].bufferIndex = 0
        vertexDescriptor.layouts[0].stride = ModelTileContents.vertexStride
        vertexDescriptor.layouts[0].stepFunction = .perVertex

        // Per-vertex 32-bit deterministic model ID hash (vertex buffer 6) for
        // class-1 vertical-face window masking.
        vertexDescriptor.attributes[6].format = .uint
        vertexDescriptor.attributes[6].offset = 0
        vertexDescriptor.attributes[6].bufferIndex = 6
        vertexDescriptor.layouts[6].stride = MemoryLayout<UInt32>.stride
        vertexDescriptor.layouts[6].stepFunction = .perVertex

        // Shadow pass only reads vertex position from buffer 0.
        let shadowVertexDescriptor = MTLVertexDescriptor()
        shadowVertexDescriptor.attributes[0].format = .ushort3Normalized
        shadowVertexDescriptor.attributes[0].offset = 0
        shadowVertexDescriptor.attributes[0].bufferIndex = 0
        shadowVertexDescriptor.layouts[0].stride = ModelTileContents.vertexStride
        shadowVertexDescriptor.layouts[0].stepFunction = .perVertex

        let vertexFunction = library.makeFunction(name: "modelTileVertexShader")

        func makeFragmentFunction(clipsBelowGround: Bool) -> MTLFunction {
            let constants = MTLFunctionConstantValues()
            var clips = clipsBelowGround
            constants.setConstantValue(&clips, type: .bool, index: 0)
            return try! library.makeFunction(name: "modelTileFragmentShader", constantValues: constants)
        }

        func makeMainDescriptor(clipsBelowGround: Bool) -> MTLRenderPipelineDescriptor {
            let pipelineDescriptor = MTLRenderPipelineDescriptor()
            pipelineDescriptor.vertexFunction = vertexFunction
            pipelineDescriptor.fragmentFunction = makeFragmentFunction(clipsBelowGround: clipsBelowGround)
            pipelineDescriptor.vertexDescriptor = vertexDescriptor
            pipelineDescriptor.rasterSampleCount = sampleCount
            pipelineDescriptor.colorAttachments[0].pixelFormat = pixelFormat
            pipelineDescriptor.depthAttachmentPixelFormat = .mapDepthStencil
            pipelineDescriptor.stencilAttachmentPixelFormat = .mapDepthStencil
            return pipelineDescriptor
        }

        self.pipelineState = try! metalDevice.makeRenderPipelineState(
            descriptor: makeMainDescriptor(clipsBelowGround: false))
        self.belowGroundClippedPipelineState = try! metalDevice.makeRenderPipelineState(
            descriptor: makeMainDescriptor(clipsBelowGround: true))

        let reflDescriptor = MTLRenderPipelineDescriptor()
        reflDescriptor.vertexFunction = vertexFunction
        reflDescriptor.fragmentFunction = makeFragmentFunction(clipsBelowGround: true)
        reflDescriptor.vertexDescriptor = vertexDescriptor
        reflDescriptor.rasterSampleCount = 1
        reflDescriptor.colorAttachments[0].pixelFormat = pixelFormat
        reflDescriptor.depthAttachmentPixelFormat = .depth32Float
        reflDescriptor.stencilAttachmentPixelFormat = .invalid
        self.reflectionPipelineState = try! metalDevice.makeRenderPipelineState(descriptor: reflDescriptor)

        let shadowDescriptor = MTLRenderPipelineDescriptor()
        shadowDescriptor.vertexFunction = library.makeFunction(name: "modelTileShadowVertexShader")
        shadowDescriptor.fragmentFunction = nil
        shadowDescriptor.vertexDescriptor = shadowVertexDescriptor
        shadowDescriptor.rasterSampleCount = 1
        shadowDescriptor.depthAttachmentPixelFormat = ShadowCascadeAtlas.depthPixelFormat
        shadowDescriptor.inputPrimitiveTopology = .triangle
        self.shadowPipelineState = try! metalDevice.makeRenderPipelineState(descriptor: shadowDescriptor)

        // The array has no repeat: a model tile's texture coordinates stay
        // inside the unit square, so the edge is clamped and a layer never
        // wraps into its own far side.
        let samplerDescriptor = MTLSamplerDescriptor()
        samplerDescriptor.minFilter = .linear
        samplerDescriptor.magFilter = .linear
        samplerDescriptor.mipFilter = .linear
        samplerDescriptor.sAddressMode = .clampToEdge
        samplerDescriptor.tAddressMode = .clampToEdge
        // A facade is seen at a slant more often than head on.
        samplerDescriptor.maxAnisotropy = 4
        self.baseColorSampler = metalDevice.makeSamplerState(descriptor: samplerDescriptor)!
    }
}

/// Shared by every renderer of the process (`SharedRenderResources`).
extension ModelTilePipeline: SharedGPUResources {
    static func make(_ build: SharedGPUResourceBuild) -> ModelTilePipeline {
        ModelTilePipeline(metalDevice: build.device,
                          pixelFormat: build.pixelFormat,
                          library: build.library,
                          sampleCount: build.sampleCount)
    }
}
