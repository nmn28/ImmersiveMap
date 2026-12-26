// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

import Metal
import simd

/// 16-byte fragment uniform mirroring `ModelTileLighting` in `ModelTile.metal` (`buffer(5)`).
struct ModelTileLightingUniform: Equatable {
    static let bufferIndex = 5

    var nightFactor: Float
    var landmarkUplight: Float
    var isLandmark: Float
    /// World-Z clip plane for rising tiles (`kModelTileClipsBelowGround`), lifted
    /// to match the active displacement terrain surface (`0` when relief is off).
    var groundClipZ: Float = 0
}

/// One model tile, placed for the frame and ready to encode.
struct ModelTileDrawItem {
    let mesh: ModelTileMesh
    /// The tile's stored positions into the frame's flat world: the mesh's
    /// own matrix into tile space (`ModelTileMesh.positionMatrix`), then
    /// the matrix the map's own buildings of the same tile take, lowered
    /// while the tile comes up out of the ground (`ExtrusionRise`).
    let modelMatrix: matrix_float4x4
    /// Whether the tile is still partly under the ground, coming up: what
    /// is below the ground is not drawn.
    var isRising = false
    /// When true, only the tile's `landmarkIndexRanges` are drawn (used for
    /// long-range coarsest-LOD horizon landmarks beyond the near-field view).
    var landmarksOnly = false
    /// World-Z terrain lift of the ground under this tile for below-ground rise clipping.
    var groundClipZ: Float = 0
    /// Physical metres per tile-space unit (`0...4096`) at this tile's latitude and zoom,
    /// used to map tile-space coordinates into metric `(east_m, north_m, up_m)` for
    /// class-1 window cell hashing. Defaults to `1.0` for synthetic metric-unit fixtures.
    var metersPerTileUnit: Float = 1.0
    /// Bounding-sphere center XY in render world units for reflection distance culling.
    var centerXY: SIMD2<Float> = .zero
}

enum ModelTileDrawer {
    /// The models in the world pass: opaque, depth tested and written,
    /// raising the surface mask bit where they land so the horizon's haze
    /// passes them by. They are drawn nearer in depth than they stand by
    /// `depthBias`, a share of their distance from the eye
    /// (`ModelArchiveSettings.depthBias`). Regular models and Endure
    /// landmarks (`lmk_*`) draw as coalesced sub-ranges of the same
    /// zero-copy index buffer with per-class lighting uniforms.
    static func draw(renderEncoder: MTLRenderCommandEncoder,
                     cameraUniform: CameraUniform,
                     shadowBinding: ShadowReceiverBinding,
                     items: [ModelTileDrawItem],
                     depthBias: Float,
                     nightFactor: Float = 0,
                     pipeline: ModelTilePipeline,
                     surfaceMaskState: MTLDepthStencilState,
                     depthDisabledState: MTLDepthStencilState) {
        guard items.isEmpty == false else { return }

        var cameraUniformValue = cameraUniform
        renderEncoder.setCullMode(.back)
        // The models are counterclockwise-wound; Metal defaults to clockwise.
        renderEncoder.setFrontFacing(.counterClockwise)
        renderEncoder.setVertexBytes(&cameraUniformValue, length: MemoryLayout<CameraUniform>.stride, index: 1)
        var depthBiasValue = depthBias
        renderEncoder.setVertexBytes(&depthBiasValue, length: MemoryLayout<Float>.stride, index: 3)

        var shadowUniformValue = shadowBinding.uniform
        renderEncoder.setFragmentBytes(&shadowUniformValue, length: MemoryLayout<ShadowUniform>.stride, index: 4)
        renderEncoder.setFragmentTexture(shadowBinding.texture, index: 1)
        renderEncoder.setFragmentSamplerState(pipeline.baseColorSampler, index: 0)

        let clampedNight = min(max(nightFactor, 0), 1)
        var regularLighting = ModelTileLightingUniform(nightFactor: clampedNight,
                                                       landmarkUplight: 0,
                                                       isLandmark: 0)
        var landmarkLighting = ModelTileLightingUniform(nightFactor: clampedNight,
                                                        landmarkUplight: clampedNight > 0.01 ? clampedNight : 0,
                                                        isLandmark: 1)

        // Every standing tile under one pipeline and one state.
        renderEncoder.setRenderPipelineState(pipeline.pipelineState)
        renderEncoder.setDepthStencilState(surfaceMaskState)
        renderEncoder.setStencilReferenceValue(TileSourceStencilPriority.surfaceMaskBit)
        for item in items where item.mesh.indexCount > 0 && item.isRising == false {
            drawColorRanges(of: item,
                            renderEncoder: renderEncoder,
                            regularLighting: &regularLighting,
                            landmarkLighting: &landmarkLighting)
        }

        // A tile coming up out of the ground, with what is still below the
        // ground dropped.
        if items.contains(where: \.isRising) {
            renderEncoder.setRenderPipelineState(pipeline.belowGroundClippedPipelineState)
            for item in items where item.isRising && item.mesh.indexCount > 0 {
                drawColorRanges(of: item,
                                renderEncoder: renderEncoder,
                                regularLighting: &regularLighting,
                                landmarkLighting: &landmarkLighting)
            }
        }

        renderEncoder.setCullMode(.none)
        renderEncoder.setFrontFacing(.clockwise)
        renderEncoder.setDepthStencilState(depthDisabledState)
    }

    /// Mirrored planar water reflection draw: clipped below `waterClipZ`,
    /// 3200 m horizontal distance limit matching procedural buildings, `depthBias = 0`.
    static func drawReflection(renderEncoder: MTLRenderCommandEncoder,
                               mirrorCameraUniform: CameraUniform,
                               waterClipZ: Float,
                               cameraEye: SIMD3<Float>,
                               metersPerUnit: Float,
                               groundFog: GroundFogUniform,
                               items: [ModelTileDrawItem],
                               nightFactor: Float,
                               pipeline: ModelTilePipeline,
                               depthState: MTLDepthStencilState,
                               shadowFallbackTexture: MTLTexture) {
        guard items.isEmpty == false else { return }

        var bound = false
        var cameraUniformValue = mirrorCameraUniform
        var depthBiasValue: Float = 0
        var shadowUniformValue = ShadowUniform.disabled
        let clampedNight = min(max(nightFactor, 0), 1)
        var regularLighting = ModelTileLightingUniform(nightFactor: clampedNight,
                                                       landmarkUplight: 0,
                                                       isLandmark: 0,
                                                       groundClipZ: waterClipZ)
        var landmarkLighting = ModelTileLightingUniform(nightFactor: clampedNight,
                                                        landmarkUplight: clampedNight > 0.01 ? clampedNight : 0,
                                                        isLandmark: 1,
                                                        groundClipZ: waterClipZ)

        for item in items where item.mesh.indexCount > 0 {
            let distM = hypot(item.centerXY.x - cameraEye.x, item.centerXY.y - cameraEye.y) * metersPerUnit
            if distM > 3200.0 { continue }
            if !bound {
                renderEncoder.setRenderPipelineState(pipeline.reflectionPipelineState)
                renderEncoder.setDepthStencilState(depthState)
                renderEncoder.setFrontFacing(.counterClockwise)
                renderEncoder.setCullMode(.none)
                renderEncoder.setVertexBytes(&cameraUniformValue, length: MemoryLayout<CameraUniform>.stride, index: 1)
                renderEncoder.setVertexBytes(&depthBiasValue, length: MemoryLayout<Float>.stride, index: 3)
                renderEncoder.setFragmentBytes(&shadowUniformValue, length: MemoryLayout<ShadowUniform>.stride, index: 4)
                renderEncoder.setFragmentTexture(shadowFallbackTexture, index: 1)
                renderEncoder.setFragmentSamplerState(pipeline.baseColorSampler, index: 0)
                GroundFogUniform.bind(groundFog, encoder: renderEncoder)
                bound = true
            }
            var clippedItem = item
            clippedItem.groundClipZ = waterClipZ
            drawColorRanges(of: clippedItem,
                            renderEncoder: renderEncoder,
                            regularLighting: &regularLighting,
                            landmarkLighting: &landmarkLighting)
        }
    }

    private static func drawColorRanges(of item: ModelTileDrawItem,
                                        renderEncoder: MTLRenderCommandEncoder,
                                        regularLighting: inout ModelTileLightingUniform,
                                        landmarkLighting: inout ModelTileLightingUniform) {
        let hasRegular = item.landmarksOnly == false && item.mesh.regularIndexRanges.isEmpty == false
        let hasLandmarks = item.mesh.landmarkIndexRanges.isEmpty == false
        guard hasRegular || hasLandmarks else { return }

        bind(item, renderEncoder: renderEncoder, withTextures: true)
        if hasRegular {
            regularLighting.groundClipZ = item.groundClipZ
            renderEncoder.setFragmentBytes(&regularLighting,
                                           length: MemoryLayout<ModelTileLightingUniform>.stride,
                                           index: ModelTileLightingUniform.bufferIndex)
            for range in item.mesh.regularIndexRanges {
                renderEncoder.drawIndexedPrimitives(type: .triangle,
                                                    indexCount: range.count,
                                                    indexType: .uint32,
                                                    indexBuffer: item.mesh.indexBuffer,
                                                    indexBufferOffset: range.lowerBound * MemoryLayout<UInt32>.stride)
            }
        }
        if hasLandmarks {
            landmarkLighting.groundClipZ = item.groundClipZ
            renderEncoder.setFragmentBytes(&landmarkLighting,
                                           length: MemoryLayout<ModelTileLightingUniform>.stride,
                                           index: ModelTileLightingUniform.bufferIndex)
            for range in item.mesh.landmarkIndexRanges {
                renderEncoder.drawIndexedPrimitives(type: .triangle,
                                                    indexCount: range.count,
                                                    indexType: .uint32,
                                                    indexBuffer: item.mesh.indexBuffer,
                                                    indexBufferOffset: range.lowerBound * MemoryLayout<UInt32>.stride)
            }
        }
    }

    /// Depth-only replay of the tiles from the light's orthographic camera,
    /// cull `.none`, like the scene models' casters.
    static func drawShadowCasters(renderEncoder: MTLRenderCommandEncoder,
                                  lightProjectionView: matrix_float4x4,
                                  items: [ModelTileDrawItem],
                                  pipeline: ModelTilePipeline,
                                  extrudedDepthState: MTLDepthStencilState) {
        guard items.isEmpty == false else { return }

        renderEncoder.setRenderPipelineState(pipeline.shadowPipelineState)
        renderEncoder.setCullMode(.none)
        renderEncoder.setDepthStencilState(extrudedDepthState)
        renderEncoder.setDepthClipMode(.clamp)

        var castersValue = ShadowCasterUniform(lightProjectionView: lightProjectionView)
        renderEncoder.setVertexBytes(&castersValue, length: MemoryLayout<ShadowCasterUniform>.stride, index: 1)

        for item in items where item.mesh.indexCount > 0 {
            if item.landmarksOnly {
                guard item.mesh.landmarkIndexRanges.isEmpty == false else { continue }
                bind(item, renderEncoder: renderEncoder, withTextures: false)
                for range in item.mesh.landmarkIndexRanges {
                    renderEncoder.drawIndexedPrimitives(type: .triangle,
                                                        indexCount: range.count,
                                                        indexType: .uint32,
                                                        indexBuffer: item.mesh.indexBuffer,
                                                        indexBufferOffset: range.lowerBound * MemoryLayout<UInt32>.stride)
                }
            } else {
                bind(item, renderEncoder: renderEncoder, withTextures: false)
                renderEncoder.drawIndexedPrimitives(type: .triangle,
                                                    indexCount: item.mesh.indexCount,
                                                    indexType: .uint32,
                                                    indexBuffer: item.mesh.indexBuffer,
                                                    indexBufferOffset: 0)
            }
        }

        renderEncoder.setDepthClipMode(.clip)
    }

    /// A tile's vertex buffer and matrix, and its texture array for a
    /// colour pass.
    private static func bind(_ item: ModelTileDrawItem,
                             renderEncoder: MTLRenderCommandEncoder,
                             withTextures: Bool) {
        var modelMatrix = item.modelMatrix
        renderEncoder.setVertexBuffer(item.mesh.vertexBuffer, offset: 0, index: 0)
        renderEncoder.setVertexBytes(&modelMatrix, length: MemoryLayout<matrix_float4x4>.stride, index: 2)
        if withTextures {
            renderEncoder.setVertexBuffer(item.mesh.modelIdBuffer, offset: 0, index: 6)
            let s = item.metersPerTileUnit
            var tileMetersMatrix = Matrix.scaleMatrix(sx: s, sy: s, sz: s) * item.mesh.positionMatrix
            renderEncoder.setVertexBytes(&tileMetersMatrix, length: MemoryLayout<matrix_float4x4>.stride, index: 7)
            renderEncoder.setFragmentTexture(item.mesh.texture, index: 0)
        }
    }
}
