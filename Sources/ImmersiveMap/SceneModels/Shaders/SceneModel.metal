// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;
#include "../../Render/Shaders/Shared/RenderUniforms.h"
#include "../../Render/Shaders/Shared/GroundFog.h"

// The sphere<->plane morph is evaluated ONCE per model anchor on the CPU
// (SceneModelAnchorMath) and arrives baked into the model matrix, so the model
// stays rigid through the morph and this shader is a plain rigid-body path.
//
// The ground cut (ImmersiveMapSceneModel.cutsIntoGround). The flat ground
// writes no real depth, only a rank band at the far plane (Tile.metal), so
// it hides nothing: a model sunk below the surface would show its
// underground part through the ground from every side. A model that cuts
// into the ground draws in four steps, all in the world pass
// (SceneModelDrawer): its own mesh flattened onto the ground plane raises
// the ground hole stencil bit over its outline (the footprint vertex
// function below), the mesh draws whole where the bit is raised, the mesh
// draws again where the bit is clear with every fragment below the surface
// dropped (kSceneModelClipsBelowGround), and the flattened mesh lowers the
// bit again. A fragment below the surface thus shows only in pixels whose
// view ray enters the ground inside the outline, which is the pit seen from
// above, and never where the ray meets intact ground beside the model. The
// ground itself needs no change: inside the outline the model's real depth
// beats the ground's band, so the ground fails its depth test there as it
// does under a building.

// The clipped variant of the fragment function: below-ground fragments are
// dropped. Its own pipeline, so the plain variant keeps early depth.
constant bool kSceneModelClipsBelowGround [[function_constant(0)]];

struct SceneModelVertexIn {
    float3 position [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float2 uv [[attribute(2)]];
};

struct SkinnedSceneModelVertexIn {
    float3 position [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float2 uv [[attribute(2)]];
    ushort4 joints [[attribute(3)]];
    float4 weights [[attribute(4)]];
};

struct SceneModelVertexOut {
    float4 position [[position]];
    float3 worldPosition;
    float3 worldNormal;
    float2 uv;
    // Height above the map surface under the anchor, in render units:
    // negative below the ground. Linear in the position, so it interpolates
    // exactly.
    float groundHeight;
};

struct SceneModelMaterial {
    float4 baseColor;
};

// Mirror of SceneModelGroundPlane in SceneModelAnchorMath.swift: the surface
// point under the anchor at altitude zero and the local up.
struct SceneModelGroundPlane {
    float3 surfacePosition;
    float3 up;
};

static inline float3 safeNormalize(float3 v, float3 fallback) {
    float len = length(v);
    return (len > 1e-6) ? (v / len) : fallback;
}

// Scale-normalized inverse-transpose normal transform for linear 3x3 matrices.
// Normalizing columns by maxScale before computing cofactors prevents float32
// underflow when skinning matrices carry KHR_mesh_quantization scale (~1e-4)
// or small model scales (~1e-8), while preserving non-uniform scale ratios.
static inline float3 transformNormalSafe(float3x3 linear, float3 normal, float3 fallback) {
    float maxScale = max(length(linear[0]), max(length(linear[1]), length(linear[2])));
    if (maxScale <= 0.0) {
        return fallback;
    }
    float invScale = 1.0 / maxScale;
    float3 n0 = linear[0] * invScale;
    float3 n1 = linear[1] * invScale;
    float3 n2 = linear[2] * invScale;
    float3x3 cof = float3x3(cross(n1, n2), cross(n2, n0), cross(n0, n1));
    float det = dot(n0, cof[0]);
    float3 transformed;
    if (abs(det) > 1e-6) {
        float signDet = (det < 0.0) ? -1.0 : 1.0;
        transformed = signDet * (cof * normal);
    } else {
        transformed = float3x3(n0, n1, n2) * normal;
    }
    return safeNormalize(transformed, fallback);
}

vertex SceneModelVertexOut sceneModelVertexShader(SceneModelVertexIn vertexIn [[stage_in]],
                                                  constant Camera& camera [[buffer(1)]],
                                                  constant float4x4& modelMatrix [[buffer(2)]],
                                                  constant float3x3& normalMatrix [[buffer(3)]],
                                                  constant SceneModelGroundPlane& ground [[buffer(4)]]) {
    float4 worldPosition = modelMatrix * float4(vertexIn.position, 1.0);

    SceneModelVertexOut out;
    out.position = camera.matrix * worldPosition;
    out.worldPosition = worldPosition.xyz;
    out.worldNormal = safeNormalize(normalMatrix * vertexIn.normal, float3(0.0, 0.0, 1.0));
    // Model I/O content (USD, OBJ) authors texture coordinates with a
    // bottom-left origin; Metal samples top-left, so V flips here.
    out.uv = float2(vertexIn.uv.x, 1.0 - vertexIn.uv.y);
    out.groundHeight = dot(worldPosition.xyz - ground.surfacePosition, ground.up);
    return out;
}

// The ground hole of a model that cuts into the ground: every vertex
// projected onto the ground plane along the up vector, so the mesh
// rasterises as its outline on the surface, seen by the frame's camera. The
// pipeline has no fragment function and writes no colour and no depth, the
// draw's stencil state raises or lowers the ground hole bit.
vertex float4 sceneModelGroundFootprintVertexShader(SceneModelVertexIn vertexIn [[stage_in]],
                                                    constant Camera& camera [[buffer(1)]],
                                                    constant float4x4& modelMatrix [[buffer(2)]],
                                                    constant SceneModelGroundPlane& ground [[buffer(4)]]) {
    float3 worldPosition = (modelMatrix * float4(vertexIn.position, 1.0)).xyz;
    float height = dot(worldPosition - ground.surfacePosition, ground.up);
    return camera.matrix * float4(worldPosition - ground.up * height, 1.0);
}

// Depth-only vertex of the shadow map pass; the pipeline has no fragment
// function, the rasterizer writes bare depth. One window means one draw per
// geometry into a plain 2D depth attachment.
vertex float4 sceneModelShadowVertexShader(SceneModelVertexIn vertexIn [[stage_in]],
                                           constant ShadowCasterMatrices& casters [[buffer(1)]],
                                           constant float4x4& modelMatrix [[buffer(2)]]) {
    return casters.lightProjectionView * (modelMatrix * float4(vertexIn.position, 1.0));
}

static inline float4x4 computeSkinMatrix(ushort4 joints,
                                         float4 weights,
                                         device const float4x4* jointMatrices,
                                         uint jointCount) {
    if (jointCount == 0) {
        return float4x4(1.0);
    }
    uint maxIndex = jointCount - 1;
    uint4 j = min(uint4(joints), uint4(maxIndex));
    float weightSum = weights.x + weights.y + weights.z + weights.w;
    if (weightSum <= 1e-6) {
        return float4x4(1.0);
    }
    float4 w = weights / weightSum;
    return w.x * jointMatrices[j.x]
         + w.y * jointMatrices[j.y]
         + w.z * jointMatrices[j.z]
         + w.w * jointMatrices[j.w];
}

// Skinned glTF/GLB world-pass vertex shader: applies linear-blend skinning in
// mesh space before the rigid anchor transform, then feeds the shared
// sceneModelFragmentShader so lighting, shadows and ground fog match static
// scene models identically. glTF UVs already have a top-left origin matching
// Metal, so V is passed straight through without flipping.
vertex SceneModelVertexOut skinnedSceneModelVertexShader(SkinnedSceneModelVertexIn vertexIn [[stage_in]],
                                                         constant Camera& camera [[buffer(1)]],
                                                         constant float4x4& modelMatrix [[buffer(2)]],
                                                         constant float3x3& normalMatrix [[buffer(3)]],
                                                         constant SceneModelGroundPlane& ground [[buffer(4)]],
                                                         device const float4x4* jointMatrices [[buffer(5)]],
                                                         constant uint& jointCount [[buffer(6)]]) {
    float4x4 skinMat = computeSkinMatrix(vertexIn.joints, vertexIn.weights, jointMatrices, jointCount);
    float4 skinnedPosition = skinMat * float4(vertexIn.position, 1.0);
    float3x3 skinLinear = float3x3(skinMat[0].xyz, skinMat[1].xyz, skinMat[2].xyz);
    float3 skinnedNormal = transformNormalSafe(skinLinear, vertexIn.normal, float3(0.0, 1.0, 0.0));

    float4 worldPosition = modelMatrix * skinnedPosition;

    SceneModelVertexOut out;
    out.position = camera.matrix * worldPosition;
    out.worldPosition = worldPosition.xyz;
    out.worldNormal = safeNormalize(normalMatrix * skinnedNormal, float3(0.0, 0.0, 1.0));
    out.uv = vertexIn.uv;
    out.groundHeight = dot(worldPosition.xyz - ground.surfacePosition, ground.up);
    return out;
}

vertex float4 skinnedSceneModelGroundFootprintVertexShader(SkinnedSceneModelVertexIn vertexIn [[stage_in]],
                                                           constant Camera& camera [[buffer(1)]],
                                                           constant float4x4& modelMatrix [[buffer(2)]],
                                                           constant SceneModelGroundPlane& ground [[buffer(4)]],
                                                           device const float4x4* jointMatrices [[buffer(5)]],
                                                           constant uint& jointCount [[buffer(6)]]) {
    float4x4 skinMat = computeSkinMatrix(vertexIn.joints, vertexIn.weights, jointMatrices, jointCount);
    float3 worldPosition = (modelMatrix * (skinMat * float4(vertexIn.position, 1.0))).xyz;
    float height = dot(worldPosition - ground.surfacePosition, ground.up);
    return camera.matrix * float4(worldPosition - ground.up * height, 1.0);
}

vertex float4 skinnedSceneModelShadowVertexShader(SkinnedSceneModelVertexIn vertexIn [[stage_in]],
                                                  constant ShadowCasterMatrices& casters [[buffer(1)]],
                                                  constant float4x4& modelMatrix [[buffer(2)]],
                                                  device const float4x4* jointMatrices [[buffer(5)]],
                                                  constant uint& jointCount [[buffer(6)]]) {
    float4x4 skinMat = computeSkinMatrix(vertexIn.joints, vertexIn.weights, jointMatrices, jointCount);
    float4 skinnedPosition = skinMat * float4(vertexIn.position, 1.0);
    return casters.lightProjectionView * (modelMatrix * skinnedPosition);
}

// No analytic lighting model, matching the building extrusion
// (TileExtruded.metal): the base color darkens only where the shadow map says
// the static sun is occluded: faces away from the sun are occluded by their
// own mesh in the map and come out shadowed like any cast shadow.
fragment half4 sceneModelFragmentShader(SceneModelVertexOut in [[stage_in]],
                                        constant SceneModelMaterial& material [[buffer(3)]],
                                        constant Shadow& shadow [[buffer(4)]],
                                        constant GroundFog& groundFog [[buffer(kGroundFogBufferIndex)]],
                                        texture2d<half> baseColorTexture [[texture(0)]],
                                        depth2d_array<float> shadowMap [[texture(1)]],
                                        sampler baseColorSampler [[sampler(0)]]) {
    if (kSceneModelClipsBelowGround && in.groundHeight < 0.0) {
        discard_fragment();
    }
    half4 base = baseColorTexture.sample(baseColorSampler, in.uv) * half4(material.baseColor);
    half shadowFactor = half(sampleShadowFactor(shadow, shadowMap, in.worldPosition, in.worldNormal));
    half3 lit = base.rgb * shadowColorMultiplier(shadow, shadowFactor);
    return half4(applyGroundFog(lit, in.worldPosition, groundFog), 1.0h);
}
