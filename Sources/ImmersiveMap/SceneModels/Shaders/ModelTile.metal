// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;
#include "../../Render/Shaders/Shared/RenderUniforms.h"
#include "../../Render/Shaders/Shared/GroundFog.h"

// The models of a model tile (ModelTileContents): every model of the tile
// is merged into one vertex buffer and one index buffer, in the tile's own
// space, with one texture array. A vertex says which layer of the array its
// texture is, so the whole tile draws in one call under one matrix, the
// tile's, with no bind between its models.
//
// Tile space is the flat map's: X east, Y north, Z up from the ground. A
// vertex keeps its position as a place in the tile's bounding box, and the
// model matrix takes it from there: the box's size and minimum into tile
// space, then a translation and a uniform scale, the ones the map's own
// buildings of the same tile take, so the models lie on the flat map as the
// buildings do. They draw on the flat map only, as the buildings do: at the
// zooms that show them the map is flat.

// A model is drawn a little nearer in depth than it stands (depthBias, a
// share of its distance from the eye): every vertex moves toward the eye
// along its own ray, which leaves it where it was on the screen and takes
// only its depth forward. The map's own building a model stands in for,
// where a tile did not leave it out, reaches a little out of the model, and
// this is what puts the model over it. A building standing well in front
// of the model is nearer than the share takes the model, and still covers
// it. The shadow and the ground hole take a vertex where it stands.

// The clipped variant of the fragment function: the fragments below the
// ground, the plane Z = 0, are dropped. A tile coming up out of the ground
// (ExtrusionRise) is drawn lowered, and the flat ground writes no real
// depth, so what is still below the surface would show through it. Its own
// pipeline, so the plain variant keeps early depth.
constant bool kModelTileClipsBelowGround [[function_constant(0)]];

struct ModelTileVertexIn {
    // Unsigned normalized shorts in the tile: 0...1 across the tile's
    // bounding box on each axis.
    float3 position [[attribute(0)]];
    // Signed normalized bytes in the tile.
    float3 normal [[attribute(1)]];
    // The layer of the tile's texture array.
    uint layer [[attribute(2)]];
    // Unsigned normalized shorts in the tile, V down: the origin is the top
    // left of the image, as Metal samples.
    float2 uv [[attribute(3)]];
    // Per-vertex Barrelman night lighting (bytes 14 & 15):
    // byte 14 (uchar): emissive class (0 = none, 1 = window*, 2 = neon*,
    // 3 = entrance, 4 = lamp*, >4 = legacy solid emissive; 0 on v4 tiles).
    uint emissiveClass [[attribute(4)]];
    // byte 15 (ucharNormalized): night floodlight intensity (0...1; 0 on v4 tiles).
    float nightFloodlight [[attribute(5)]];
    // Per-vertex 32-bit deterministic model ID hash (buffer 6).
    uint modelIdHash [[attribute(6)]];
};

struct ModelTileVertexOut {
    float4 position [[position]];
    float3 worldPosition;
    float3 worldNormal;
    // Pan/zoom/relief-invariant tile-local metric coordinates (east_m, north_m, up_m).
    float3 tileMetersPos;
    float2 uv;
    float nightFloodlight;
    uint layer [[flat]];
    uint emissiveClass [[flat]];
    uint modelIdHash [[flat]];
};

vertex ModelTileVertexOut modelTileVertexShader(ModelTileVertexIn vertexIn [[stage_in]],
                                                constant Camera& camera [[buffer(1)]],
                                                constant float4x4& modelMatrix [[buffer(2)]],
                                                constant float& depthBias [[buffer(3)]],
                                                constant float4x4& tileMetersMatrix [[buffer(7)]]) {
    float4 worldPosition = modelMatrix * float4(vertexIn.position, 1.0);
    float3 drawnPosition = worldPosition.xyz + (camera.eye - worldPosition.xyz) * depthBias;

    ModelTileVertexOut out;
    out.position = camera.matrix * float4(drawnPosition, 1.0);
    out.worldPosition = worldPosition.xyz;
    // The normal is in tile space already, apart from the position's box,
    // and a translation and a uniform scale leave a direction as it is.
    out.worldNormal = normalize(vertexIn.normal);
    out.tileMetersPos = (tileMetersMatrix * float4(vertexIn.position, 1.0)).xyz;
    out.uv = vertexIn.uv;
    out.nightFloodlight = vertexIn.nightFloodlight;
    out.layer = vertexIn.layer;
    out.emissiveClass = vertexIn.emissiveClass;
    out.modelIdHash = vertexIn.modelIdHash;
    return out;
}

// Depth-only vertex of the shadow map pass: no fragment function, the
// rasterizer writes bare depth.
struct ModelTileShadowVertexIn {
    float3 position [[attribute(0)]];
};

vertex float4 modelTileShadowVertexShader(ModelTileShadowVertexIn vertexIn [[stage_in]],
                                          constant ShadowCasterMatrices& casters [[buffer(1)]],
                                          constant float4x4& modelMatrix [[buffer(2)]]) {
    return casters.lightProjectionView * (modelMatrix * float4(vertexIn.position, 1.0));
}

// Deterministic per-cell window occupancy hash returning [0, 1).
static inline float modelTileWindowHash(uint modelId, int floorIdx, int bayIdx) {
    uint h = modelId ^ 0x9E3779B9u;
    h ^= as_type<uint>(floorIdx) * 0x85EBCA6Bu;
    h = (h ^ (h >> 16)) * 0x7FEB352Du;
    h ^= as_type<uint>(bayIdx) * 0xC2B2AE35u;
    h = (h ^ (h >> 15)) * 0x27D4EB2Du;
    h ^= (h >> 16);
    return float(h & 0x00FFFFFFu) / 16777216.0f;
}

// 16-byte per-draw lighting uniform (buffer(5)) mirroring ModelTileLightingUniform.
struct ModelTileLighting {
    float nightFactor;
    float landmarkUplight;
    float isLandmark;
    float groundClipZ;
};

// No analytic lighting, matching the building extrusion and the scene
// models: the texture's color darkens only where the shadow map says the
// sun is occluded, with night cooling and warm architectural floodlight
// uplighting on Endure landmarks (`id.hasPrefix("lmk_")`). The channel
// values are sampled raw, with no sRGB decode, as every model texture is.
fragment half4 modelTileFragmentShader(ModelTileVertexOut in [[stage_in]],
                                       constant Shadow& shadow [[buffer(4)]],
                                       constant ModelTileLighting& lighting [[buffer(5)]],
                                       constant GroundFog& groundFog [[buffer(kGroundFogBufferIndex)]],
                                       texture2d_array<half> baseColorTextures [[texture(0)]],
                                       depth2d_array<float> shadowMap [[texture(1)]],
                                       sampler baseColorSampler [[sampler(0)]]) {
    if (kModelTileClipsBelowGround && in.worldPosition.z < lighting.groundClipZ) {
        discard_fragment();
    }
    half4 base = baseColorTextures.sample(baseColorSampler, in.uv, in.layer);
    half shadowFactor = half(sampleShadowFactor(shadow, shadowMap, in.worldPosition, in.worldNormal));
    half3 lit = base.rgb * shadowColorMultiplier(shadow, shadowFactor);
    half nightFactor = saturate(half(lighting.nightFactor));
    half landmarkUplight = saturate(half(lighting.landmarkUplight));
    if (nightFactor > 0.01h) {
        lit *= mix(half3(1.0h), half3(0.42h, 0.46h, 0.58h), nightFactor * 0.65h);
    }
    if (landmarkUplight > 0.01h) {
        // Warm architectural floodlight uplighting matching EnvPropsLayer / EndureInstanced.metal:156.
        lit += base.rgb * half3(0.58h, 0.50h, 0.42h) * landmarkUplight;
    }
    if (nightFactor > 0.01h) {
        float nf = float(nightFactor);
        float nightFlood = clamp(in.nightFloodlight, 0.0f, 1.0f) * nf;
        float nightEmissive = 0.0f;
        uint cls = in.emissiveClass;
        if (cls == 1u) {
            // Class 1 (window*): near-vertical faces only (Z is vertical up),
            // 3.5 m floor height x 3.0 m bay width projected along face tangent,
            // ~40% of cells lit deterministically per (model_id, floor_idx, bay_idx).
            float3 n = normalize(in.worldNormal);
            if (abs(n.z) < 0.35f) {
                float2 nHoriz = n.xy;
                float hLen = length(nHoriz);
                float2 tangent = hLen > 1.0e-4f ? float2(-nHoriz.y, nHoriz.x) / hLen : float2(1.0f, 0.0f);
                int floorIdx = int(floor(in.tileMetersPos.z / 3.5f));
                float horizAlongFace = dot(in.tileMetersPos.xy, tangent);
                int bayIdx = int(floor(horizAlongFace / 3.0f));
                if (modelTileWindowHash(in.modelIdHash, floorIdx, bayIdx) < 0.4f) {
                    nightEmissive = nf;
                }
            }
        } else if (cls >= 2u) {
            // Classes 2 (neon*), 3 (entrance), 4 (lamp*), and unknown >4 (v4/v5 solid fallback, e.g. 255):
            // keep solid emissive unchanged.
            nightEmissive = nf;
        }
        if (nightFlood > 0.005f || nightEmissive > 0.005f) {
            float3 baseRGB = float3(base.rgb);
            float3 litF = float3(lit);
            if (nightFlood > 0.005f) {
                litF += baseRGB * float3(0.75f, 0.66f, 0.52f) * nightFlood;
            }
            if (nightEmissive > 0.005f) {
                float cMax = max(max(baseRGB.r, baseRGB.g), baseRGB.b);
                float cMin = min(min(baseRGB.r, baseRGB.g), baseRGB.b);
                float isNeonLike = step(0.18f, cMax - cMin);
                float3 warmWindow = float3(1.0f, 0.84f, 0.56f) * 0.92f;
                float3 neonGlow = max(baseRGB * 1.45f, float3(0.35f));
                float3 emissiveCol = mix(warmWindow, neonGlow, isNeonLike);
                litF = mix(litF, emissiveCol, nightEmissive);
            }
            lit = half3(litF);
        }
    }
    half3 fogged = applyGroundFog(lit, in.worldPosition, groundFog);
    half3 finalColor = lighting.isLandmark > 0.5f ? mix(lit, fogged, 0.45h) : fogged;
    return half4(finalColor, 1.0h);
}
