// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

#include "EndureUniforms.h"

// Tree-pattern pack-building kit instancing shader.
// Mirrors Trees.metal (per-tile uniform via setVertexBytes + immutable per-tile
// instance buffer + single-buffer module geometry) with Endure solar lighting,
// 2-cascade CSM shadows, snow/wetness, moonlit night wall floor, STATUS.md night
// window glow, distance fog, and linearToSRGB output.

/// Specializes standard (false) vs night-lit (true) submesh index draws from the
/// exact same per-tile instance buffer with zero instance duplication.
constant bool kForceNightLit [[function_constant(0)]];

/// Maximum distance from the camera eye (in metres) for drawing kit instances.
constant float kKitMaxDrawDistanceMetres = 600.0;

struct EndureKitTileVertexIn {
    float3 pos    [[attribute(0)]]; // local Z-up metres
    float3 normal [[attribute(1)]]; // local Z-up unit normal
    float2 uv     [[attribute(2)]]; // pack palette UV
};

struct EndureKitTileVertexOut {
    float4 position [[position]];
    float3 worldPos;
    half3  worldNormal;
    float2 uv;
    uint   flags;
    float  seed;
    float  camDistM;
};

static inline float3 endureKitAffinePosition(EndureKitTileInstance inst, float3 localPos) {
    float4 p = float4(localPos, 1.0);
    return float3(dot(inst.row0, p),
                  dot(inst.row1, p),
                  dot(inst.row2, p));
}

/// Cofactor matrix * detSign gives exact outward-pointing unit normals even for
/// mirrored instances (det < 0) when rendered double-sided (`cullMode(.none)`).
static inline float3 endureKitMirroredNormal(EndureKitTileInstance inst, float3 n) {
    float3 r0 = inst.row0.xyz;
    float3 r1 = inst.row1.xyz;
    float3 r2 = inst.row2.xyz;
    float3 cof0 = cross(r1, r2);
    float3 cof1 = cross(r2, r0);
    float3 cof2 = cross(r0, r1);
    float detSign = dot(r0, cof0) < 0.0 ? -1.0 : 1.0;
    float3 transformed = float3(dot(cof0, n), dot(cof1, n), dot(cof2, n)) * detSign;
    float len = length(transformed);
    return len > 1e-6 ? (transformed / len) : float3(0.0, 0.0, 1.0);
}

// MARK: - Depth-Only Shadow Caster Pass (2-Cascade CSM)

vertex float4 endureKitTileShadowVertex(EndureKitTileVertexIn in [[stage_in]],
                                        uint instanceId [[instance_id]],
                                        constant ShadowCasterMatrices& casters [[buffer(1)]],
                                        constant EndureKitTileUniform& tile [[buffer(2)]],
                                        device const EndureKitTileInstance* instances [[buffer(3)]],
                                        constant Camera& camera [[buffer(4)]]) {
    EndureKitTileInstance inst = instances[instanceId];
    float3 tilePos = endureKitAffinePosition(inst, in.pos);
    float4 worldPos = tile.model * float4(tilePos, 1.0);
    float4 instOriginWorld = tile.model * float4(inst.row0.w, inst.row1.w, inst.row2.w, 1.0);
    float safeUpm = max(tile.originAndScale.w, 1e-9);
    if (length(instOriginWorld.xyz - camera.eye) / safeUpm > kKitMaxDrawDistanceMetres) {
        return float4(0.0, 0.0, 2.0, 1.0);
    }
    return casters.lightProjectionView * worldPos;
}

// MARK: - Main World Pass (Opaque Standing Kit Geometry)

vertex EndureKitTileVertexOut endureKitTileVertex(EndureKitTileVertexIn in [[stage_in]],
                                                  uint instanceId [[instance_id]],
                                                  constant Camera& camera [[buffer(1)]],
                                                  constant EndureKitTileUniform& tile [[buffer(2)]],
                                                  device const EndureKitTileInstance* instances [[buffer(3)]]) {
    EndureKitTileInstance inst = instances[instanceId];
    float3 tilePos = endureKitAffinePosition(inst, in.pos);
    float4 worldPos = tile.model * float4(tilePos, 1.0);

    float3 tileNormal = endureKitMirroredNormal(inst, in.normal);
    // Preserve exact normal direction when vertical relief scale differs from horizontal scale.
    float xyScale = max(tile.model[0].x, 1e-9);
    float zScale = max(tile.model[2].z, 1e-9);
    float3 scaledNormal = float3(tileNormal.x * zScale, tileNormal.y * zScale, tileNormal.z * xyScale);
    float normLen = length(scaledNormal);
    float3 worldNormal = normLen > 1e-6 ? (scaledNormal / normLen) : float3(0.0, 0.0, 1.0);

    float safeUpm = max(tile.originAndScale.w, 1e-9);
    float4 instOriginWorld = tile.model * float4(inst.row0.w, inst.row1.w, inst.row2.w, 1.0);
    float instDistM = length(instOriginWorld.xyz - camera.eye) / safeUpm;

    EndureKitTileVertexOut out;
    if (instDistM > kKitMaxDrawDistanceMetres) {
        out.position = float4(0.0, 0.0, 2.0, 1.0);
    } else {
        out.position = camera.matrix * worldPos;
    }
    out.worldPos = worldPos.xyz;
    out.worldNormal = half3(worldNormal);
    out.uv = in.uv;
    out.flags = uint(max(inst.meta.x, 0.0) + 0.5);
    out.seed = inst.meta.y;
    out.camDistM = length(worldPos.xyz - camera.eye) / safeUpm;
    return out;
}

fragment half4 endureKitTileFragment(EndureKitTileVertexOut in [[stage_in]],
                                     constant EndureEnvironmentUniforms& env [[buffer(0)]],
                                     constant Shadow& shadow [[buffer(2)]],
                                     constant GroundFog& groundFog [[buffer(kGroundFogBufferIndex)]],
                                     texture2d<half> packPaletteTex [[texture(0)]],
                                     depth2d_array<float> shadowMap [[texture(1)]]) {
    if (checkAvatarCutout(in.position, env.avatarCutout)) {
        discard_fragment();
    }

    // Shared pack palette texture is uploaded as rgba8Unorm_sRGB -> hardware sRGB->linear decode.
    constexpr sampler palSampler(filter::nearest, mip_filter::none, address::clamp_to_edge);
    half4 texSample = packPaletteTex.sample(palSampler, in.uv);
    float3 albedo = float3(texSample.rgb);

    float uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    float snowDepth = max(env.fogParams.y, 0.0);
    float wetness = clamp(env.fogParams.z, 0.0, 1.0);

    float3 nW = normalize(float3(in.worldNormal));

    // Snow dusting on upward-facing surfaces (Z-up: nW.z).
    float snowAmt = 0.0;
    if (snowDepth > 0.01) {
        snowAmt = smoothstep(0.01, 0.14, snowDepth) * smoothstep(0.45, 0.85, nW.z);
        float3 snowLin = mix(float3(0.76, 0.83, 0.93), float3(0.055, 0.085, 0.16), uNight);
        albedo = mix(albedo, snowLin, snowAmt * 0.80);
    }

    // Wetness darkening (reduced under snow cover).
    albedo *= (1.0 - 0.16 * wetness * (1.0 - snowAmt));

    // Moonlit night wall floor so unlit masonry stays legible under moonlight.
    float3 nightWallLin = max(albedo * float3(0.32, 0.38, 0.54), float3(0.024, 0.034, 0.062));
    albedo = mix(albedo, nightWallLin, uNight * 0.65);

    // Convert Endure Y-up sun direction (+X east, +Y up, +Z north) to Z-up (+X east, +Y north, +Z up).
    float3 sunDir = normalize(float3(env.sunDirAndNight.x, env.sunDirAndNight.z, env.sunDirAndNight.y));
    float3 lightDir = sunDir.z > 0.0
        ? sunDir
        : normalize(float3(sunDir.x, sunDir.y, 0.05) + float3(0.0, 1e-5, 0.0));

    float ndotl = max(dot(nW, lightDir), 0.0);
    float shadowFactor = sampleShadowFactor(shadow, shadowMap, in.worldPos, nW);
    float3 shadowTint = shadowColorMultiplier(shadow, shadowFactor);

    float hemi = 0.5 + 0.5 * nW.z;
    float3 moonAmbient = float3(0.05, 0.075, 0.13) * uNight * (0.65 + 0.35 * hemi);
    float3 ambient = env.ambientColorAndHour.rgb * mix(0.75, 1.12, hemi) + moonAmbient;
    float3 direct = env.sunColorAndDusk.rgb * ndotl * shadowFactor;

    // Exact STATUS.md Night Glow rule: (1.0, 0.77, 0.42) * 0.8 when uNight > 0.5.
    bool isNightLit = kForceNightLit || ((in.flags & kEndureKitFlagNightLit) != 0u);
    float3 emissive = float3(0.0);
    if (isNightLit && uNight > 0.5) {
        emissive += float3(1.0, 0.77, 0.42) * 0.8;
    }

    float3 lit = albedo * (ambient + direct) * mix(float3(1.0), shadowTint, 0.55) + emissive;

    // Lightning flash illumination.
    if (env.fxParams.z > 0.001) {
        lit += albedo * float3(0.75, 0.85, 1.0) * env.fxParams.z * (0.25 + 0.5 * hemi);
    }

    // Distance fog in linear space before sRGB encoding so horizon blend matches sky exactly.
    float fogNear = env.fogColorAndNear.w;
    float fogFar = env.fogParams.x;
    if (fogFar > fogNear + 1.0) {
        float t = clamp((in.camDistM - fogNear) / (fogFar - fogNear), 0.0, 1.0);
        float f = t * t * (3.0 - 2.0 * t);
        float3 fogLin = endureSRGBToLinear(env.fogColorAndNear.rgb);
        lit = mix(lit, fogLin, f * 0.85);
    }

    float3 srgb = endureLinearToSRGB(lit);
    srgb = float3(applyGroundFog(half3(srgb), in.worldPos, groundFog));

    return half4(half3(srgb), 1.0h);
}
