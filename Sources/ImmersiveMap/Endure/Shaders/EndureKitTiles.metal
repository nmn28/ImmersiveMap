// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

#include "EndureUniforms.h"

// Tree-pattern pack-building kit instancing shader.
// Mirrors Trees.metal (per-tile uniform via setVertexBytes + immutable per-tile
// instance buffer + single-buffer module geometry) with Endure solar lighting,
// 2-cascade CSM shadows, snow/wetness, moonlit night wall floor, deterministic
// per-window night grid with late-night thinning, distance fog, and linearToSRGB output.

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
    float3 localPos;
    float3 localNormal;
    float2 uv;
    uint   flags;
    float  seed;
    float  instSeed [[flat]];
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

static inline float endureKitReliefLiftWorldZ(float2 instOriginXY,
                                              constant EndureKitReliefUniforms& relief,
                                              texture2d<float> reliefHeights,
                                              sampler reliefSampler) {
    if (relief.frame.z <= 0.0001 || relief.frame.x <= 0.0) {
        return 0.0;
    }
    float tileSizeM = max(relief.subrect.w, 1.0);
    float2 tileUV = saturate(float2(instOriginXY.x / tileSizeM, 1.0 - instOriginXY.y / tileSizeM));
    float2 texUV = relief.subrect.xy + tileUV * relief.subrect.z;
    float liftM = reliefHeights.sample(reliefSampler, texUV, level(0.0)).r;
    return (liftM - relief.frame.y) * relief.frame.z * relief.frame.x;
}

vertex float4 endureKitTileShadowVertex(EndureKitTileVertexIn in [[stage_in]],
                                        uint instanceId [[instance_id]],
                                        constant ShadowCasterMatrices& casters [[buffer(1)]],
                                        constant EndureKitTileUniform& tile [[buffer(2)]],
                                        device const EndureKitTileInstance* instances [[buffer(3)]],
                                        constant Camera& camera [[buffer(4)]],
                                        constant EndureKitReliefUniforms& relief [[buffer(5)]],
                                        texture2d<float> reliefHeights [[texture(0)]],
                                        sampler reliefSampler [[sampler(0)]]) {
    EndureKitTileInstance inst = instances[instanceId];
    float3 tilePos = endureKitAffinePosition(inst, in.pos);
    float4 worldPos = tile.model * float4(tilePos, 1.0);
    float4 instOriginWorld = tile.model * float4(inst.row0.w, inst.row1.w, inst.row2.w, 1.0);
    float liftWorldZ = endureKitReliefLiftWorldZ(float2(inst.row0.w, inst.row1.w),
                                                 relief,
                                                 reliefHeights,
                                                 reliefSampler);
    worldPos.z += liftWorldZ;
    instOriginWorld.z += liftWorldZ;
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
                                                  device const EndureKitTileInstance* instances [[buffer(3)]],
                                                  constant EndureKitReliefUniforms& relief [[buffer(4)]],
                                                  texture2d<float> reliefHeights [[texture(0)]],
                                                  sampler reliefSampler [[sampler(0)]]) {
    EndureKitTileInstance inst = instances[instanceId];
    float3 tilePos = endureKitAffinePosition(inst, in.pos);
    float4 worldPos = tile.model * float4(tilePos, 1.0);
    float4 instOriginWorld = tile.model * float4(inst.row0.w, inst.row1.w, inst.row2.w, 1.0);
    float liftWorldZ = endureKitReliefLiftWorldZ(float2(inst.row0.w, inst.row1.w),
                                                 relief,
                                                 reliefHeights,
                                                 reliefSampler);
    worldPos.z += liftWorldZ;
    instOriginWorld.z += liftWorldZ;

    float3 tileNormal = endureKitMirroredNormal(inst, in.normal);
    // Preserve exact normal direction when vertical relief scale differs from horizontal scale.
    float xyScale = max(tile.model[0].x, 1e-9);
    float zScale = max(tile.model[2].z, 1e-9);
    float3 scaledNormal = float3(tileNormal.x * zScale, tileNormal.y * zScale, tileNormal.z * xyScale);
    float normLen = length(scaledNormal);
    float3 worldNormal = normLen > 1e-6 ? (scaledNormal / normLen) : float3(0.0, 0.0, 1.0);

    float safeUpm = max(tile.originAndScale.w, 1e-9);
    float instDistM = length(instOriginWorld.xyz - camera.eye) / safeUpm;

    EndureKitTileVertexOut out;
    if (instDistM > kKitMaxDrawDistanceMetres) {
        out.position = float4(0.0, 0.0, 2.0, 1.0);
    } else {
        out.position = camera.matrix * worldPos;
    }
    out.worldPos = worldPos.xyz;
    out.worldNormal = half3(worldNormal);
    out.localPos = in.pos;
    out.localNormal = in.normal;
    out.uv = in.uv;
    out.flags = uint(max(inst.meta.x, 0.0) + 0.5);
    out.seed = inst.meta.y;
    out.instSeed = fract(sin(dot(float2(inst.row0.w, inst.row1.w), float2(12.9898, 78.233))) * 43758.5453);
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

    // Convert Endure Y-up sun direction (+X east, +Y up, +Z north) to Z-up (+X east, +Y north, +Z up).
    float3 sunDir = normalize(float3(env.sunDirAndNight.x, env.sunDirAndNight.z, env.sunDirAndNight.y));
    float3 lightDir = sunDir.z > 0.0
        ? sunDir
        : normalize(float3(sunDir.x, sunDir.y, 0.05) + float3(0.0, 1e-5, 0.0));

    float ndotl = max(dot(nW, lightDir), 0.0);
    float shadowFactor = sampleShadowFactor(shadow, shadowMap, in.worldPos, nW);
    float3 shadowTint = shadowColorMultiplier(shadow, shadowFactor);

    float hemi = 0.5 + 0.5 * nW.z;
    float3 ambient = env.ambientColorAndHour.rgb * mix(0.75, 1.12, hemi);
    float3 direct = env.sunColorAndDusk.rgb * ndotl * shadowFactor;
    float3 shadowMod = mix(float3(1.0), shadowTint, 0.55);

    float3 dayOut = albedo * (ambient + direct) * shadowMod;

    // Apple-Maps-style cool-blue moonlit night floor so kits are never pitch-black at night.
    float3 nightFill = mix(float3(0.55, 0.62, 0.74), float3(0.88, 0.92, 1.0), hemi * 0.6 + ndotl * 0.4);
    float3 nightLight = max(direct + ambient, nightFill * 0.85);
    float3 nightTint = mix(albedo * float3(0.36, 0.42, 0.54), float3(0.14, 0.18, 0.26), 0.25);
    float3 nightOut = nightTint * nightLight * shadowMod;

    // Deterministic per-window night occupancy & late-night thinning (10PM-2AM),
    // matching endure-buildings.wgsl and endure-kit-tiles.wgsl 1:1.
    bool isNightLit = kForceNightLit || ((in.flags & kEndureKitFlagNightLit) != 0u);
    float3 lit;
    if (isNightLit) {
        float uHour = env.ambientColorAndHour.w;
        float h = (uHour < 12.0) ? (uHour + 24.0) : uHour;
        float litShare = (0.10 + 0.40 * fract(in.instSeed * 7.13)) * mix(1.0, 0.3, smoothstep(22.0, 26.0, h));
        float3 absLN = abs(in.localNormal);
        float horiz = (absLN.x > absLN.y) ? in.localPos.y : in.localPos.x;
        float2 windowCell = float2(floor(horiz / 2.5), floor(max(in.localPos.z, 0.0) / 3.2));
        bool isWinLit = facadeHash21(windowCell + float2(in.instSeed * 100.0, 0.0)) < litShare;
        float3 litWinColor = mix(float3(1.0, 0.77, 0.42), float3(0.81, 0.89, 1.0), fract(in.instSeed * 3.7));
        float3 unlitGlass = float3(0.15, 0.17, 0.22);
        float3 nightWindow = isWinLit ? (litWinColor * 0.85) : (unlitGlass * nightLight);
        lit = mix(dayOut, nightWindow, uNight);
    } else {
        lit = mix(dayOut, nightOut, uNight);
    }

    // Lightning flash illumination.
    if (env.fxParams.z > 0.001) {
        lit += albedo * float3(0.75, 0.85, 1.0) * env.fxParams.z * (0.25 + 0.5 * hemi);
    }

    // Selected building blue highlight (matching endure-kit-tiles.wgsl:234).
    float highlightSeed = env.fxParams.w;
    if (highlightSeed > 0.0 && in.seed > 0.0 && abs(in.seed - highlightSeed) < 0.0005) {
        lit = mix(lit, float3(0.18, 0.46, 1.0), 0.45);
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
