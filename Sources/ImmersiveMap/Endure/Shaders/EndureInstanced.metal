// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

#include "EndureUniforms.h"

struct EndureInstancedVertexIn {
    float3 pos      [[attribute(0)]];
    float3 normal   [[attribute(1)]];
    float2 uv       [[attribute(2)]];
    float  windFlex [[attribute(3)]];
};

struct EndureInstancedVertexOut {
    float4 position [[position]];
    float3 localPos;
    float3 worldPos;
    float3 localNormal;
    float3 worldNormal;
    float2 uv;
    float3 tint;
    uint   flags;
    float  camDistM;
};

static inline float3 endureApplyWindSway(float3 localPos,
                                         float4x4 model,
                                         float windFlex,
                                         uint flags,
                                         constant EndureEnvironmentUniforms& env) {
    if ((flags & kEndureInstanceFlagWindFlex) == 0u || windFlex <= 0.001) {
        return localPos;
    }
    float t = env.fogParams.w;
    float windSpeed = max(env.waterParams1.x, 1.5);
    float2 windDir = env.windVecAndPad.xy;
    float wLen = length(windDir);
    float2 wUnit = wLen > 1e-4 ? (windDir / wLen) : float2(1.0, 0.6);

    float3 wp = (model * float4(localPos, 1.0)).xyz;
    float wave1 = sin(t * (1.4 + windSpeed * 0.14) + wp.x * 0.7 + wp.z * 0.5);
    float wave2 = sin(t * (2.4 + windSpeed * 0.20) + wp.x * 0.3 - wp.z * 0.8) * 0.4;
    float amp = clamp(0.05 + windSpeed * 0.012, 0.05, 0.24);
    float sway = (wave1 + wave2) * windFlex * amp;
    localPos.x += sway * wUnit.x;
    localPos.z += sway * wUnit.y;
    return localPos;
}

static inline float3 endureMirroredNormal(float4x4 model, float3 n) {
    float3x3 m3 = float3x3(model[0].xyz, model[1].xyz, model[2].xyz);
    float3 c0 = cross(m3[1], m3[2]);
    float3 c1 = cross(m3[2], m3[0]);
    float3 c2 = cross(m3[0], m3[1]);
    float detSign = dot(m3[0], c0) < 0.0 ? -1.0 : 1.0;
    float3 transformed = float3x3(c0, c1, c2) * n;
    float len = length(transformed);
    return (len > 1e-6 ? (transformed / len) : float3(0.0, 1.0, 0.0)) * detSign;
}

// MARK: - Shadow Caster Entry Point

vertex float4 endureInstancedShadowVertex(EndureInstancedVertexIn in [[stage_in]],
                                          uint instanceId [[instance_id]],
                                          constant ShadowCasterMatrices& casters [[buffer(1)]],
                                          constant EndureTileTransformUniforms& batch [[buffer(2)]],
                                          constant EndureEnvironmentUniforms& env [[buffer(3)]],
                                          device const EndureInstanceRecord* instances [[buffer(4)]]) {
    EndureInstanceRecord inst = instances[instanceId];
    uint flags = uint(inst.tintAndFlags.w + 0.5);
    float3 swayed = endureApplyWindSway(in.pos, inst.model, in.windFlex, flags, env);
    float4 localPos = inst.model * float4(swayed, 1.0);
    float4 worldPos = batch.modelToWorld * localPos;
    return casters.lightProjectionView * worldPos;
}

// MARK: - Main Instanced Vertex & Fragment (T1 Kit Modules + T3 Trees/Scatter/Landmarks)

vertex EndureInstancedVertexOut endureInstancedVertex(EndureInstancedVertexIn in [[stage_in]],
                                                      uint instanceId [[instance_id]],
                                                      constant EndureTileTransformUniforms& batch [[buffer(1)]],
                                                      constant EndureEnvironmentUniforms& env [[buffer(2)]],
                                                      device const EndureInstanceRecord* instances [[buffer(3)]]) {
    EndureInstanceRecord inst = instances[instanceId];
    uint flags = uint(inst.tintAndFlags.w + 0.5);

    float3 swayed = endureApplyWindSway(in.pos, inst.model, in.windFlex, flags, env);
    float4 localPos = inst.model * float4(swayed, 1.0);
    float4 worldPos = batch.modelToWorld * localPos;

    float3 localNormal = endureMirroredNormal(inst.model, in.normal);
    float3x3 batchLinear = float3x3(batch.modelToWorld[0].xyz,
                                    batch.modelToWorld[1].xyz,
                                    batch.modelToWorld[2].xyz);
    float3 worldNormal = normalize(batchLinear * localNormal);

    EndureInstancedVertexOut out;
    out.position = batch.mvp * localPos;
    out.localPos = localPos.xyz;
    out.worldPos = worldPos.xyz;
    out.localNormal = localNormal;
    out.worldNormal = worldNormal;
    out.uv = in.uv;
    out.tint = inst.tintAndFlags.rgb;
    out.flags = flags;
    out.camDistM = length(localPos.xyz - batch.cameraLocalPos.xyz);
    return out;
}

fragment float4 endureInstancedFragment(EndureInstancedVertexOut in [[stage_in]],
                                        constant EndureEnvironmentUniforms& env [[buffer(0)]],
                                        constant EndureTileTransformUniforms& batch [[buffer(1)]],
                                        constant Shadow& shadow [[buffer(2)]],
                                        constant GroundFog& groundFog [[buffer(kGroundFogBufferIndex)]],
                                        texture2d<float> diffuseTex [[texture(0)]],
                                        depth2d_array<float> shadowMap [[texture(1)]]) {
    if (checkAvatarCutout(in.position, env.avatarCutout)) {
        discard_fragment();
    }

    constexpr sampler texSampler(filter::linear, mip_filter::linear, address::repeat);

    float4 base = float4(1.0);
    if ((in.flags & kEndureInstanceFlagHasTexture) != 0u) {
        base = diffuseTex.sample(texSampler, in.uv);
        if (base.a < 0.25) {
            discard_fragment();
        }
    }

    // Prop albedo textures are uploaded as rgba8Unorm_sRGB -> hardware sRGB->linear decode.
    float3 albedo = base.rgb * in.tint;
    float uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    float snowDepth = max(env.fogParams.y, 0.0);
    float wetness = clamp(env.fogParams.z, 0.0, 1.0);
    float3 sunDir = normalize(env.sunDirAndNight.xyz);
    float3 nL = normalize(in.localNormal);

    // Subtle snow dusting on upward-facing foliage / roofs + rain wetness darkening.
    float snowAmt = 0.0;
    if (snowDepth > 0.01) {
        snowAmt = smoothstep(0.01, 0.14, snowDepth) * smoothstep(0.40, 0.85, nL.y);
        float3 snowCol = mix(float3(0.92, 0.95, 0.98), float3(0.26, 0.32, 0.44), uNight);
        albedo = mix(albedo, snowCol, snowAmt * 0.65);
    }
    albedo *= (1.0 - 0.14 * wetness * (1.0 - snowAmt));

    // Exact STATUS.md Night Glow rule: isNightLit && uNight > 0.5 -> emissive += (1.0, 0.77, 0.42) * 0.8
    float3 emissive = float3(0.0);
    bool isNightLit = (in.flags & kEndureInstanceFlagNightLit) != 0u;
    bool isLandmark = (in.flags & kEndureInstanceFlagLandmark) != 0u;
    bool isHighlighted = (in.flags & kEndureInstanceFlagHighlighted) != 0u;

    if (isNightLit && uNight > 0.5) {
        emissive += float3(1.0, 0.77, 0.42) * 0.8;
    }
    if (isLandmark && uNight > 0.01) {
        emissive += albedo * float3(0.58, 0.50, 0.42) * uNight;
    }

    // Directional sun + ambient + engine 2-cascade CSM shadow.
    float3 lightDir = sunDir.y > 0.0
        ? sunDir
        : normalize(float3(sunDir.x, 0.05, sunDir.z) + float3(0.0, 0.0, 1e-5));
    float ndotl = max(dot(nL, lightDir), 0.0);
    float shadowFactor = sampleShadowFactor(shadow, shadowMap, in.worldPos, in.worldNormal);
    float3 shadowTint = shadowColorMultiplier(shadow, shadowFactor);

    float hemi = 0.5 + 0.5 * nL.y;
    float3 ambient = env.ambientColorAndHour.rgb * mix(0.78, 1.12, hemi);
    float3 direct = env.sunColorAndDusk.rgb * ndotl * shadowFactor;
    float3 shadowMod = mix(float3(1.0), shadowTint, 0.55);

    float3 dayOut = albedo * (ambient + direct) * shadowMod;

    // Apple-Maps-style cool-blue moonlit night floor so trees and props stay rich moonlit
    // green/wood at night, matching endure-kits.wgsl 1:1.
    float3 nightFill = mix(float3(0.55, 0.62, 0.74), float3(0.88, 0.92, 1.0), hemi * 0.6 + ndotl * 0.4);
    float3 nightLight = max(direct + ambient, nightFill * 0.85);
    float3 nightTint = mix(albedo * float3(0.42, 0.48, 0.58), float3(0.10, 0.14, 0.20), 0.18);
    float3 nightOut = nightTint * nightLight * shadowMod;

    float3 lit = mix(dayOut, nightOut, uNight) + emissive;

    // Lightning flash illumination.
    if (env.fxParams.z > 0.001) {
        lit += albedo * float3(0.75, 0.85, 1.0) * env.fxParams.z * (0.25 + 0.5 * hemi);
    }

    // Tap highlight tint (0.55, 0.8, 1.0).
    if (isHighlighted) {
        lit *= float3(0.55, 0.8, 1.0);
    }

    // Distance fog in linear space before sRGB encoding so horizon blend matches sky & Web 1:1.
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

    return float4(srgb, 1.0);
}
