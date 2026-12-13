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

    float3 albedo = base.rgb;
    float uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    float snowDepth = env.fogParams.y;
    float3 sunDir = normalize(env.sunDirAndNight.xyz);
    float3 nL = normalize(in.localNormal);

    // Subtle snow dusting on upward-facing foliage / roofs.
    if (snowDepth > 0.01) {
        float snowAmt = smoothstep(0.01, 0.14, snowDepth) * smoothstep(0.40, 0.85, nL.y);
        float3 snowCol = mix(float3(0.88, 0.92, 0.97), float3(0.26, 0.32, 0.44), uNight);
        albedo = mix(albedo, snowCol, snowAmt * 0.65);
    }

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

    float3 lit = albedo * (ambient + direct) * mix(float3(1.0), shadowTint, 0.55) + emissive;

    // Lightning flash illumination.
    if (env.fxParams.z > 0.001) {
        lit += albedo * float3(0.75, 0.85, 1.0) * env.fxParams.z * (0.25 + 0.5 * hemi);
    }

    // Instance tint multiply + tap highlight tint (0.55, 0.8, 1.0).
    lit *= in.tint;
    if (isHighlighted) {
        lit *= float3(0.55, 0.8, 1.0);
    }

    lit = endureApplyDistanceFog(lit, in.camDistM, env);
    lit = float3(applyGroundFog(half3(lit), in.worldPos, groundFog));

    return float4(lit, 1.0);
}
