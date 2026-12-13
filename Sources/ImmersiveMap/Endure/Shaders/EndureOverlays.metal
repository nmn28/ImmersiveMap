// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

#include "EndureUniforms.h"

// MARK: - 1. Terrain-Draped 3D Route Ribbon + Outer Glow + Active Progress

struct EndureRouteUniforms {
    float4 activeColor;    // rgb = active/completed segment color, a = opacity
    float4 remainingColor; // rgb = remaining segment color, a = opacity
    float4 glowParams;     // x = progress [0..1], y = glowWidth [0..1], z = pulsePhase, w = pad
};

struct EndureRouteVertexIn {
    float3 pos   [[attribute(0)]];
    float2 uv    [[attribute(1)]]; // x = lateral [-1..1], y = route progress [0..1]
    float4 color [[attribute(2)]];
};

struct EndureRouteVertexOut {
    float4 position [[position]];
    float3 worldPos;
    float2 uv;
    float4 color;
    float  camDistM;
};

vertex EndureRouteVertexOut endureRouteVertex(EndureRouteVertexIn in [[stage_in]],
                                              constant EndureTileTransformUniforms& transform [[buffer(1)]]) {
    EndureRouteVertexOut out;
    out.position = transform.mvp * float4(in.pos, 1.0);
    out.worldPos = (transform.modelToWorld * float4(in.pos, 1.0)).xyz;
    out.uv = in.uv;
    out.color = in.color;
    out.camDistM = length(in.pos - transform.cameraLocalPos.xyz);
    return out;
}

fragment float4 endureRouteFragment(EndureRouteVertexOut in [[stage_in]],
                                    constant EndureEnvironmentUniforms& env [[buffer(0)]],
                                    constant EndureRouteUniforms& route [[buffer(1)]],
                                    constant GroundFog& groundFog [[buffer(kGroundFogBufferIndex)]]) {
    float lateral = abs(in.uv.x); // 0 = center of ribbon, 1 = outer glow edge
    float coreHalf = clamp(1.0 - route.glowParams.y, 0.25, 0.85);
    float coreMask = 1.0 - smoothstep(coreHalf - 0.08, coreHalf + 0.06, lateral);
    float glowMask = (1.0 - smoothstep(coreHalf * 0.8, 1.0, lateral)) * (1.0 - coreMask);

    float progress = route.glowParams.x;
    bool isCompleted = in.uv.y <= progress;
    float4 segColor = isCompleted ? route.activeColor : route.remainingColor;
    float3 baseRGB = in.color.rgb * segColor.rgb;

    // Bright specular ridge along ribbon center + gentle progress-head pulse.
    float centerHighlight = (1.0 - smoothstep(0.0, coreHalf * 0.55, lateral)) * 0.22;
    float headDist = abs(in.uv.y - progress);
    float headPulse = exp(-headDist * 45.0) * (0.55 + 0.45 * sin(route.glowParams.z * 5.0));

    float3 rgb = baseRGB * (1.0 + centerHighlight) + float3(0.35, 0.72, 1.0) * headPulse * 0.6;
    float alpha = (coreMask * 0.96 + glowMask * 0.42) * segColor.a * in.color.a;
    if (alpha < 0.01) {
        discard_fragment();
    }

    rgb = endureApplyDistanceFog(rgb, in.camDistM, env);
    rgb = float3(applyGroundFog(half3(rgb), in.worldPos, groundFog));
    return float4(rgb, clamp(alpha, 0.0, 1.0));
}

// MARK: - 2. 3D Overlay Volumes (Wildfire Hotspots / Perimeters / AQI Columns / Smoke Plumes)

struct EndureVolumeVertexIn {
    float3 pos    [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float4 color  [[attribute(2)]];
};

struct EndureVolumeVertexOut {
    float4 position [[position]];
    float3 localPos;
    float3 worldPos;
    float3 normal;
    float4 color;
    float  camDistM;
};

vertex EndureVolumeVertexOut endureVolumeVertex(EndureVolumeVertexIn in [[stage_in]],
                                                constant EndureTileTransformUniforms& transform [[buffer(1)]]) {
    EndureVolumeVertexOut out;
    out.position = transform.mvp * float4(in.pos, 1.0);
    out.localPos = in.pos;
    out.worldPos = (transform.modelToWorld * float4(in.pos, 1.0)).xyz;
    out.normal = normalize(in.normal);
    out.color = in.color;
    out.camDistM = length(in.pos - transform.cameraLocalPos.xyz);
    return out;
}

fragment float4 endureVolumeFragment(EndureVolumeVertexOut in [[stage_in]],
                                     constant EndureEnvironmentUniforms& env [[buffer(0)]],
                                     constant EndureTileTransformUniforms& transform [[buffer(1)]],
                                     constant GroundFog& groundFog [[buffer(kGroundFogBufferIndex)]]) {
    float3 nL = normalize(in.normal);
    float3 vL = normalize(transform.cameraLocalPos.xyz - in.localPos);
    float3 sunDir = normalize(env.sunDirAndNight.xyz);

    float ndotl = 0.45 + 0.55 * max(dot(nL, sunDir), 0.0);
    float rim = pow(1.0 - max(dot(nL, vL), 0.0), 2.5);
    float pulse = 0.88 + 0.12 * sin(env.fogParams.w * 2.6 + in.localPos.y * 0.08);

    float3 rgb = in.color.rgb * ndotl * pulse + in.color.rgb * rim * 0.45;
    float alpha = clamp(in.color.a * (0.78 + 0.22 * rim), 0.0, 1.0);
    if (alpha < 0.01) {
        discard_fragment();
    }

    rgb = endureApplyDistanceFog(rgb, in.camDistM, env);
    rgb = float3(applyGroundFog(half3(rgb), in.worldPos, groundFog));
    return float4(rgb, alpha);
}

// MARK: - 3. Night Emissive Bloom & Depth-Based Vogel-Disk SSAO Post-Processing

struct EndurePostVertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex EndurePostVertexOut endurePostVertex(uint vertexId [[vertex_id]]) {
    const float2 kPositions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    float2 pos = kPositions[vertexId % 3u];
    EndurePostVertexOut out;
    out.position = float4(pos, 0.0, 1.0);
    out.uv = float2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return out;
}

fragment float4 endureBloomFragment(EndurePostVertexOut in [[stage_in]],
                                    constant EndureEnvironmentUniforms& env [[buffer(0)]],
                                    texture2d<float> sceneColorTex [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    float4 center = sceneColorTex.sample(s, in.uv);
    float bloomStrength = env.fxParams.x;
    if (bloomStrength <= 0.001) {
        return center;
    }

    float2 texel = 1.0 / max(float2(sceneColorTex.get_width(), sceneColorTex.get_height()), float2(1.0));
    const float2 kOffsets[8] = {
        float2( 1.0,  0.0), float2(-1.0,  0.0), float2( 0.0,  1.0), float2( 0.0, -1.0),
        float2( 0.707,  0.707), float2(-0.707,  0.707), float2( 0.707, -0.707), float2(-0.707, -0.707)
    };

    float3 bloomAcc = float3(0.0);
    float threshold = mix(0.88, 0.62, clamp(env.sunDirAndNight.w, 0.0, 1.0));
    for (int r = 1; r <= 2; r++) {
        float radius = float(r) * 2.5;
        float weight = (r == 1) ? 0.65 : 0.35;
        for (int i = 0; i < 8; i++) {
            float3 tap = sceneColorTex.sample(s, in.uv + kOffsets[i] * texel * radius).rgb;
            float luma = dot(tap, float3(0.2126, 0.7152, 0.0722));
            float bright = smoothstep(threshold, threshold + 0.35, luma);
            bloomAcc += tap * bright * weight;
        }
    }
    bloomAcc *= (1.0 / 8.0);
    return float4(center.rgb + bloomAcc * bloomStrength, center.a);
}

fragment float4 endureSsaoFragment(EndurePostVertexOut in [[stage_in]],
                                   constant EndureEnvironmentUniforms& env [[buffer(0)]],
                                   texture2d<float> sceneColorTex [[texture(0)]],
                                   depth2d<float> sceneDepthTex [[texture(1)]]) {
    constexpr sampler colorSampler(filter::linear, address::clamp_to_edge);
    constexpr sampler depthSampler(filter::nearest, address::clamp_to_edge);

    float4 base = sceneColorTex.sample(colorSampler, in.uv);
    float ssaoStrength = clamp(env.fxParams.y, 0.0, 1.0);
    if (ssaoStrength <= 0.001) {
        return base;
    }

    float centerDepth = sceneDepthTex.sample(depthSampler, in.uv);
    if (centerDepth >= 0.9999) {
        return base;
    }

    float2 texel = 1.0 / max(float2(sceneDepthTex.get_width(), sceneDepthTex.get_height()), float2(1.0));
    float angleOffset = facadeHash21(in.position.xy) * 6.2831853;
    const float kGoldenAngle = 2.39996323;
    const int kTapCount = 12;

    float occlusion = 0.0;
    for (int i = 0; i < kTapCount; i++) {
        float fi = (float(i) + 0.5) / float(kTapCount);
        float r = sqrt(fi) * 7.5;
        float theta = float(i) * kGoldenAngle + angleOffset;
        float2 sampleUV = clamp(in.uv + float2(cos(theta), sin(theta)) * r * texel, float2(0.001), float2(0.999));
        float sampleDepth = sceneDepthTex.sample(depthSampler, sampleUV);
        float delta = centerDepth - sampleDepth;
        float rangeCheck = smoothstep(0.02, 0.0, abs(delta));
        occlusion += step(0.00015, delta) * rangeCheck;
    }

    float ao = 1.0 - (occlusion / float(kTapCount)) * ssaoStrength * 0.65;
    return float4(base.rgb * clamp(ao, 0.35, 1.0), base.a);
}

// MARK: - 4. Apple-Maps-Style User Location Puck, Accuracy Circle & Heading Cone

/// 112 bytes, 16-byte aligned. Mirrored by Swift `EndureUserLocationUniforms`.
struct EndureUserLocationUniforms {
    float4x4 mvp;                // transforms flat world (x, y, z, 1) -> Metal clip space
    float4   centerAndHalfExtent;// xy = flat world center, z = quadHalfExtentWorld, w = worldZ
    float4   radiiAndHeading;    // x = puckRadiusWorld, y = accuracyRadiusWorld, z = headingRadCW, w = hasHeading
    float4   colorAndMode;       // rgb = dot color (#007AFF), w = mode (0 = accuracy circle, 1 = puck + heading)
};

struct EndureUserLocationVertexOut {
    float4 position [[position]];
    float2 localWorldOffset;
};

vertex EndureUserLocationVertexOut endureUserLocationVertex(
    uint vertexId [[vertex_id]],
    constant EndureUserLocationUniforms& u [[buffer(0)]]) {
    const float2 kCorners[6] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2( 1.0,  1.0),
        float2(-1.0, -1.0),
        float2( 1.0,  1.0),
        float2(-1.0,  1.0)
    };
    float2 c = kCorners[vertexId % 6u];
    float2 offset = c * u.centerAndHalfExtent.z;
    float4 worldPos = float4(
        u.centerAndHalfExtent.x + offset.x,
        u.centerAndHalfExtent.y + offset.y,
        u.centerAndHalfExtent.w,
        1.0
    );

    EndureUserLocationVertexOut out;
    out.position = u.mvp * worldPos;
    out.localWorldOffset = offset;
    return out;
}

static inline float4 compositeSrcOver(float4 dst, float3 srcRGB, float srcA) {
    float a = clamp(srcA, 0.0, 1.0);
    float outA = a + dst.a * (1.0 - a);
    if (outA <= 1e-5) {
        return float4(0.0);
    }
    float3 outRGB = (srcRGB * a + dst.rgb * dst.a * (1.0 - a)) / outA;
    return float4(outRGB, outA);
}

fragment float4 endureUserLocationFragment(
    EndureUserLocationVertexOut in [[stage_in]],
    constant EndureUserLocationUniforms& u [[buffer(0)]]) {
    float d = length(in.localWorldOffset);
    float3 tint = u.colorAndMode.rgb;

    // Mode 0: Translucent accuracy circle + crisp border rim.
    if (u.colorAndMode.w < 0.5) {
        float accR = max(u.radiiAndHeading.y, 1e-6);
        float r = d / accR;
        float aa = max(fwidth(r), 0.004);
        float inside = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, r);
        float rim = smoothstep(max(0.0, 0.96 - aa), 0.96, r) * inside;
        float alpha = inside * 0.14 + rim * 0.24;
        if (alpha <= 0.002) {
            discard_fragment();
        }
        return float4(tint, clamp(alpha, 0.0, 1.0));
    }

    // Mode 1: Optional compass heading cone + subtle drop shadow + white ring + Apple-blue dot.
    float puckR = max(u.radiiAndHeading.x, 1e-6);
    float r = d / puckR;
    float aa = max(fwidth(r), 0.02);
    float4 acc = float4(0.0);

    // 1) Compass heading cone (when heading is available).
    if (u.radiiAndHeading.w > 0.5 && r > 0.5 && r < 3.6) {
        float2 dir = in.localWorldOffset / max(d, 1e-6);
        float heading = u.radiiAndHeading.z; // clockwise from north (+Y)
        float2 fwd = float2(sin(heading), cos(heading));
        float cosAngle = dot(dir, fwd);
        float angMask = smoothstep(0.82, 0.95, cosAngle);
        float radMask = smoothstep(0.65, 1.05, r) * (1.0 - smoothstep(1.1, 3.55, r));
        float coneA = angMask * radMask * 0.38;
        if (coneA > 0.001) {
            acc = compositeSrcOver(acc, tint, coneA);
        }
    }

    // 2) Soft drop shadow around white ring.
    float shadowA = (1.0 - smoothstep(0.95, 1.32, r)) * 0.24;
    if (shadowA > 0.001) {
        acc = compositeSrcOver(acc, float3(0.0, 0.0, 0.0), shadowA);
    }

    // 3) Crisp white outer ring.
    float ringMask = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, r);
    if (ringMask > 0.001) {
        acc = compositeSrcOver(acc, float3(1.0, 1.0, 1.0), ringMask);
    }

    // 4) Vivid Apple-Maps blue inner dot.
    float dotMask = 1.0 - smoothstep(0.72 - aa, 0.72 + aa, r);
    if (dotMask > 0.001) {
        acc = compositeSrcOver(acc, tint, dotMask);
    }

    if (acc.a <= 0.002) {
        discard_fragment();
    }
    return float4(acc.rgb, clamp(acc.a, 0.0, 1.0));
}
