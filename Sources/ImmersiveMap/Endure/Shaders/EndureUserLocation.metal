// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT
//
// Standalone Apple-Maps-style user location puck, accuracy circle, and compass
// heading cone. This shader has no 1:1 WGSL source in ImmersiveMapCore.

#include <metal_stdlib>
using namespace metal;

/// 112 bytes, 16-byte aligned. Mirrored by Swift `EndureUserLocationUniforms`.
struct EndureUserLocationUniforms {
    float4x4 mvp;                 // transforms flat world (x, y, z, 1) -> Metal clip space
    float4   centerAndHalfExtent; // xy = flat world center, z = quadHalfExtentWorld, w = worldZ
    float4   radiiAndHeading;     // x = puckRadiusWorld, y = accuracyRadiusWorld, z = headingRadCW, w = hasHeading
    float4   colorAndMode;        // rgb = dot color (#007AFF), w = mode (0 = accuracy circle, 1 = puck + heading)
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
