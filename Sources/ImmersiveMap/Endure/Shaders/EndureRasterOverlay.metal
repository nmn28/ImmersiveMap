// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

// MARK: - External Raster Tile Overlay (RainViewer / NOAA MRMS Radar / CAMS AQI Heatmap)

/// 112 bytes, 16-byte aligned. Mirrored by Swift `EndureRasterOverlayUniforms`.
struct EndureRasterOverlayUniforms {
    float4x4 mvp;      // transforms flat world (x, y, z, 1) -> Metal clip space
    float4   tileRect; // xy = flat world SW corner, z = tileSize, w = worldZ
    float4   uvRect;   // xy = texture UV origin, zw = texture UV size
    float4   params;   // x = zoom-interpolated opacity [0..1], yzw = pad
};

struct EndureRasterOverlayVertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex EndureRasterOverlayVertexOut endureRasterOverlayVertex(
    uint vertexId [[vertex_id]],
    constant EndureRasterOverlayUniforms& u [[buffer(0)]]) {
    // Two-triangle unit quad in tile-local space: (0,0) = SW, (1,1) = NE.
    const float2 kQuad[6] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 0.0),
        float2(1.0, 1.0),
        float2(0.0, 1.0)
    };
    float2 q = kQuad[vertexId % 6u];
    float4 worldPos = float4(
        u.tileRect.x + q.x * u.tileRect.z,
        u.tileRect.y + q.y * u.tileRect.z,
        u.tileRect.w,
        1.0
    );

    EndureRasterOverlayVertexOut out;
    out.position = u.mvp * worldPos;
    // Tile image rows grow south (v=0 north, v=1 south), while flat world Y grows north.
    float2 baseUV = float2(q.x, 1.0 - q.y);
    out.uv = u.uvRect.xy + baseUV * u.uvRect.zw;
    return out;
}

fragment float4 endureRasterOverlayFragment(
    EndureRasterOverlayVertexOut in [[stage_in]],
    constant EndureRasterOverlayUniforms& u [[buffer(0)]],
    texture2d<float> tileTex [[texture(0)]]) {
    constexpr sampler s(filter::linear, mip_filter::none, address::clamp_to_edge);
    float4 texel = tileTex.sample(s, in.uv);
    float alpha = texel.a * clamp(u.params.x, 0.0, 1.0);
    if (alpha <= 0.002) {
        discard_fragment();
    }
    return float4(texel.rgb, alpha);
}
