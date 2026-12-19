// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

#ifndef ENDURE_UNIFORMS_H
#define ENDURE_UNIFORMS_H

#include <metal_stdlib>
using namespace metal;

#include "../../Render/Shaders/Shared/RenderUniforms.h"
#include "../../Render/Shaders/Shared/GroundFog.h"

// MARK: - Environment Uniforms (160 bytes, 16-byte aligned, mirrors Core WGSL EndureEnvironmentUniform)

struct EndureEnvironmentUniforms {
    float4 sunDirAndNight;      // xyz = sun direction (+X east, +Y up, +Z north), w = night [0..1]
    float4 sunColorAndDusk;     // rgb = sun key color, w = dusk [0..1]
    float4 ambientColorAndHour; // rgb = ambient color, w = local hour [0..24]
    float4 fogColorAndNear;     // rgb = fog color, w = fogNearM
    float4 fogParams;           // x = fogFarM, y = snowDepthM, z = wetness [0..1], w = timeSec
    float4 fxParams;            // x = bloomStrength, y = ssaoStrength, z = lightningFlash, w = highlightSeed
    float4 avatarCutout;        // xy = screenPx, z = cutoutDepth, w = radiusPx (<= 0 disables)
    float4 waterParams0;        // x = iceCover, y = riverIce, z = seaIce, w = iceThickCm
    float4 waterParams1;        // x = windSpeed, y = swellHeight, z = rainIntensity, w = cloudCover
    float4 windVecAndPad;       // xy = windVec, z = causticScale, w = pad
};

// MARK: - Per-Draw Transform Uniforms (160 bytes, 16-byte aligned)

struct EndureTileTransformUniforms {
    float4x4 mvp;            // local metres -> Metal clip space [0..1]
    float4x4 modelToWorld;   // local metres -> ImmersiveMap world space (+X east, +Y north, +Z up)
    float4   cameraLocalPos; // xyz = eye in local metres, w = metersPerUnit
    float4   tileWorldOffset;// xyz = tile origin in world metres (for continuous noise/water), w = flags
};

// MARK: - Packed Vertex & Instance Layouts (matched in Swift EndureGPUContracts.swift)

// 56 bytes
struct EndureBuildingVertex {
    packed_float3 pos;
    packed_float3 normal;
    packed_float2 uv;
    packed_float2 wallUv;
    packed_float4 seedFacade; // x = seed, y = facadeType, z = floorH, w = flags
};

// 36 bytes
struct EndureInstancedVertex {
    packed_float3 pos;
    packed_float3 normal;
    packed_float2 uv;
    float         windFlex;
};

// 80 bytes (16-byte aligned)
struct EndureInstanceRecord {
    float4x4 model;        // mesh-local metres -> batch/world local metres
    float4   tintAndFlags; // rgb = tint multiply, w = bitmask as float
};

// Bitmask flags encoded in EndureInstanceRecord.tintAndFlags.w
constant uint kEndureInstanceFlagNightLit    = 1u << 0;
constant uint kEndureInstanceFlagLandmark    = 1u << 1;
constant uint kEndureInstanceFlagHighlighted = 1u << 2;
constant uint kEndureInstanceFlagWindFlex    = 1u << 3;
constant uint kEndureInstanceFlagHasTexture  = 1u << 4;

// MARK: - Tree-Pattern Kit Tile Structs (matched in EndureGPUContracts.swift)

// 32 bytes (local Z-up metres)
struct EndureKitVertex {
    packed_float3 pos;
    packed_float3 normal;
    packed_float2 uv;
};

// 64 bytes (16-byte aligned)
struct EndureKitTileInstance {
    float4 row0; // tile-local 3x4 affine row 0 (East):  (m00, m01, m02, tx)
    float4 row1; // tile-local 3x4 affine row 1 (North): (m10, m11, m12, ty)
    float4 row2; // tile-local 3x4 affine row 2 (Up):    (m20, m21, m22, tz) grounded
    float4 meta; // x = flags (bit 0 night-lit), y = seed, z = pad, w = pad
};

// Bitmask flags encoded in EndureKitTileInstance.meta.x
constant uint kEndureKitFlagNightLit = 1u << 0;

// 80 bytes (16-byte aligned) — bound via setVertexBytes per tile like TreeTileUniform
struct EndureKitTileUniform {
    float4x4 model;          // tile-local Z-up metres -> flat render world (+X east, +Y north, +Z up)
    float4   originAndScale; // xyz = tile world origin, w = unitsPerMeter
};

// 32 bytes (16-byte aligned) — GPU displacement terrain lift uniforms for Endure layers
struct EndureReliefLiftUniforms {
    float4 frame;   // x = worldUnitsPerMetre, y = datumMetres, z = strength, w = liftCount (buildings) or tile_u (water)
    float4 subrect; // x = originX, y = originY, z = scale, w = tileSizeM
};

typedef EndureReliefLiftUniforms EndureKitReliefUniforms;
typedef EndureReliefLiftUniforms EndureWaterReliefUniforms;

// 40 bytes
struct EndureWaterVertex {
    packed_float3 pos;
    packed_float3 normal;
    packed_float3 color;
    float         materialId; // 16=lake, 17=pool, 39=river, 40=ocean, 41=dynamic
};

// 36 bytes
struct EndureRouteVertex {
    packed_float3 pos;
    packed_float2 uv;    // x = lateral [-1..1], y = normalized progress [0..1]
    packed_float4 color;
};

// 40 bytes
struct EndureVolumeVertex {
    packed_float3 pos;
    packed_float3 normal;
    packed_float4 color;
};

// MARK: - Shared Procedural & Lighting Helpers

/// 4x4 ordered Bayer matrix threshold in [0.5/16 .. 15.5/16].
static inline float bayer4x4(int2 p) {
    int2 bp = p & 3;
    int bm = ((bp.y ^ bp.x) & 1) * 8
           + (bp.y & 1) * 4
           + (((bp.y ^ bp.x) >> 1) & 1) * 2
           + ((bp.y >> 1) & 1);
    return (float(bm) + 0.5) / 16.0;
}

/// Returns true when the fragment should be discarded by the dithered avatar cutout circle.
static inline bool checkAvatarCutout(float4 fragPos, float4 avatarCutout) {
    if (avatarCutout.w <= 0.5) {
        return false;
    }
    float distPx = length(fragPos.xy - avatarCutout.xy);
    if (fragPos.z < avatarCutout.z && distPx < avatarCutout.w) {
        float edgeT = smoothstep(avatarCutout.w * 0.54, avatarCutout.w, distPx);
        if (edgeT < bayer4x4(int2(floor(fragPos.xy)))) {
            return true;
        }
    }
    return false;
}

/// Deterministic 2D -> 1D hash for procedural window lighting and micro-variation
/// (matches `endure-common.wgsl` `facadeHash21` 1:1).
static inline float facadeHash21(float2 p) {
    float3 p3 = fract(float3(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

/// Evaluates analytic physical sky color along view/reflection direction `dir` (+Y up),
/// matching `endure-common.wgsl` `evalPhysicalSky`.
static inline float3 evalPhysicalSky(float3 dir, float3 sunDir, float night, float dusk) {
    float3 d = normalize(dir);
    float3 s = normalize(sunDir);
    float elev = clamp(d.y, 0.0, 1.0);
    float sunDot = max(dot(d, s), 0.0);

    // Day sky: crisp Rayleigh zenith to pale horizon.
    float3 dayZenith = float3(0.18, 0.42, 0.78);
    float3 dayHorizon = float3(0.68, 0.80, 0.92);
    float3 daySky = mix(dayHorizon, dayZenith, pow(elev, 0.55));

    // Golden-hour / dusk sky: warm amber band along horizon & sun azimuth.
    float3 duskZenith = float3(0.14, 0.19, 0.38);
    float3 duskHorizon = float3(0.95, 0.52, 0.28);
    float3 duskSky = mix(duskHorizon, duskZenith, pow(elev, 0.48));

    // Night sky: deep navy zenith to slate-blue horizon.
    float3 nightZenith = float3(0.015, 0.025, 0.065);
    float3 nightHorizon = float3(0.06, 0.09, 0.16);
    float3 nightSky = mix(nightHorizon, nightZenith, pow(elev, 0.60));

    float3 sky = mix(daySky, duskSky, clamp(dusk, 0.0, 1.0));
    sky = mix(sky, nightSky, clamp(night, 0.0, 1.0));

    // Mie forward scattering halo & solar disc (suppressed at night).
    float dayMask = 1.0 - clamp(night, 0.0, 1.0);
    float3 haloColor = mix(float3(1.0, 0.94, 0.82), float3(1.0, 0.56, 0.24), clamp(dusk, 0.0, 1.0));
    float mieHalo = pow(sunDot, 12.0) * 0.35 + pow(sunDot, 128.0) * 1.4;
    sky += haloColor * mieHalo * dayMask;

    // Subtle moon glow when night.
    float3 moonDir = normalize(float3(-s.x, max(abs(s.y), 0.35), -s.z));
    float moonGlow = pow(max(dot(d, moonDir), 0.0), 48.0);
    sky += float3(0.32, 0.42, 0.60) * moonGlow * 0.25 * clamp(night, 0.0, 1.0);

    return sky;
}

/// Applies Endure distance fog in metric distance from the camera.
static inline float3 endureApplyDistanceFog(float3 color, float camDistM, constant EndureEnvironmentUniforms& env) {
    float fogNear = env.fogColorAndNear.w;
    float fogFar = env.fogParams.x;
    if (fogFar <= fogNear + 1.0) {
        return color;
    }
    float t = clamp((camDistM - fogNear) / (fogFar - fogNear), 0.0, 1.0);
    float f = t * t * (3.0 - 2.0 * t);
    return mix(color, env.fogColorAndNear.rgb, f * 0.85);
}

/// Converts a linear RGB color into sRGB for `.bgra8Unorm` render targets.
static inline float3 endureLinearToSRGB(float3 lin) {
    float3 c = max(lin, float3(0.0));
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(c, float3(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= float3(0.0031308));
}

/// Converts an sRGB color into linear RGB.
static inline float3 endureSRGBToLinear(float3 srgb) {
    float3 c = max(srgb, float3(0.0));
    float3 lo = c / 12.92;
    float3 hi = pow((c + 0.055) / 1.055, float3(2.4));
    return select(hi, lo, c <= float3(0.04045));
}

#endif
