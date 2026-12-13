// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

#include "EndureUniforms.h"

// MARK: - Weather Uniforms (112 bytes, 16-byte aligned)

struct EndureWeatherUniforms {
    float4x4 viewProj;            // camera-relative local metres (+X east, +Y up, +Z north) -> clip space
    float4   cameraPosAndMode;    // xyz = world wrap anchor metres, w = precipMode (1=rain,2=snow,3=sleet,4=hail,5=dust,6=smoke)
    float4   cameraRightAndPower; // xyz = billboard right in local metres, w = precipIntensity [0..1]
    float4   cameraUpAndScale;    // xyz = billboard up in local metres, w = cloudAltitudeM / lightningIntensity
};

// MARK: - 1. GPU Precipitation Particles (3600 particles in 96x54x96m wrap box)

struct EndurePrecipVertexOut {
    float4 position [[position]];
    float2 quadUv;
    float  alpha;
    float  mode;
};

static inline float3 endurePrecipHash3(uint id) {
    float f = float(id) + 1.0;
    float x = fract(sin(f * 127.1 + 311.7) * 43758.5453);
    float y = fract(sin(f * 269.5 + 183.3) * 43758.5453);
    float z = fract(sin(f * 419.2 + 371.9) * 43758.5453);
    return float3(x, y, z);
}

vertex EndurePrecipVertexOut endurePrecipVertex(uint vertexId [[vertex_id]],
                                                uint instanceId [[instance_id]],
                                                constant EndureWeatherUniforms& w [[buffer(0)]],
                                                constant EndureEnvironmentUniforms& env [[buffer(1)]]) {
    const float2 kQuadCorners[6] = {
        float2(-0.5, -0.5), float2( 0.5, -0.5), float2( 0.5,  0.5),
        float2(-0.5, -0.5), float2( 0.5,  0.5), float2(-0.5,  0.5)
    };
    float2 corner = kQuadCorners[vertexId % 6u];

    float mode = w.cameraPosAndMode.w;
    float intensity = clamp(w.cameraRightAndPower.w, 0.0, 1.0);
    float t = env.fogParams.w;
    float windSpeed = env.waterParams1.x;
    float2 windDir = env.windVecAndPad.xy;
    float wLen = length(windDir);
    float2 windXZ = (wLen > 1e-4 ? (windDir / wLen) : float2(0.7, 0.4)) * max(windSpeed, 1.0);

    float3 seed = endurePrecipHash3(instanceId);

    // Per-mode fall velocity & quad dimensions (metres).
    float fallSpeed = 14.0;
    float widthM = 0.045;
    float heightM = 0.72;
    if (mode > 1.5 && mode < 2.5) {
        // Snow
        fallSpeed = 2.1 + seed.y * 1.1;
        widthM = 0.14 + seed.z * 0.10;
        heightM = widthM;
    } else if (mode >= 2.5 && mode < 3.5) {
        // Sleet
        fallSpeed = 9.5 + seed.y * 2.5;
        widthM = 0.07;
        heightM = 0.36;
    } else if (mode >= 3.5 && mode < 4.5) {
        // Hail
        fallSpeed = 18.0 + seed.y * 4.0;
        widthM = 0.11;
        heightM = 0.16;
    } else if (mode >= 4.5 && mode < 5.5) {
        // Dust
        fallSpeed = 0.4;
        widthM = 0.24 + seed.z * 0.22;
        heightM = widthM;
    } else if (mode >= 5.5) {
        // Smoke
        fallSpeed = -0.7;
        widthM = 0.45 + seed.z * 0.40;
        heightM = widthM;
    }

    // 96 x 54 x 96 m camera-centered wrap box.
    const float3 boxSize = float3(96.0, 54.0, 96.0);
    float3 drift = float3(windXZ.x * (mode >= 4.5 ? 0.85 : 0.35),
                          -fallSpeed,
                          windXZ.y * (mode >= 4.5 ? 0.85 : 0.35));
    float3 wobble = float3(sin(t * 1.7 + seed.x * 19.0), 0.0, cos(t * 1.5 + seed.z * 23.0))
        * (mode > 1.5 && mode < 2.5 ? 0.8 : 0.12);

    float3 rel = fract(seed + (drift * t - w.cameraPosAndMode.xyz) / boxSize) * boxSize - boxSize * 0.5 + wobble;

    // Edge fade near wrap-box perimeter + center thinning near camera eye to avoid screen popping.
    float3 edgeN = abs(rel) / (boxSize * 0.5);
    float edgeFade = 1.0 - smoothstep(0.72, 1.0, max(edgeN.x, max(edgeN.y, edgeN.z)));
    float distM = length(rel);
    float centerThin = smoothstep(2.5, 9.0, distM);

    // Density gating by instance index so lower intensity draws proportionally fewer particles.
    float activeFrac = float(instanceId) / 3600.0;
    float visible = step(activeFrac, intensity);

    float3 rightV = normalize(w.cameraRightAndPower.xyz);
    float3 upV = normalize(w.cameraUpAndScale.xyz);
    // Tilt streaks along wind velocity for rain/sleet.
    if (mode < 1.5 || (mode >= 2.5 && mode < 3.5)) {
        float3 streakAxis = normalize(float3(-drift.x * 0.12, 1.0, -drift.z * 0.12));
        upV = normalize(mix(upV, streakAxis, 0.75));
    }

    float3 pos = rel + rightV * (corner.x * widthM) + upV * (corner.y * heightM);

    EndurePrecipVertexOut out;
    out.position = w.viewProj * float4(pos, 1.0);
    out.quadUv = corner + 0.5;
    out.alpha = visible * edgeFade * centerThin * clamp(0.35 + 0.65 * intensity, 0.0, 1.0);
    out.mode = mode;
    return out;
}

fragment float4 endurePrecipFragment(EndurePrecipVertexOut in [[stage_in]],
                                     constant EndureEnvironmentUniforms& env [[buffer(0)]]) {
    if (in.alpha < 0.01) {
        discard_fragment();
    }
    float2 c = in.quadUv - 0.5;
    float uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    float lightning = env.fxParams.z;

    float shapeAlpha = 0.0;
    float3 col = float3(0.86, 0.91, 0.98);

    if (in.mode < 1.5) {
        // Rain streak
        float dx = abs(c.x) * 2.0;
        float dy = abs(c.y) * 2.0;
        shapeAlpha = (1.0 - smoothstep(0.25, 1.0, dx)) * (1.0 - smoothstep(0.15, 1.0, dy)) * 0.68;
        col = mix(float3(0.76, 0.84, 0.94), float3(0.45, 0.54, 0.68), uNight);
    } else if (in.mode < 2.5) {
        // Snowflake soft disc
        float r = length(c) * 2.0;
        shapeAlpha = (1.0 - smoothstep(0.15, 1.0, r)) * 0.90;
        col = mix(float3(0.95, 0.97, 1.0), float3(0.55, 0.64, 0.78), uNight);
    } else if (in.mode < 3.5) {
        // Sleet
        float r = length(float2(c.x * 2.8, c.y * 1.4));
        shapeAlpha = (1.0 - smoothstep(0.2, 0.95, r)) * 0.78;
        col = mix(float3(0.84, 0.90, 0.96), float3(0.48, 0.56, 0.70), uNight);
    } else if (in.mode < 4.5) {
        // Hail stone
        float r = length(c) * 2.0;
        shapeAlpha = (1.0 - smoothstep(0.45, 1.0, r)) * 0.95;
        col = mix(float3(0.92, 0.96, 1.0), float3(0.58, 0.66, 0.78), uNight);
    } else if (in.mode < 5.5) {
        // Dust
        float r = length(c) * 2.0;
        shapeAlpha = (1.0 - smoothstep(0.0, 1.0, r)) * 0.42;
        col = mix(float3(0.78, 0.66, 0.48), float3(0.32, 0.27, 0.22), uNight);
    } else {
        // Smoke
        float r = length(c) * 2.0;
        shapeAlpha = (1.0 - smoothstep(0.0, 1.0, r)) * 0.36;
        col = mix(float3(0.46, 0.44, 0.42), float3(0.18, 0.19, 0.22), uNight);
    }

    col += float3(0.65, 0.78, 1.0) * lightning * 0.55;
    float finalA = shapeAlpha * in.alpha;
    if (finalA < 0.005) {
        discard_fragment();
    }
    return float4(col, finalA);
}

// MARK: - 2. 4-Octave FBM Cloud Strata Dome + Henyey-Greenstein Silver Lining

struct EndureCloudsVertexOut {
    float4 position [[position]];
    float3 skyDir;
};

static inline float endureCloudHash(float2 p) {
    float3 p3 = fract(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

static inline float endureCloudNoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = endureCloudHash(i);
    float b = endureCloudHash(i + float2(1.0, 0.0));
    float c = endureCloudHash(i + float2(0.0, 1.0));
    float d = endureCloudHash(i + float2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

static inline float endureCloudFBM4(float2 p) {
    float v = 0.0;
    float a = 0.5;
    float2x2 rot = float2x2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; i++) {
        v += a * endureCloudNoise(p);
        p = rot * p * 2.04 + float2(17.1, 31.7);
        a *= 0.5;
    }
    return v;
}

vertex EndureCloudsVertexOut endureCloudsVertex(uint vertexId [[vertex_id]],
                                                constant EndureWeatherUniforms& w [[buffer(0)]]) {
    // Sky-dome hemisphere mesh generated procedurally (24x10 grid = 1440 vertices) or fullscreen dome quad.
    const float2 kTri[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    float2 ndc = kTri[vertexId % 3u];
    EndureCloudsVertexOut out;
    out.position = float4(ndc, 0.9999, 1.0);
    // Reconstruct approximate upper-hemisphere direction from NDC + camera basis.
    float3 rightV = normalize(w.cameraRightAndPower.xyz);
    float3 upV = normalize(w.cameraUpAndScale.xyz);
    float3 fwdV = normalize(cross(upV, rightV));
    out.skyDir = normalize(fwdV + rightV * (ndc.x * 1.15) + upV * (ndc.y * 0.85));
    return out;
}

fragment float4 endureCloudsFragment(EndureCloudsVertexOut in [[stage_in]],
                                     constant EndureEnvironmentUniforms& env [[buffer(0)]]) {
    float cloudCover = clamp(env.waterParams1.w, 0.0, 1.0);
    if (cloudCover < 0.02) {
        discard_fragment();
    }

    float3 dir = normalize(in.skyDir);
    if (dir.y < 0.015) {
        discard_fragment();
    }

    float t = env.fogParams.w;
    float uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    float uDusk = clamp(env.sunColorAndDusk.w, 0.0, 1.0);
    float rain = clamp(env.waterParams1.z, 0.0, 1.0);
    float lightning = env.fxParams.z;
    float3 sDir = normalize(env.sunDirAndNight.xyz);

    // Project view ray onto a curved cloud stratum plane.
    float2 windDir = env.windVecAndPad.xy;
    float2 cloudUV = (dir.xz / (dir.y + 0.18)) * 1.45 + windDir * (t * 0.012);
    float fbm = endureCloudFBM4(cloudUV);
    float detail = endureCloudNoise(cloudUV * 4.2 - windDir * (t * 0.025));

    float coverageThreshold = mix(0.76, 0.22, cloudCover);
    float density = smoothstep(coverageThreshold, coverageThreshold + 0.34, fbm * 0.82 + detail * 0.18);
    float horizonFade = smoothstep(0.015, 0.24, dir.y);
    float alpha = density * horizonFade * clamp(cloudCover * 1.15, 0.0, 0.92);
    if (alpha < 0.01) {
        discard_fragment();
    }

    // Henyey-Greenstein silver lining around sun direction.
    float cosTheta = clamp(dot(dir, sDir), -1.0, 1.0);
    float g = 0.72;
    float hg = (1.0 - g * g) / (4.0 * 3.14159265 * pow(max(1.0 + g * g - 2.0 * g * cosTheta, 0.01), 1.5));
    float silver = clamp(hg * 0.35, 0.0, 1.2) * (1.0 - density * 0.55) * (1.0 - uNight);

    // Base day/dusk/night cloud color + storm darkening.
    float stormDark = mix(1.0, 0.42, clamp(rain * 0.85 + max(cloudCover - 0.65, 0.0) * 1.1, 0.0, 1.0));
    float3 dayBright = mix(float3(0.95, 0.97, 1.0), float3(1.0, 0.68, 0.44), uDusk * 0.85);
    float3 dayShadow = mix(float3(0.56, 0.64, 0.76), float3(0.42, 0.32, 0.40), uDusk * 0.8);
    float3 cloudCol = mix(dayShadow, dayBright, clamp(0.35 + 0.65 * (1.0 - density) + 0.25 * max(sDir.y, 0.0), 0.0, 1.0));
    cloudCol *= stormDark;

    float3 nightCloud = float3(0.08, 0.11, 0.18) * mix(1.0, 0.65, rain);
    cloudCol = mix(cloudCol, nightCloud, uNight);

    // Add silver lining + lightning flash inside thunderheads.
    cloudCol += mix(float3(1.0, 0.96, 0.88), float3(1.0, 0.64, 0.32), uDusk) * silver;
    cloudCol += float3(0.75, 0.88, 1.0) * lightning * (0.45 + 0.55 * density);

    return float4(cloudCol, alpha);
}

// MARK: - 3. Additive Branching Lightning Bolt Line Segments

struct EndureLightningVertexIn {
    float3 pos       [[attribute(0)]];
    float  intensity [[attribute(1)]];
};

struct EndureLightningVertexOut {
    float4 position [[position]];
    float  intensity;
};

vertex EndureLightningVertexOut endureLightningVertex(EndureLightningVertexIn in [[stage_in]],
                                                      constant EndureWeatherUniforms& w [[buffer(1)]]) {
    EndureLightningVertexOut out;
    out.position = w.viewProj * float4(in.pos, 1.0);
    out.intensity = in.intensity * max(w.cameraUpAndScale.w, 0.0);
    return out;
}

fragment float4 endureLightningFragment(EndureLightningVertexOut in [[stage_in]],
                                        constant EndureEnvironmentUniforms& env [[buffer(0)]]) {
    float flash = clamp(in.intensity * max(env.fxParams.z, 0.25), 0.0, 2.0);
    if (flash < 0.01) {
        discard_fragment();
    }
    float3 boltColor = mix(float3(0.68, 0.82, 1.0), float3(1.0, 0.98, 1.0), clamp(flash, 0.0, 1.0));
    return float4(boltColor * (1.4 * flash), clamp(flash, 0.0, 1.0));
}
