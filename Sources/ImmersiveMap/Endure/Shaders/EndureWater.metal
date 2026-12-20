// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

#include "EndureUniforms.h"

struct EndureWaterVertexIn {
    float3 pos        [[attribute(0)]];
    float3 normal     [[attribute(1)]];
    float3 color      [[attribute(2)]];
    float  materialId [[attribute(3)]];
};

struct EndureWaterVertexOut {
    float4 position [[position]];
    float3 localPos;
    float3 worldPos;
    float3 worldMeters;
    float3 baseNormal;
    float3 baseColor;
    float  materialId;
    float  camDistM;
};

static inline float2 endureWaterHash2(float2 p) {
    p = float2(dot(p, float2(127.1, 311.7)), dot(p, float2(269.5, 183.3)));
    return fract(sin(p) * 43758.5453);
}

static inline float endureWaterNoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = endureWaterHash2(i).x;
    float b = endureWaterHash2(i + float2(1.0, 0.0)).x;
    float c = endureWaterHash2(i + float2(0.0, 1.0)).x;
    float d = endureWaterHash2(i + float2(1.0, 1.0)).x;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

static inline float endureIceCrackEdge(float2 p) {
    float2 n = floor(p);
    float2 f = fract(p);
    float md1 = 8.0;
    float md2 = 8.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 g = float2(float(i), float(j));
            float2 o = endureWaterHash2(n + g);
            float2 r = g + o - f;
            float d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    return sqrt(md2) - sqrt(md1);
}

static inline float endureVoronoiCaustic(float2 p, float t) {
    float2 n = floor(p);
    float2 f = fract(p);
    float md1 = 8.0;
    float md2 = 8.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 g = float2(float(i), float(j));
            float2 o = endureWaterHash2(n + g);
            o = 0.5 + 0.42 * sin(t * 1.45 + 6.2831853 * o);
            float2 r = g + o - f;
            float d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    float edge = sqrt(md2) - sqrt(md1);
    return pow(clamp(1.0 - edge * 2.6, 0.0, 1.0), 3.0);
}

/// Analytic wave gradient for a single Gerstner-like wave train.
static inline float3 endureWaveCascade(float2 xz, float2 dir, float freq, float speed, float amp, float t) {
    float phase = dot(xz, dir) * freq + t * speed;
    float s = sin(phase);
    float c = cos(phase);
    float gx = dir.x * freq * amp * c;
    float gz = dir.y * freq * amp * c;
    return float3(gx, gz, s * amp);
}

vertex EndureWaterVertexOut endureWaterVertex(EndureWaterVertexIn in [[stage_in]],
                                              constant EndureTileTransformUniforms& tile [[buffer(1)]],
                                              constant Camera& camera [[buffer(2)]],
                                              constant EndureWaterReliefUniforms& relief [[buffer(3)]],
                                              texture2d<float> reliefHeights [[texture(0)]],
                                              sampler reliefSampler [[sampler(0)]]) {
    float4 wp = tile.modelToWorld * float4(in.pos, 1.0);
    float liftWorldZ = 0.0;
    if (relief.frame.z > 0.0001 && relief.frame.x > 0.0) {
        float tileSizeM = max(relief.subrect.w, 1.0);
        float2 tileUV = saturate(float2(in.pos.x / tileSizeM, 1.0 - in.pos.z / tileSizeM));
        float2 texUV = relief.subrect.xy + tileUV * relief.subrect.z;
        float rawM = reliefHeights.sample(reliefSampler, texUV, level(0.0)).r;
        int wMat = int(in.materialId + 0.5);
        bool isWaterOrPoolTrim = (wMat == 16 || wMat == 17 || wMat == 39 || wMat == 40 || wMat == 41 || wMat == 43 || wMat == 44);
        bool isOcean = (wMat == 40 || wMat == 41);
        float groundM = isOcean ? max(rawM, 0.0) : rawM;
        float clearanceM = isWaterOrPoolTrim ? (isOcean ? 0.58 : 0.30) : 0.04;
        float tileU = relief.frame.w > 0.0 ? relief.frame.w : tile.modelToWorld[0].x;
        liftWorldZ = (groundM - relief.frame.y) * relief.frame.z * relief.frame.x + clearanceM * tileU;
        wp.z += liftWorldZ;
    }

    EndureWaterVertexOut out;
    out.position = camera.matrix * wp;
    out.localPos = float3(in.pos.x, in.pos.y + liftWorldZ * tile.cameraLocalPos.w, in.pos.z);
    out.worldPos = wp.xyz;
    out.worldMeters = in.pos + tile.tileWorldOffset.xyz;
    out.baseNormal = normalize(in.normal);
    out.baseColor = in.color;
    out.materialId = in.materialId;
    out.camDistM = length(wp.xyz - camera.eye) * tile.cameraLocalPos.w;
    return out;
}

fragment float4 endureWaterFragment(EndureWaterVertexOut in [[stage_in]],
                                    constant EndureEnvironmentUniforms& env [[buffer(0)]],
                                    constant EndureTileTransformUniforms& tile [[buffer(1)]],
                                    constant Shadow& shadow [[buffer(2)]],
                                    constant GroundFog& groundFog [[buffer(kGroundFogBufferIndex)]],
                                    depth2d_array<float> shadowMap [[texture(0)]]) {
    // Outer distance feather 540..860m so water tiles blend smoothly into the map ocean/ground.
    float feather = 1.0 - smoothstep(540.0, 860.0, in.camDistM);
    if (feather < 0.005) {
        discard_fragment();
    }

    float uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    float3 sDir = normalize(env.sunDirAndNight.xyz);

    int wMat = int(in.materialId + 0.5);
    bool isPool = (wMat == 17);
    bool isRiver = (wMat == 39);
    bool isOcean = (wMat == 40 || wMat == 41);
    bool isDynamic = (wMat == 41);
    bool isWater = (wMat == 16 || isPool || isRiver || isOcean);

    // Non-water matte surfaces: PoolCoping (43), PoolTile (44), Grass (8), Park (9),
    // Scrub (12), Sidewalk (18), Kerb (19), MarkingWhite (21), MarkingYellow (22),
    // Garden (45), Flowerbed (46), Plaza (47), Playground (48).
    // Matches `endure-water.wgsl:180-272` in linear space (vertex `baseColor` is linear RGB)
    // followed by `endureLinearToSRGB` and fog.
    if (!isWater) {
        float3 n = normalize(in.baseNormal);
        float3 albedo = in.baseColor;
        float ndotl = max(dot(n, sDir), 0.0);
        float hemi = 0.55 + 0.45 * n.y;
        float snowDepthMat = clamp(env.fogParams.y, 0.0, 1.0);
        float wetnessMat = clamp(env.fogParams.z, 0.0, 1.0);
        float lightningFlash = max(env.fxParams.z, 0.0);

        float shadowFactor = sampleShadowFactor(shadow, shadowMap, in.worldPos, float3(0.0, 0.0, 1.0));
        float3 shadowTint = shadowColorMultiplier(shadow, shadowFactor);
        float3 dayShadowMod = mix(float3(1.0), shadowTint, 1.0 - uNight);

        float3 ambient = env.ambientColorAndHour.rgb * hemi;
        float3 direct = env.sunColorAndDusk.rgb * ndotl * mix(shadowFactor, 1.0, uNight);
        float3 flash = float3(0.82, 0.88, 1.0) * lightningFlash * (0.35 + 0.65 * max(n.y, 0.0));
        float3 litLinear = float3(0.0);

        if (wMat == 43 || wMat == 44) {
            // PoolCoping (43) & PoolTile (44): unchanged architectural pool trim shading.
            float upMask = smoothstep(0.45, 0.85, n.y);
            float snowFactor = (wMat == 43) ? clamp(snowDepthMat * upMask * 0.90, 0.0, 0.85) : 0.0;
            albedo = mix(albedo, float3(0.92, 0.95, 0.98), snowFactor);
            albedo *= (1.0 - 0.14 * wetnessMat * (1.0 - snowFactor));

            float3 dayLit = albedo * (ambient + direct + flash) * dayShadowMod;
            float3 nightFill = mix(float3(0.48, 0.55, 0.68), float3(0.76, 0.82, 0.92), hemi * 0.65 + ndotl * 0.35);
            float3 nightLight = max(ambient + direct, nightFill * 0.65) + flash;
            float3 nightAlbedo = mix(albedo * float3(0.28, 0.33, 0.44), float3(0.08, 0.11, 0.17), 0.20);
            float3 nightLit = nightAlbedo * nightLight;
            litLinear = mix(dayLit, nightLit, uNight);
        } else if (wMat == 21 || wMat == 22) {
            // Crisp road paint markings: MarkingWhite (21) & MarkingYellow (22).
            // Dimmed (not removed) at night so markings read clearly against dark asphalt without bloom.
            albedo *= (1.0 - 0.08 * wetnessMat);
            float3 dayLit = albedo * (ambient + direct + flash) * dayShadowMod;
            float3 nightTintSrgb = (wMat == 21) ? float3(0.46, 0.48, 0.54) : float3(0.50, 0.46, 0.34);
            float3 nightLit = albedo * endureSRGBToLinear(nightTintSrgb) + albedo * flash;
            litLinear = mix(dayLit, nightLit, uNight);
        } else if (wMat == 18 || wMat == 19) {
            // Sidewalk (18) & 15cm Kerb (19): warm stone by day, distinct readable slate-stone at night.
            float upMask = smoothstep(0.45, 0.85, n.y);
            float snowFactor = clamp(snowDepthMat * upMask * 0.75, 0.0, 0.70);
            albedo = mix(albedo, float3(0.92, 0.95, 0.98), snowFactor);
            albedo *= (1.0 - 0.14 * wetnessMat * (1.0 - snowFactor));
            float3 dayLit = albedo * (ambient + direct + flash) * dayShadowMod;
            float kerbLift = (wMat == 19) ? 1.12 : 1.0;
            float3 nightLit = albedo * endureSRGBToLinear(float3(0.24, 0.26, 0.30)) * kerbLift * (0.88 + 0.12 * max(n.y, 0.0)) + albedo * flash;
            litLinear = mix(dayLit, nightLit, uNight);
        } else {
            // Ground-detail landcover fills: Grass (8), Park (9), Scrub (12),
            // Garden (45), Flowerbed (46), Plaza (47), Playground (48).
            float upMask = smoothstep(0.45, 0.85, n.y);
            float snowFactor = clamp(snowDepthMat * upMask * 0.85, 0.0, 0.80);
            float3 dayAlbedo = mix(albedo, float3(0.92, 0.95, 0.98), snowFactor)
                * (1.0 - 0.12 * wetnessMat * (1.0 - snowFactor));
            float3 dayLit = dayAlbedo * (ambient + direct + flash) * dayShadowMod;

            float3 nightTargetSrgb = float3(42.0, 45.0, 53.0) / 255.0; // Plaza (47) #2a2d35 default
            if (wMat == 8) {
                nightTargetSrgb = float3(31.0, 58.0, 42.0) / 255.0; // Grass #1f3a2a
            } else if (wMat == 9) {
                nightTargetSrgb = float3(28.0, 52.0, 38.0) / 255.0; // Park #1c3426
            } else if (wMat == 12) {
                nightTargetSrgb = float3(33.0, 51.0, 37.0) / 255.0; // Scrub #213325
            } else if (wMat == 45) {
                nightTargetSrgb = float3(34.0, 66.0, 45.0) / 255.0; // Garden #22422d
            } else if (wMat == 46) {
                nightTargetSrgb = float3(60.0, 43.0, 44.0) / 255.0; // Flowerbed #3c2b2c
            } else if (wMat == 47) {
                nightTargetSrgb = float3(42.0, 45.0, 53.0) / 255.0; // Plaza #2a2d35
            } else if (wMat == 48) {
                nightTargetSrgb = float3(0.22, 0.19, 0.16); // Playground warm muted tan/slate
            }
            float3 nightLinear = endureSRGBToLinear(nightTargetSrgb) * (0.92 + 0.08 * hemi);
            nightLinear = mix(nightLinear, endureSRGBToLinear(float3(0.24, 0.29, 0.38)), snowFactor * 0.65);
            float3 nightLit = nightLinear + dayAlbedo * flash;
            litLinear = mix(dayLit, nightLit, uNight);
        }

        float3 outRGB = endureLinearToSRGB(litLinear);
        outRGB = endureApplyDistanceFog(outRGB, in.camDistM, env);
        outRGB = float3(applyGroundFog(half3(outRGB), in.worldPos, groundFog));
        return float4(outRGB, feather);
    }

    float t = env.fogParams.w;
    float uDusk = clamp(env.sunColorAndDusk.w, 0.0, 1.0);
    float3 vL = normalize(tile.cameraLocalPos.xyz - in.localPos);

    float iceCover = env.waterParams0.x;
    float riverIce = env.waterParams0.y;
    float seaIce = env.waterParams0.z;
    float iceThickCm = max(env.waterParams0.w, 1.0);

    float windSpeed = env.waterParams1.x;
    float swellHeight = env.waterParams1.y;
    float rainIntensity = clamp(env.waterParams1.z, 0.0, 1.0);
    float snowDepth = env.fogParams.y;
    float causticScale = env.windVecAndPad.z > 0.001 ? env.windVecAndPad.z : 1.0;

    float2 windRaw = env.windVecAndPad.xy;
    float windLen = length(windRaw);
    float2 windVec = windLen > 1e-4 ? (windRaw / windLen) : float2(0.7071, -0.7071);
    float2 windPerp = float2(-windVec.y, windVec.x);

    float2 worldXZ = in.worldMeters.xz;

    // Seasonal ice coverage mask per water regime.
    float bodyIceFrac = isPool ? 0.0 : (isRiver ? riverIce : (isOcean ? seaIce : iceCover));
    float iceMask = 0.0;
    if (bodyIceFrac > 0.01) {
        if (isOcean) {
            float floeF = endureWaterNoise(worldXZ * 0.018) * 0.6 + endureWaterNoise(worldXZ * 0.055) * 0.4;
            float floeSeam = smoothstep(0.02, 0.14, endureIceCrackEdge(worldXZ * 0.032));
            float thresh = 1.0 - bodyIceFrac;
            iceMask = smoothstep(thresh - 0.12, thresh + 0.12, floeF * (0.45 + 0.55 * floeSeam));
        } else if (isRiver) {
            float rN = endureWaterNoise(worldXZ * float2(0.028, 0.075)) * 0.65 + endureWaterNoise(worldXZ * 0.09) * 0.35;
            float thresh = 1.0 - bodyIceFrac;
            iceMask = smoothstep(thresh - 0.14, thresh + 0.14, rN);
        } else {
            float lN = endureWaterNoise(worldXZ * 0.022) * 0.65 + endureWaterNoise(worldXZ * 0.07) * 0.35;
            float thresh = 1.0 - bodyIceFrac;
            iceMask = smoothstep(thresh - 0.15, thresh + 0.15, lN);
        }
    }

    float3 nL = isDynamic ? normalize(in.baseNormal) : float3(0.0, 1.0, 0.0);
    float foamMask = 0.0;
    float crestHeight = 0.0;

    if (isPool) {
        float2 p1 = worldXZ * 1.6 + float2(t * 0.45, -t * 0.32);
        float2 p2 = worldXZ * 2.9 + float2(-t * 0.38, t * 0.52);
        float gx = cos(p1.x + sin(p1.y * 0.8)) * 0.018 + sin(p2.y - p2.x * 0.7) * 0.014;
        float gz = sin(p1.y + cos(p1.x * 0.9)) * 0.018 + cos(p2.x + p2.y * 0.6) * 0.014;
        nL = normalize(float3(-gx, 1.0, -gz));
    } else if (isRiver) {
        // Dual-phase flow map distortion along wind/channel vector.
        float flowSpeed = 0.65 + 0.05 * windSpeed;
        float ph0 = fract(t * 0.22);
        float ph1 = fract(t * 0.22 + 0.5);
        float blend = abs(2.0 * ph0 - 1.0);
        float2 p0 = worldXZ * 0.45 - windVec * (ph0 * flowSpeed * 6.0);
        float2 p1 = worldXZ * 0.45 - windVec * (ph1 * flowSpeed * 6.0) + float2(3.7, 7.1);
        float n0x = endureWaterNoise(p0 + float2(0.15, 0.0)) - endureWaterNoise(p0 - float2(0.15, 0.0));
        float n0z = endureWaterNoise(p0 + float2(0.0, 0.15)) - endureWaterNoise(p0 - float2(0.0, 0.15));
        float n1x = endureWaterNoise(p1 + float2(0.15, 0.0)) - endureWaterNoise(p1 - float2(0.15, 0.0));
        float n1z = endureWaterNoise(p1 + float2(0.0, 0.15)) - endureWaterNoise(p1 - float2(0.0, 0.15));
        float gx = mix(n0x, n1x, blend) * 0.55;
        float gz = mix(n0z, n1z, blend) * 0.55;
        nL = normalize(float3(-gx, 1.0, -gz));
    } else if (isOcean) {
        // 3-cascade spectral wave synthesis + crest SSS + whitecaps.
        float swellBoost = clamp(0.65 + swellHeight * 0.55, 0.55, 2.2);
        float3 c0 = endureWaveCascade(worldXZ, windVec, 0.11, 1.15, 0.22 * swellBoost, t);
        float3 c1 = endureWaveCascade(worldXZ, normalize(windVec * 0.8 + windPerp * 0.6), 0.29, 1.85, 0.11 * swellBoost, t);
        float3 c2 = endureWaveCascade(worldXZ, normalize(windVec * 0.6 - windPerp * 0.8), 0.72, 2.90, 0.045 * swellBoost, t);
        float gx = c0.x + c1.x + c2.x;
        float gz = c0.y + c1.y + c2.y;
        crestHeight = max(c0.z + c1.z + c2.z, 0.0);
        float3 waveN = normalize(float3(-gx, 1.0, -gz));
        nL = isDynamic ? normalize(mix(nL, waveN, 0.45)) : waveN;
        float slope = length(float2(gx, gz));
        float windFactor = clamp((windSpeed - 4.0) / 10.0, 0.0, 1.0);
        foamMask = smoothstep(0.42 - 0.16 * windFactor, 0.85, slope + crestHeight * 0.65) * (0.28 + 0.72 * windFactor);
    } else {
        // Lake: wind-modulated dual ripples.
        float lakeAmp = clamp(0.24 + windSpeed * 0.035, 0.22, 0.65);
        float3 c0 = endureWaveCascade(worldXZ, windVec, 0.42, 1.4, 0.045 * lakeAmp, t);
        float3 c1 = endureWaveCascade(worldXZ, windPerp, 0.95, 2.1, 0.025 * lakeAmp, t);
        nL = normalize(float3(-(c0.x + c1.x), 1.0, -(c0.y + c1.y)));
    }

    // Raindrop concentric ripples on open water.
    if (rainIntensity > 0.05 && iceMask < 0.8) {
        float2 rc = worldXZ * 2.4;
        float2 cell = floor(rc);
        float2 fracC = fract(rc) - 0.5;
        float rPhase = fract(t * 1.9 + endureWaterHash2(cell).x);
        float rDist = length(fracC);
        float ring = sin((rDist - rPhase * 0.48) * 38.0) * exp(-rDist * 8.0) * (1.0 - rPhase);
        nL = normalize(nL + float3(fracC.x, 0.0, fracC.y) * ring * rainIntensity * 0.22);
    }

    if (iceMask > 0.01) {
        float mf = (endureWaterNoise(worldXZ * 0.65) - 0.5) * 0.045;
        nL = normalize(mix(nL, normalize(float3(-mf, 1.0, mf * 0.8)), iceMask * 0.94));
    }

    // Physical sky reflection + Fresnel.
    float3 rL = reflect(-vL, nL);
    rL.y = max(rL.y, 0.02);
    float3 skyRefl = evalPhysicalSky(rL, sDir, uNight, uDusk);
    float ndotv = max(dot(nL, vL), 0.0);
    float fresnel = 0.02 + 0.98 * pow(1.0 - ndotv, 5.0);
    float sunVis = smoothstep(-0.05, 0.08, sDir.y) * (1.0 - uNight);
    float sunset = clamp(max(uDusk, (1.0 - smoothstep(-0.04, 0.28, sDir.y)) * smoothstep(-0.18, 0.02, sDir.y)), 0.0, 1.0);

    float3 refractedCol;
    float3 extraEmissive = float3(0.0);

    if (isPool) {
        // Snell-refracted 25cm ceramic tile grid + dual Voronoi caustics + underwater night lamp glow.
        float3 refrDir = refract(-vL, nL, 0.75);
        float depthM = 1.6;
        float2 floorXZ = worldXZ + refrDir.xz * (depthM / max(-refrDir.y, 0.25));
        float2 tileUV = floorXZ / 0.25;
        float2 fTile = fract(tileUV);
        float2 tileId = floor(tileUV);
        float grout = smoothstep(0.0, 0.075, min(min(fTile.x, 1.0 - fTile.x), min(fTile.y, 1.0 - fTile.y)));
        float tileVar = (endureWaterHash2(tileId).x - 0.5) * 0.08;
        float3 tileBase = float3(0.20, 0.64, 0.76) + tileVar;
        float3 tileCol = mix(float3(0.82, 0.90, 0.94), tileBase, grout);

        float c1 = endureVoronoiCaustic(floorXZ * 1.15, t);
        float c2 = endureVoronoiCaustic(floorXZ * 1.85 + float2(3.7, -2.1), -t * 0.8);
        float caustics = (c1 * 0.62 + c2 * 0.38) * causticScale;
        float3 absorb = exp(-float3(0.42, 0.08, 0.04) * depthM);

        float dayLit = max(sDir.y, 0.0) * (1.0 - uNight);
        float3 dayFloor = tileCol * (0.48 + 0.52 * dayLit)
            + float3(0.75, 0.96, 1.0) * caustics * (0.35 + 0.65 * dayLit);
        float lampPool = 0.55 + 0.45 * sin(floorXZ.x * 0.7) * cos(floorXZ.y * 0.7);
        float3 nightFloor = tileCol * float3(0.18, 0.46, 0.58) * (0.55 + 0.45 * lampPool)
            + float3(0.28, 0.78, 0.92) * caustics * 0.38 * lampPool;
        refractedCol = mix(dayFloor, nightFloor, uNight) * absorb;
        extraEmissive += nightFloor * absorb * uNight * (1.0 - fresnel) * 0.32;
    } else if (isRiver) {
        float3 riverDeep = float3(0.07, 0.24, 0.26);
        float3 riverShallow = float3(0.14, 0.35, 0.34);
        refractedCol = mix(riverDeep, riverShallow, 0.35) * mix(1.0, 0.22, uNight);
    } else if (isOcean) {
        float3 oceanDeep = float3(0.015, 0.11, 0.22);
        float3 oceanShallow = float3(0.03, 0.28, 0.36);
        float sss = pow(clamp(dot(vL, -sDir + nL * 0.6), 0.0, 1.0), 3.0) * sunVis * (0.65 + crestHeight * 1.5);
        refractedCol = mix(oceanDeep, oceanShallow, 0.32) * mix(1.0, 0.20, uNight)
            + float3(0.04, 0.42, 0.38) * sss * 0.45;
    } else {
        float3 lakeDeep = float3(0.03, 0.16, 0.26);
        refractedCol = lakeDeep * mix(1.0, 0.22, uNight);
    }

    // Specular sun glint + moon shimmer.
    float3 halfV = normalize(sDir + vL);
    float specExp = isPool ? 260.0 : (isOcean ? 140.0 : 210.0);
    float glint = pow(max(dot(nL, halfV), 0.0), specExp) * sunVis * 1.25;
    float3 moonDir = normalize(float3(-sDir.x, max(0.35, abs(sDir.y)), -sDir.z));
    float moonGlint = pow(max(dot(nL, normalize(moonDir + vL)), 0.0), 180.0) * uNight * 0.45;

    float reflWeight = isPool
        ? clamp(0.14 + 0.86 * fresnel, 0.0, 0.94)
        : clamp(0.22 + 0.78 * fresnel, 0.0, 0.96);
    float3 finalCol = mix(refractedCol, skyRefl, reflWeight);
    finalCol = mix(finalCol, float3(0.92, 0.96, 0.99) * mix(1.0, 0.28, uNight), clamp(foamMask, 0.0, 0.85));

    // Seasonal ice: parallax Voronoi depth cracks + trapped bubbles + drifting snow.
    if (iceMask > 0.01) {
        float2 viewShift = vL.xz / max(vL.y, 0.28);
        float thickScale = clamp(iceThickCm / 25.0, 0.25, 1.8);
        float crackAcc = 0.0;
        float wSum = 0.0;
        float layerW = 1.0;
        for (int li = 0; li < 3; li++) {
            float depthF = float(li) * 0.38 * thickScale;
            float2 pUV = (worldXZ - viewShift * depthF) * (0.14 + float(li) * 0.06);
            float edge = endureIceCrackEdge(pUV);
            float crack = 1.0 - smoothstep(0.0, 0.055 + float(li) * 0.018, edge);
            crackAcc += crack * layerW;
            wSum += layerW;
            layerW *= 0.62;
        }
        float cracks = clamp(crackAcc / max(wSum, 0.001), 0.0, 1.0);
        float bubbles = smoothstep(0.68, 0.92, endureWaterNoise(worldXZ * 0.85)) * 0.35;
        float opticalDepth = (0.35 + thickScale * 0.65) * (1.0 - 0.45 * cracks);
        float3 glacialDeep = float3(0.06, 0.20, 0.34) * mix(1.0, 0.22, uNight);
        float3 glacialLight = float3(0.58, 0.80, 0.92) * mix(1.0, 0.28, uNight);
        float3 trans = exp(-opticalDepth * float3(1.15, 0.42, 0.16));
        float3 iceBase = mix(glacialDeep, glacialLight, clamp(trans.g, 0.0, 1.0));
        iceBase += float3(0.72, 0.88, 0.98) * (cracks * 0.58 + bubbles * 0.35) * mix(1.0, 0.26, uNight);

        float iceFres = 0.04 + 0.96 * pow(1.0 - ndotv, 4.5);
        float3 iceCol = mix(iceBase, skyRefl, clamp(0.18 + 0.78 * iceFres, 0.0, 0.92));

        float snowAmt = smoothstep(0.01, 0.14, snowDepth);
        if (snowAmt > 0.01) {
            float drift = endureWaterNoise(worldXZ * 0.06) * 0.65 + endureWaterNoise(worldXZ * 0.22) * 0.35;
            float snowPatch = smoothstep(0.72 - snowAmt * 0.62, 0.88 - snowAmt * 0.45, drift) * snowAmt;
            float sunDiff = clamp(0.55 + 0.45 * max(sDir.y, 0.0), 0.25, 1.0);
            float3 snowCol = mix(float3(0.84, 0.90, 0.96) * sunDiff, float3(0.24, 0.30, 0.42), uNight);
            iceCol = mix(iceCol, snowCol, snowPatch * 0.92);
        }
        float rim = smoothstep(0.02, 0.25, iceMask) * (1.0 - smoothstep(0.25, 0.60, iceMask));
        iceCol += float3(0.65, 0.82, 0.94) * rim * 0.22 * mix(1.0, 0.25, uNight);
        finalCol = mix(finalCol, iceCol, iceMask);
    }

    // Receive engine 2-cascade CSM shadows on water/ice surface.
    float shadowFactor = sampleShadowFactor(shadow, shadowMap, in.worldPos, float3(0.0, 0.0, 1.0));
    float3 shadowTint = shadowColorMultiplier(shadow, shadowFactor);

    float3 outRGB = finalCol * shadowTint
        + skyRefl * fresnel * 0.30
        + mix(float3(1.0, 0.96, 0.86), float3(1.0, 0.65, 0.34), sunset) * glint * shadowFactor
        + float3(0.75, 0.85, 1.0) * moonGlint
        + extraEmissive;

    outRGB = endureApplyDistanceFog(outRGB, in.camDistM, env);
    outRGB = float3(applyGroundFog(half3(outRGB), in.worldPos, groundFog));

    return float4(outRGB, feather);
}
