// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

#include "EndureUniforms.h"

// MARK: - Facade Atlas v2 Constants (1024px, tile 128px, cell 130px, 7 cols, 2 cells/type)

constant float kEndureAtlasSizePx = 1024.0;
constant float kEndureAtlasTilePx = 128.0;
constant float kEndureAtlasCellPx = 130.0;

static inline float4 endureFacadeTileRect(int facadeType, int part) {
    int idx = facadeType * 2 + part;
    int col = idx % 7;
    int row = idx / 7;
    float x0 = float(col) * kEndureAtlasCellPx / kEndureAtlasSizePx;
    float y0 = float(row) * kEndureAtlasCellPx / kEndureAtlasSizePx;
    float x1 = x0 + kEndureAtlasTilePx / kEndureAtlasSizePx;
    float y1 = y0 + kEndureAtlasTilePx / kEndureAtlasSizePx;
    return float4(x0, y0, x1, y1);
}

static inline float endureFacadeBayWidth(int ft) {
    if (ft == 0) return 3.0;
    if (ft == 1) return 2.5;
    if (ft == 2) return 1.5;
    if (ft == 3) return 3.5;
    if (ft == 4) return 6.0;
    if (ft == 5) return 3.0;
    if (ft == 6) return 4.0;
    if (ft == 7) return 5.0;
    if (ft == 8) return 3.0;
    if (ft == 9) return 8.0;
    if (ft == 10) return 1.5;
    if (ft == 11) return 2.0;
    return 3.0;
}

static inline float2 endureFacadeTileSpan(int ft) {
    if (ft == 1) return float2(3.0, 3.0);
    if (ft == 2) return float2(4.0, 4.0);
    if (ft == 6) return float2(3.0, 1.0);
    if (ft == 8) return float2(1.0, 4.0);
    if (ft == 10) return float2(2.0, 4.0);
    return float2(1.0, 1.0);
}

// MARK: - Vertex Input / Output

struct EndureBuildingVertexIn {
    float3 pos        [[attribute(0)]];
    float3 normal     [[attribute(1)]];
    float2 uv         [[attribute(2)]];
    float2 wallUv     [[attribute(3)]];
    float4 seedFacade [[attribute(4)]];
};

struct EndureBuildingVertexOut {
    float4 position [[position]];
    float3 localPos;
    float3 worldPos;
    float3 localNormal;
    float3 worldNormal;
    float2 uv;
    float2 wallUv;
    float4 seedFacade;
    float  camDistM;
};

struct EndureContactVertexOut {
    float4 position [[position]];
    float  ringAlpha;
    float  wallU;
    float  camDistM;
};

// MARK: - Shadow Caster Entry Point (Engine 2-Cascade CSM)

static inline float endureBuildingLiftWorldZ(float3 localPos,
                                             float buildingOrdinal,
                                             constant EndureReliefLiftUniforms& liftUniform,
                                             device const float2* buildingLifts,
                                             texture2d<float> reliefHeights,
                                             sampler reliefSampler,
                                             thread float& outBasementDelta) {
    outBasementDelta = 0.0;
    if (liftUniform.frame.z <= 0.0001 || liftUniform.frame.x <= 0.0) {
        return 0.0;
    }
    bool isBase = localPos.y <= 0.01;
    float liftM;
    if (liftUniform.frame.w >= 0.5) {
        uint count = uint(liftUniform.frame.w + 0.5);
        uint ord = min(uint(max(buildingOrdinal, 0.0) + 0.5), count - 1u);
        float2 lift = buildingLifts[ord];
        liftM = isBase ? lift.y : lift.x;
        outBasementDelta = lift.x - lift.y;
    } else {
        float tileSizeM = max(liftUniform.subrect.w, 1.0);
        float2 tileUV = saturate(float2(localPos.x / tileSizeM, 1.0 - localPos.z / tileSizeM));
        float2 texUV = liftUniform.subrect.xy + tileUV * liftUniform.subrect.z;
        liftM = reliefHeights.sample(reliefSampler, texUV, level(0.0)).r;
    }
    return (liftM - liftUniform.frame.y) * liftUniform.frame.z * liftUniform.frame.x;
}

vertex float4 endureBuildingShadowVertex(EndureBuildingVertexIn in [[stage_in]],
                                         constant ShadowCasterMatrices& casters [[buffer(1)]],
                                         constant EndureTileTransformUniforms& tile [[buffer(2)]],
                                         constant EndureReliefLiftUniforms& liftUniform [[buffer(3)]],
                                         device const float2* buildingLifts [[buffer(4)]],
                                         texture2d<float> reliefHeights [[texture(0)]],
                                         sampler reliefSampler [[sampler(0)]]) {
    float4 worldPos = tile.modelToWorld * float4(in.pos, 1.0);
    float basementDelta = 0.0;
    worldPos.z += endureBuildingLiftWorldZ(in.pos,
                                           in.seedFacade.w,
                                           liftUniform,
                                           buildingLifts,
                                           reliefHeights,
                                           reliefSampler,
                                           basementDelta);
    return casters.lightProjectionView * worldPos;
}

// MARK: - Main Building Vertex & Fragment

vertex EndureBuildingVertexOut endureBuildingVertex(EndureBuildingVertexIn in [[stage_in]],
                                                    constant EndureTileTransformUniforms& tile [[buffer(1)]],
                                                    constant Camera& camera [[buffer(2)]],
                                                    constant EndureReliefLiftUniforms& liftUniform [[buffer(3)]],
                                                    device const float2* buildingLifts [[buffer(4)]],
                                                    texture2d<float> reliefHeights [[texture(0)]],
                                                    sampler reliefSampler [[sampler(0)]]) {
    EndureBuildingVertexOut out;
    float4 wp = tile.modelToWorld * float4(in.pos, 1.0);
    float basementDelta = 0.0;
    float liftWorldZ = endureBuildingLiftWorldZ(in.pos,
                                                in.seedFacade.w,
                                                liftUniform,
                                                buildingLifts,
                                                reliefHeights,
                                                reliefSampler,
                                                basementDelta);
    wp.z += liftWorldZ;

    out.position = camera.matrix * wp;
    out.localPos = float3(in.pos.x, in.pos.y + liftWorldZ * tile.cameraLocalPos.w, in.pos.z);
    out.worldPos = wp.xyz;
    out.localNormal = normalize(in.normal);
    float3x3 rotScale = float3x3(tile.modelToWorld[0].xyz,
                                 tile.modelToWorld[1].xyz,
                                 tile.modelToWorld[2].xyz);
    out.worldNormal = normalize(rotScale * in.normal);
    out.uv = in.uv;
    float2 wallUv = in.wallUv;
    bool isBase = in.pos.y <= 0.01;
    if (liftUniform.frame.z > 0.0001 && liftUniform.frame.w >= 0.5 && isBase && wallUv.x >= -0.5 && wallUv.y <= 0.001) {
        wallUv.y = -basementDelta;
    }
    out.wallUv = wallUv;
    out.seedFacade = in.seedFacade;
    out.camDistM = length(wp.xyz - camera.eye) * tile.cameraLocalPos.w;
    return out;
}

fragment float4 endureBuildingFragment(EndureBuildingVertexOut in [[stage_in]],
                                       constant EndureEnvironmentUniforms& env [[buffer(0)]],
                                       constant EndureTileTransformUniforms& tile [[buffer(1)]],
                                       constant Shadow& shadow [[buffer(2)]],
                                       constant GroundFog& groundFog [[buffer(kGroundFogBufferIndex)]],
                                       texture2d<float> paletteTex [[texture(0)]],
                                       texture2d<float> facadeAtlasTex [[texture(1)]],
                                       depth2d_array<float> shadowMap [[texture(2)]]) {
    if (checkAvatarCutout(in.position, env.avatarCutout)) {
        discard_fragment();
    }

    constexpr sampler palSampler(filter::nearest, mip_filter::none, address::clamp_to_edge);
    constexpr sampler atlasSampler(filter::linear, mip_filter::linear, address::clamp_to_edge);

    float uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    float uDusk = clamp(env.sunColorAndDusk.w, 0.0, 1.0);
    float uHour = env.ambientColorAndHour.w;
    float snowDepth = env.fogParams.y;
    float wetness = clamp(env.fogParams.z, 0.0, 1.0);
    float3 sunDir = normalize(env.sunDirAndNight.xyz);
    float3 nL = normalize(in.localNormal);
    float3 vL = normalize(tile.cameraLocalPos.xyz - in.localPos);

    float seed = in.seedFacade.x;
    int ft = int(in.seedFacade.y + 0.5);
    float floorH = max(in.seedFacade.z, 0.1);
    float2 wallUv = in.wallUv;

    // Continuous derivatives in uniform control flow for mip-seam-free atlas sampling & window parallax.
    float bayW = endureFacadeBayWidth(ft);
    float2 span = endureFacadeTileSpan(ft);
    float2 grid = float2(wallUv.x / (bayW * span.x), wallUv.y / (floorH * span.y));
    float2 dFdxGrid = dfdx(grid);
    float2 dFdyGrid = dfdy(grid);
    float3 dp1 = dfdx(in.localPos);
    float3 dp2 = dfdy(in.localPos);
    float2 du1 = dfdx(wallUv);
    float2 du2 = dfdy(wallUv);

    float3 paletteColor = paletteTex.sample(palSampler, in.uv).rgb;
    // Palette v4 rows 7 (day) / 8 (night) hold REAL colours: OSM colour tags and roofs measured
    // from aerial imagery (endure-character-core palette.rs TAG_RGB / DARK_TAG_RGB).
    bool isTagColour = in.uv.y >= (7.0 / 16.0) && in.uv.y < (9.0 / 16.0);
    bool nonHabitable = (wallUv.x < -0.5 || ft == 7 || ft == 12 || ft == 13);

    float3 albedo = paletteColor;
    float3 emissive = float3(0.0);
    float specBoost = 0.0;

    if (wallUv.x >= -0.5 && !nonHabitable && wallUv.y < 0.0) {
        // Basement band (wall_uv.y < 0.0): exact darkened foundation stone, zero windows.
        float3 stone = paletteColor * 0.72;
        // Real colours keep their hue at night (row 8 is already darkened): no blue-grey wash.
        float3 nightStone = isTagColour ? mix(stone * 0.6, float3(0.14, 0.18, 0.26), 0.10)
                                        : mix(stone * float3(0.36, 0.42, 0.54), float3(0.14, 0.18, 0.26), 0.25);
        albedo = mix(stone, nightStone, uNight);
    } else if (!nonHabitable && wallUv.y >= 0.0) {
        // Habitable facade wall: atlas v2 (ground vs upper cell), 0.18m recessed window parallax.
        float2 local = fract(grid);
        local.y = 1.0 - local.y;

        float floorIdx = floor(wallUv.y / floorH);
        float4 rect = endureFacadeTileRect(ft, floorIdx < 1.0 ? 0 : 1);
        float2 atlasUv = mix(rect.xy, rect.zw, local);
        float2 atlasDFdx = dFdxGrid * (rect.zw - rect.xy);
        float2 atlasDFdy = dFdyGrid * (rect.zw - rect.xy);

        float4 atlasSample = facadeAtlasTex.sample(atlasSampler, atlasUv, gradient2d(atlasDFdx, atlasDFdy));
        bool isGlass = atlasSample.a > 0.5;

        float recess = 1.0;
        if (isGlass) {
            float3 fN = normalize(cross(dp1, dp2));
            if (dot(fN, vL) < 0.0) {
                fN = -fN;
            }
            float3 dp2perp = cross(dp2, fN);
            float3 dp1perp = cross(fN, dp1);
            float3 T = dp2perp * du1.x + dp1perp * du2.x;
            float3 B = dp2perp * du1.y + dp1perp * du2.y;
            float im = rsqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
            T *= im;
            B *= im;
            float3 vts = float3(dot(vL, T), dot(vL, B), max(dot(vL, fN), 0.15));
            float2 shiftM = -vts.xy / vts.z * 0.18;
            float2 shiftL = float2(shiftM.x / (bayW * span.x), -shiftM.y / (floorH * span.y));
            float sideA = facadeAtlasTex.sample(
                atlasSampler,
                mix(rect.xy, rect.zw, fract(local + shiftL)),
                gradient2d(atlasDFdx, atlasDFdy)
            ).a;
            float2 shadowLocal = fract(local + float2(-0.06 / span.x, -0.09 / span.y));
            float shadowA = facadeAtlasTex.sample(
                atlasSampler,
                mix(rect.xy, rect.zw, shadowLocal),
                gradient2d(atlasDFdx, atlasDFdy)
            ).a;
            if (sideA < 0.5) {
                recess = 0.45;
            } else if (shadowA < 0.5) {
                recess = 0.60;
            }
        }

        // Real wall colour (tag rows): recolour the masonry with the building's colour while keeping the
        // facade's light/dark detail; glass untouched. Untagged buildings unchanged.
        float3 lumW = float3(0.2126, 0.7152, 0.0722);
        float facadeLum = dot(atlasSample.rgb, lumW);
        float facadeDetail = mix(1.0, clamp(facadeLum / 0.72, 0.45, 1.35), 0.65);
        float3 tintedMasonry = paletteColor * facadeDetail;
        float3 masonry = (isTagColour && !isGlass) ? tintedMasonry : atlasSample.rgb;
        float3 dayColor = masonry;
        if (isGlass) {
            dayColor = mix(dayColor, float3(0.7, 0.8, 0.95), 0.15);
        }

        // Deterministic per-window hash + late-night thinning (10PM-2AM).
        float h = uHour < 12.0 ? uHour + 24.0 : uHour;
        float litShare = (0.10 + 0.40 * fract(seed * 7.13)) * mix(1.0, 0.3, smoothstep(22.0, 26.0, h));
        float2 windowCell = float2(floor(wallUv.x / bayW), floorIdx);
        bool lit = isGlass && (facadeHash21(windowCell + float2(seed * 100.0, 0.0)) < litShare);

        float3 litColor = mix(float3(1.0, 0.77, 0.42), float3(0.81, 0.89, 1.0), fract(seed * 3.7));
        float3 unlitDark = float3(0.15, 0.17, 0.22);

        float3 nightWall = isTagColour ? mix(masonry * 0.6, float3(0.14, 0.18, 0.26), 0.10)
                                       : mix(masonry * float3(0.36, 0.42, 0.54), float3(0.14, 0.18, 0.26), 0.25);
        float3 nightColor = isGlass ? (lit ? litColor : unlitDark) : nightWall;
        float3 finalColor = mix(dayColor * recess, nightColor, uNight);

        // Base AO near ground contact + subtle vertical height lift.
        float baseAO = mix(0.75, 1.0, clamp(wallUv.y / 3.0, 0.0, 1.0));
        finalColor *= baseAO;

        if (isGlass) {
            float3 rL = reflect(-vL, nL);
            float3 glassSky = evalPhysicalSky(rL, sunDir, uNight, uDusk);
            float ndotv = max(dot(nL, vL), 0.0);
            float gFres = 0.06 + 0.88 * pow(1.0 - ndotv, 4.0);
            float sunSpec = pow(max(dot(nL, normalize(sunDir + vL)), 0.0), 96.0)
                * smoothstep(-0.05, 0.08, sunDir.y) * (1.0 - uNight);
            albedo = mix(finalColor, glassSky, gFres * mix(0.68, 0.28, uNight));
            emissive += glassSky * gFres * 0.16 * (1.0 - uNight * 0.6)
                + env.sunColorAndDusk.rgb * sunSpec * 0.85;
            if (uNight > 0.01 && lit) {
                emissive += litColor * uNight * 0.75;
            }
        } else {
            // Wet wall darkening + slight specular sheen when raining.
            albedo = finalColor * mix(1.0, 0.82, wetness * 0.6);
            specBoost = wetness * 0.25;
        }
    } else {
        // Roofs and non-habitable structures.
        float3 dayRoof = paletteColor * 1.04 + float3(0.02, 0.022, 0.026);
        float3 nightRoof = isTagColour ? mix(paletteColor * 0.6, float3(0.14, 0.18, 0.26), 0.10)
                                       : max(paletteColor * float3(0.42, 0.48, 0.62), float3(0.14, 0.17, 0.24));
        albedo = mix(dayRoof, nightRoof, uNight);

        // Roof wetness darkening + sheen.
        float upFacing = smoothstep(0.35, 0.85, nL.y);
        albedo *= mix(1.0, 0.78, wetness * upFacing);
        specBoost = wetness * upFacing * 0.55;

        // Roof snow accumulation.
        if (snowDepth > 0.01) {
            float roofSnow = smoothstep(0.01, 0.12, snowDepth) * smoothstep(0.35, 0.75, nL.y);
            float3 snowRoof = mix(float3(0.88, 0.92, 0.97), float3(0.26, 0.32, 0.44), uNight);
            albedo = mix(albedo, snowRoof, roofSnow * 0.85);
            specBoost *= (1.0 - roofSnow * 0.8);
        }
    }

    // Directional sun + ambient + engine 2-cascade CSM shadow factor.
    float3 lightDir = sunDir.y > 0.0
        ? sunDir
        : normalize(float3(sunDir.x, 0.05, sunDir.z) + float3(0.0, 0.0, 1e-5));
    float ndotl = max(dot(nL, lightDir), 0.0);
    float shadowFactor = sampleShadowFactor(shadow, shadowMap, in.worldPos, in.worldNormal);
    float3 shadowTint = shadowColorMultiplier(shadow, shadowFactor);

    float hemi = 0.5 + 0.5 * nL.y;
    float3 ambient = env.ambientColorAndHour.rgb * mix(0.78, 1.12, hemi);
    float3 direct = env.sunColorAndDusk.rgb * ndotl * shadowFactor;

    float3 wetSpec = float3(0.0);
    if (specBoost > 0.01) {
        float3 halfV = normalize(lightDir + vL);
        float sTerm = pow(max(dot(nL, halfV), 0.0), 48.0) * specBoost * shadowFactor;
        wetSpec = env.sunColorAndDusk.rgb * sTerm;
    }

    float3 lit = albedo * (ambient + direct) * mix(float3(1.0), shadowTint, 0.55) + wetSpec + emissive;

    // Lightning flash illumination.
    if (env.fxParams.z > 0.001) {
        lit += albedo * float3(0.75, 0.85, 1.0) * env.fxParams.z * (0.25 + 0.5 * hemi);
    }

    // Blue tap highlight (exact seed match).
    float hiSeed = env.fxParams.w;
    if (hiSeed >= 0.0 && abs(seed - hiSeed) < 0.0005) {
        lit = mix(lit, float3(0.30, 0.62, 1.0), 0.45);
    }

    // Endure metric fog + engine ground fog.
    lit = endureApplyDistanceFog(lit, in.camDistM, env);
    lit = float3(applyGroundFog(half3(lit), in.worldPos, groundFog));

    return float4(lit, 1.0);
}

// MARK: - Contact-Shadow AO Rings (wall_uv.x < -1.5, alpha = wall_uv.y)

vertex EndureContactVertexOut endureContactVertex(EndureBuildingVertexIn in [[stage_in]],
                                                  constant EndureTileTransformUniforms& tile [[buffer(1)]],
                                                  constant Camera& camera [[buffer(2)]],
                                                  constant EndureReliefLiftUniforms& liftUniform [[buffer(3)]],
                                                  texture2d<float> reliefHeights [[texture(0)]],
                                                  sampler reliefSampler [[sampler(0)]]) {
    float4 wp = tile.modelToWorld * float4(in.pos, 1.0);
    if (liftUniform.frame.z > 0.0001 && liftUniform.frame.x > 0.0) {
        float tileSizeM = max(liftUniform.subrect.w, 1.0);
        float2 tileUV = saturate(float2(in.pos.x / tileSizeM, 1.0 - in.pos.z / tileSizeM));
        float2 texUV = liftUniform.subrect.xy + tileUV * liftUniform.subrect.z;
        float liftM = reliefHeights.sample(reliefSampler, texUV, level(0.0)).r;
        wp.z += (liftM - liftUniform.frame.y) * liftUniform.frame.z * liftUniform.frame.x;
    }
    EndureContactVertexOut out;
    out.position = camera.matrix * wp;
    out.ringAlpha = in.wallUv.y;
    out.wallU = in.wallUv.x;
    out.camDistM = length(wp.xyz - camera.eye) * tile.cameraLocalPos.w;
    return out;
}

fragment float4 endureContactFragment(EndureContactVertexOut in [[stage_in]],
                                      constant EndureEnvironmentUniforms& env [[buffer(0)]]) {
    if (in.wallU > -1.5) {
        discard_fragment();
    }
    float fogNear = max(env.fogColorAndNear.w, 100.0);
    float fogFar = max(env.fogParams.x, fogNear + 100.0);
    float fade = 1.0 - smoothstep(fogNear * 0.5, fogFar, in.camDistM);
    float a = clamp(in.ringAlpha, 0.0, 1.0) * fade;
    if (a < 0.005) {
        discard_fragment();
    }
    return float4(0.0, 0.0, 0.0, a);
}
