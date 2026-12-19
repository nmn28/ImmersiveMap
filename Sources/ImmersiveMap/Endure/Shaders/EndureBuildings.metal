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
    float wallY = max(wallUv.y, 0.0);
    float floorIdx = floor(wallY / floorH);
    bool isGroundFloor = floorIdx < 1.0;
    float storeyV = fract(wallY / floorH);
    float effectiveSpanY = isGroundFloor ? 1.0 : span.y;
    float3 dp1 = dfdx(in.localPos);
    float3 dp2 = dfdy(in.localPos);
    float2 du1 = dfdx(wallUv);
    float2 du2 = dfdy(wallUv);
    float texelMeters = max(length(du1), length(du2));
    float detailFade = 1.0 - smoothstep(0.16, 0.52, texelMeters);
    float nightGlowFade = 1.0 - smoothstep(0.20, 0.65, texelMeters);
    float hiSeed = env.fxParams.w;

    float3 paletteColor = paletteTex.sample(palSampler, in.uv).rgb;
    // Palette v4 rows 7 (day) / 8 (night) hold REAL colours: OSM colour tags and roofs measured
    // from aerial imagery (endure-character-core palette.rs TAG_RGB / DARK_TAG_RGB).
    bool isTagColour = in.uv.y >= (7.0 / 16.0) && in.uv.y < (9.0 / 16.0);
    bool nonHabitable = (wallUv.x < -0.5 || ft == 7 || ft == 12 || ft == 13);

    float3 albedo = paletteColor;
    float3 emissive = float3(0.0);
    float specBoost = 0.0;

    if (wallUv.x >= -0.5 && !nonHabitable && wallUv.y < 0.0) {
        if (hiSeed < -1.5) {
            return float4(0.22, 0.24, 0.28, 1.0);
        }
        // Basement band (wall_uv.y < 0.0): exact darkened foundation stone, zero windows.
        float3 stone = paletteColor * 0.72;
        // Real colours keep their hue at night (row 8 is already darkened): no blue-grey wash.
        float3 nightStone = isTagColour ? mix(stone * 0.6, float3(0.14, 0.18, 0.26), 0.10)
                                        : mix(stone * float3(0.36, 0.42, 0.54), float3(0.14, 0.18, 0.26), 0.25);
        albedo = mix(stone, nightStone, uNight);
    } else if (!nonHabitable && wallUv.y >= 0.0) {
        // Habitable facade wall: atlas v2 (ground vs upper cell), 0.18m recessed window parallax.
        // On ground floor (floorIdx < 1), sample full-height [0..1] even when span.y > 1.
        float gridU = wallUv.x / (bayW * span.x);
        float gridV = wallY / (floorH * effectiveSpanY);
        float2 local = float2(fract(gridU), isGroundFloor ? (1.0 - storeyV) : (1.0 - fract(gridV)));

        float4 rect = endureFacadeTileRect(ft, isGroundFloor ? 0 : 1);
        float2 atlasUv = mix(rect.xy, rect.zw, local);
        float2 atlasScale = float2(1.0 / (bayW * span.x), -1.0 / (floorH * effectiveSpanY)) * (rect.zw - rect.xy);
        float2 atlasDFdx = du1 * atlasScale;
        float2 atlasDFdy = du2 * atlasScale;

        float4 atlasSample = facadeAtlasTex.sample(atlasSampler, atlasUv, gradient2d(atlasDFdx, atlasDFdy));

        // Curtain-wall opaque floor-slab spandrels & procedural vertical mullions for office (2) & tower (10).
        bool isCurtainWall = (ft == 2 || ft == 10);
        bool isSpandrel = isCurtainWall && (!isGroundFloor) && (storeyV < 0.24 || storeyV > 0.94);
        bool isMullion = false;
        if (!isGroundFloor) {
            if (ft == 10) {
                float mU = fract(local.x * 4.0);
                isMullion = (mU < 0.07 || mU > 0.93);
            } else if (ft == 2) {
                float oU = fract(clamp((local.x * 128.0 - 3.0) / 26.0, 0.0, 4.999));
                isMullion = (oU < 0.08 || oU > 0.92);
            }
        }
        bool isFrame = isSpandrel || isMullion;
        bool isGlass = (atlasSample.a > 0.5) && (!isFrame);

        float recess = 1.0;
        if (isGlass && detailFade > 0.05) {
            float3 fN = normalize(cross(dp1, dp2) + float3(0.0, 0.0, 1e-6));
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
            float2 shiftL = float2(shiftM.x / (bayW * span.x), -shiftM.y / (floorH * effectiveSpanY));
            float sideA = facadeAtlasTex.sample(
                atlasSampler,
                mix(rect.xy, rect.zw, fract(local + shiftL)),
                gradient2d(atlasDFdx, atlasDFdy)
            ).a;
            float2 shadowLocal = fract(local + float2(-0.06 / span.x, -0.09 / effectiveSpanY));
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
            recess = mix(1.0, recess, detailFade);
        }

        // Exact per-pane windowCell aligned to facade_atlas.png (zero split windows).
        float2 tileIdx = floor(float2(gridU, gridV));
        float vUp = 1.0 - local.y;
        float2 windowCell = float2(floor(wallUv.x / bayW), floorIdx);
        float2 cellFrac = float2(fract(wallUv.x / bayW), storeyV);
        if (ft == 2) {
            float colCoord = clamp((local.x * 128.0 - 3.0) / 26.0, 0.0, 4.999);
            float paneCol = floor(colCoord);
            float rowCoord = clamp(vUp * 4.0, 0.0, 3.999);
            float paneRow = isGroundFloor ? 0.0 : floor(rowCoord);
            windowCell = float2(tileIdx.x * 5.0 + paneCol, isGroundFloor ? 0.0 : (tileIdx.y * 4.0 + paneRow));
            cellFrac = float2(fract(colCoord), isGroundFloor ? storeyV : fract(rowCoord));
        } else if (ft == 1) {
            float xPx = local.x * 128.0;
            float paneCol = xPx < 43.0 ? 0.0 : (xPx < 83.0 ? 1.0 : 2.0);
            float fracX = xPx < 43.0 ? (xPx / 43.0) : (xPx < 83.0 ? ((xPx - 43.0) / 40.0) : ((xPx - 83.0) / 45.0));
            float yPx = vUp * 128.0;
            float paneRow = yPx < 42.0 ? 0.0 : (yPx < 82.0 ? 1.0 : 2.0);
            float fracY = yPx < 42.0 ? (yPx / 42.0) : (yPx < 82.0 ? ((yPx - 42.0) / 40.0) : ((yPx - 82.0) / 46.0));
            windowCell = float2(tileIdx.x * 3.0 + paneCol, isGroundFloor ? 0.0 : (tileIdx.y * 3.0 + paneRow));
            cellFrac = float2(fracX, isGroundFloor ? storeyV : fracY);
        } else if (ft == 10) {
            float colCoord = clamp(local.x * 4.0, 0.0, 3.999);
            float paneCol = floor(colCoord);
            float rowCoord = clamp(vUp * 4.0, 0.0, 3.999);
            float paneRow = isGroundFloor ? 0.0 : floor(rowCoord);
            windowCell = float2(tileIdx.x * 4.0 + paneCol, isGroundFloor ? 0.0 : (tileIdx.y * 4.0 + paneRow));
            cellFrac = float2(fract(colCoord), isGroundFloor ? storeyV : fract(rowCoord));
        } else if (ft == 0 || ft == 3 || ft == 5) {
            if (isGroundFloor) {
                windowCell = float2(tileIdx.x, 0.0);
                cellFrac = float2(local.x, storeyV);
            } else {
                windowCell = float2(tileIdx.x * 2.0 + step(0.5, local.x), floorIdx);
                cellFrac = float2(fract(local.x * 2.0), storeyV);
            }
        } else if (ft == 6) {
            float xPx = local.x * 128.0;
            float paneCol = xPx < 43.0 ? 0.0 : (xPx < 85.0 ? 1.0 : 2.0);
            float fracX = xPx < 43.0 ? (xPx / 43.0) : (xPx < 85.0 ? ((xPx - 43.0) / 42.0) : ((xPx - 85.0) / 43.0));
            windowCell = float2(tileIdx.x * 3.0 + paneCol, floorIdx);
            cellFrac = float2(fracX, storeyV);
        }

        // Deterministic per-window hash + late-night thinning (10PM-2AM) + storefront occupancy.
        float h = uHour < 12.0 ? uHour + 24.0 : uHour;
        bool isStorefront = isGroundFloor && (ft == 3);
        float litShare = (0.10 + 0.40 * fract(seed * 7.13)) * mix(1.0, 0.3, smoothstep(22.0, 26.0, h));
        if (isStorefront) {
            litShare = (0.38 + 0.34 * fract(seed * 7.13)) * mix(1.0, 0.25, smoothstep(23.0, 25.5, h));
        }
        float2 winKey = windowCell + float2(seed * 100.0, 0.0);
        bool lit = isGlass && (facadeHash21(winKey) < litShare);

        // Opt-in windowCell / isLit debug overlay when env.fxParams.w < -1.5.
        if (hiSeed < -1.5) {
            bool isBorder = cellFrac.x < 0.04 || cellFrac.y < 0.04;
            float3 dbg = float3(0.32, 0.34, 0.38);
            if (isGlass) {
                dbg = lit ? float3(1.0, 0.0, 1.0) : float3(0.05, 0.12, 0.45);
            }
            if (isBorder) {
                dbg = float3(0.0, 1.0, 1.0);
            }
            return float4(dbg, 1.0);
        }

        // Real wall colour (tag rows): recolour the masonry with the building's colour while keeping the
        // facade's light/dark detail; glass untouched. Untagged buildings unchanged.
        float3 lumW = float3(0.2126, 0.7152, 0.0722);
        float facadeLum = dot(atlasSample.rgb, lumW);
        float facadeDetail = mix(1.0, clamp(facadeLum / 0.72, 0.45, 1.35), 0.65);
        float3 tintedMasonry = paletteColor * facadeDetail;
        float3 masonry = (isTagColour && !isGlass) ? tintedMasonry : atlasSample.rgb;
        if (isFrame) {
            float3 spandrelTone = mix(paletteColor * 0.72, float3(0.18, 0.21, 0.26), 0.35);
            float3 frameTone = isSpandrel ? spandrelTone : spandrelTone * 0.85;
            masonry = mix(masonry, frameTone, detailFade);
        }

        float glassMask = (isGlass ? 1.0 : 0.0) * detailFade;
        float litMask = (lit ? 1.0 : 0.0) * nightGlowFade;

        float3 dayGlassColor = mix(masonry, float3(0.7, 0.8, 0.95), 0.15);
        float3 dayColor = mix(masonry, dayGlassColor, glassMask) * recess;

        // Per-window realistic warm/cool interior glow (sRGB target space matching WGSL output).
        float winTempHash = facadeHash21(winKey + float2(37.17, 19.43));
        float winToneHash = facadeHash21(winKey + float2(73.91, 51.27));
        float winBriHash = facadeHash21(winKey + float2(113.5, 89.1));
        float paneV = 1.0 - storeyV;
        float vertGrad = 0.82 + 0.18 * (1.0 - paneV);
        float warmThresh = isStorefront ? 0.90 : 0.78;
        float3 warmSrgb = mix(float3(0.95, 0.72, 0.38), float3(0.98, 0.80, 0.50), winToneHash);
        float3 coolSrgb = float3(0.76, 0.84, 0.94);
        float winBri = mix(0.62, 0.90, winBriHash);
        float3 litWinSrgb = (winTempHash < warmThresh ? warmSrgb : coolSrgb) * winBri * vertGrad;
        float3 unlitDark = float3(0.08, 0.10, 0.15);

        float3 nightWall = isTagColour ? mix(masonry * 0.6, float3(0.14, 0.18, 0.26), 0.10)
                                       : mix(masonry * float3(0.36, 0.42, 0.54), float3(0.14, 0.18, 0.26), 0.25);
        float3 nightUnlitColor = mix(nightWall, unlitDark, glassMask);
        float3 finalColor = mix(dayColor, nightUnlitColor, uNight);

        // Base AO near ground contact + subtle vertical height lift.
        float baseAO = mix(0.75, 1.0, clamp(wallUv.y / 3.0, 0.0, 1.0));
        finalColor *= baseAO;

        // Smooth glass reflection (day sky never leaks into night; night reflection attenuated to 0.12).
        float3 wallAlbedo = finalColor * mix(1.0, 0.82, wetness * 0.6);
        if (glassMask > 0.001) {
            float3 rL = reflect(-vL, nL);
            float3 dayGlassSky = evalPhysicalSky(rL, sunDir, 0.0, uDusk);
            float3 nightGlassSky = evalPhysicalSky(rL, sunDir, 1.0, 0.0);
            float ndotv = max(dot(nL, vL), 0.0);
            float gFres = 0.06 + 0.88 * pow(1.0 - ndotv, 4.0);
            float sunSpec = pow(max(dot(nL, normalize(sunDir + vL)), 0.0), 96.0)
                * smoothstep(-0.05, 0.08, sunDir.y) * (1.0 - uNight);
            float3 glassAlbedo = mix(finalColor, mix(dayGlassSky, nightGlassSky, uNight), gFres * mix(0.68, 0.12, uNight));
            albedo = mix(wallAlbedo, glassAlbedo, glassMask);
            emissive += (dayGlassSky * 0.16 * (1.0 - uNight) + nightGlassSky * 0.12 * uNight) * gFres * glassMask
                + env.sunColorAndDusk.rgb * sunSpec * 0.85 * glassMask;
            specBoost = wetness * 0.25 * (1.0 - glassMask);
        } else {
            albedo = wallAlbedo;
            specBoost = wetness * 0.25;
        }
        if (uNight > 0.01 && litMask > 0.001) {
            albedo = mix(albedo, float3(0.0), litMask * uNight);
            emissive += litWinSrgb * baseAO * litMask * uNight;
        }
    } else {
        if (hiSeed < -1.5) {
            return float4(0.22, 0.24, 0.28, 1.0);
        }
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
