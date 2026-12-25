// Copyright (c) 2025-2026 Endure.
// SPDX-License-Identifier: MIT

import CoreGraphics
import Foundation
import simd

// MARK: - Environment Settings

/// High-level lighting, atmosphere, snow/wetness, water, and FX state for the
/// Endure 3D World Subsystems. Synchronizes both Metal `EndureEnvironmentUniforms`
/// and the engine's `ImmersiveMapSettings.SceneSettings` (sun, fog/haze, sky/horizon, stars).
public struct EndureEnvironmentSettings: Equatable, Sendable {
    /// Sun direction in Endure local space (+X east, +Y up, +Z north).
    public var sunDirection: SIMD3<Float>
    /// Night factor in `[0, 1]` (0 = day, 1 = night).
    public var nightFactor: Float
    /// Sun key light color (RGB).
    public var sunColor: SIMD3<Float>
    /// Dusk/dawn sunset warmth factor in `[0, 1]`.
    public var duskFactor: Float
    /// Ambient fill color (RGB).
    public var ambientColor: SIMD3<Float>
    /// Local solar hour in `[0, 24]` (drives late-night window thinning 22:00–02:00).
    public var localHour: Float
    /// Distance fog / horizon haze color (RGB).
    public var fogColor: SIMD3<Float>
    /// Fog start distance in metres.
    public var fogNearMeters: Float
    /// Fog full distance in metres.
    public var fogFarMeters: Float
    /// Ground & roof snow accumulation in metres.
    public var snowDepthMeters: Float
    /// Surface wetness in `[0, 1]`.
    public var wetness: Float
    /// Simulation clock in seconds (optional override; if nil, engine frame clock is used).
    public var timeSeconds: Float?
    /// Night emissive bloom strength (`0` disables).
    public var bloomStrength: Float
    /// Depth-based Vogel-disk SSAO strength (`0` disables).
    public var ssaoStrength: Float
    /// Instantaneous lightning flash intensity in `[0, 1]`.
    public var lightningFlash: Float
    /// Highlighted procedural building seed (`< 0` disables highlight).
    public var highlightSeed: Float
    /// Screen-space avatar cutout center in drawable pixels.
    public var avatarCutoutScreenPx: SIMD2<Float>
    /// Normalized clip depth of avatar back plane `[0, 1]`.
    public var avatarCutoutDepth: Float
    /// Cutout circle radius in pixels (`<= 0` disables cutout).
    public var avatarCutoutRadiusPx: Float
    /// Lake/pond ice fraction `[0, 1]`.
    public var iceCover: Float
    /// River ice fraction `[0, 1]`.
    public var riverIce: Float
    /// Sea/ocean ice fraction `[0, 1]`.
    public var seaIce: Float
    /// Ice thickness in centimetres.
    public var iceThicknessCm: Float
    /// Wind speed in m/s.
    public var windSpeedMps: Float
    /// Ocean swell height in metres.
    public var swellHeightMeters: Float
    /// Rain intensity in `[0, 1]`.
    public var rainIntensity: Float
    /// Cloud cover fraction in `[0, 1]`.
    public var cloudCover: Float
    /// Horizontal wind direction vector `(east, north)`.
    public var windVector: SIMD2<Float>
    /// Pool/shallow-water caustic intensity scale.
    public var causticScale: Float
    /// When true, `setEnvironment` also updates the map's `SceneSettings`
    /// (sun direction, fog/haze, sky/horizon, stars) to stay visually unified.
    public var synchronizeSceneSettings: Bool

    public init(sunDirection: SIMD3<Float> = SIMD3<Float>(0.45, 0.78, 0.43),
                nightFactor: Float = 0,
                sunColor: SIMD3<Float> = SIMD3<Float>(1.0, 0.96, 0.88),
                duskFactor: Float = 0,
                ambientColor: SIMD3<Float> = SIMD3<Float>(0.42, 0.48, 0.56),
                localHour: Float = 13.0,
                fogColor: SIMD3<Float> = SIMD3<Float>(0.76, 0.85, 0.94),
                fogNearMeters: Float = 450,
                fogFarMeters: Float = 2400,
                snowDepthMeters: Float = 0,
                wetness: Float = 0,
                timeSeconds: Float? = nil,
                bloomStrength: Float = 0.48,
                ssaoStrength: Float = 0.35,
                lightningFlash: Float = 0,
                highlightSeed: Float = -1,
                avatarCutoutScreenPx: SIMD2<Float> = .zero,
                avatarCutoutDepth: Float = 1,
                avatarCutoutRadiusPx: Float = 0,
                iceCover: Float = 0,
                riverIce: Float = 0,
                seaIce: Float = 0,
                iceThicknessCm: Float = 0,
                windSpeedMps: Float = 3,
                swellHeightMeters: Float = 0.4,
                rainIntensity: Float = 0,
                cloudCover: Float = 0,
                windVector: SIMD2<Float> = SIMD2<Float>(0.7071, -0.7071),
                causticScale: Float = 1.0,
                synchronizeSceneSettings: Bool = true) {
        self.sunDirection = sunDirection
        self.nightFactor = nightFactor
        self.sunColor = sunColor
        self.duskFactor = duskFactor
        self.ambientColor = ambientColor
        self.localHour = localHour
        self.fogColor = fogColor
        self.fogNearMeters = fogNearMeters
        self.fogFarMeters = fogFarMeters
        self.snowDepthMeters = snowDepthMeters
        self.wetness = wetness
        self.timeSeconds = timeSeconds
        self.bloomStrength = bloomStrength
        self.ssaoStrength = ssaoStrength
        self.lightningFlash = lightningFlash
        self.highlightSeed = highlightSeed
        self.avatarCutoutScreenPx = avatarCutoutScreenPx
        self.avatarCutoutDepth = avatarCutoutDepth
        self.avatarCutoutRadiusPx = avatarCutoutRadiusPx
        self.iceCover = iceCover
        self.riverIce = riverIce
        self.seaIce = seaIce
        self.iceThicknessCm = iceThicknessCm
        self.windSpeedMps = windSpeedMps
        self.swellHeightMeters = swellHeightMeters
        self.rainIntensity = rainIntensity
        self.cloudCover = cloudCover
        self.windVector = windVector
        self.causticScale = causticScale
        self.synchronizeSceneSettings = synchronizeSceneSettings
    }

    public static let `default` = EndureEnvironmentSettings()

    /// Converts high-level settings into the 160-byte GPU uniform struct
    /// matching Core WGSL `EndureEnvironmentUniform` (Z-up sun, ice thickness in metres,
    /// wind vector in m/s, `windVecAndPad.z = metersPerWorldUnit`).
    public func makeUniforms(frameTimeSeconds: Float,
                             highlightSeedOverride: Float? = nil,
                             weatherOverride: EndureWeatherSettings? = nil,
                             metersPerWorldUnit: Float = 1.0) -> EndureEnvironmentUniforms {
        let len = simd_length(sunDirection)
        let sDir = len > 1e-5 ? sunDirection / len : SIMD3<Float>(0.45, 0.78, 0.43)
        // Swizzle Swift Y-up (+X east, +Y up, +Z north) -> Core WGSL Z-up (+X east, +Y north, +Z up).
        let sDirZUp = SIMD3<Float>(sDir.x, sDir.z, sDir.y)
        let effectiveTime = timeSeconds ?? frameTimeSeconds
        let effectiveHighlight = highlightSeedOverride ?? highlightSeed
        let effectiveRain = weatherOverride.map { w in
            w.precipMode == .rain || w.precipMode == .sleet ? max(rainIntensity, w.precipIntensity) : rainIntensity
        } ?? rainIntensity
        let effectiveClouds = weatherOverride.map { max(cloudCover, $0.cloudCover) } ?? cloudCover
        let effectiveFlash = weatherOverride.map { max(lightningFlash, $0.lightningFlash) } ?? lightningFlash
        let effectiveWindSpeed = weatherOverride.map { max(windSpeedMps, $0.windSpeedMps) } ?? windSpeedMps
        let effectiveWindVec: SIMD2<Float>
        if let weatherOverride, weatherOverride.windSpeedMps > 0.01 {
            effectiveWindVec = SIMD2<Float>(sin(weatherOverride.windDirectionRadians),
                                            cos(weatherOverride.windDirectionRadians))
        } else {
            effectiveWindVec = windVector
        }
        let windVelocityMps = effectiveWindVec * effectiveWindSpeed

        return EndureEnvironmentUniforms(
            sunDirAndNight: SIMD4<Float>(sDirZUp.x, sDirZUp.y, sDirZUp.z, nightFactor),
            sunColorAndDusk: SIMD4<Float>(sunColor.x, sunColor.y, sunColor.z, duskFactor),
            ambientColorAndHour: SIMD4<Float>(ambientColor.x, ambientColor.y, ambientColor.z, localHour),
            fogColorAndNear: SIMD4<Float>(fogColor.x, fogColor.y, fogColor.z, fogNearMeters),
            fogParams: SIMD4<Float>(fogFarMeters, snowDepthMeters, wetness, effectiveTime),
            fxParams: SIMD4<Float>(bloomStrength, ssaoStrength, effectiveFlash, effectiveHighlight),
            avatarCutout: SIMD4<Float>(avatarCutoutScreenPx.x, avatarCutoutScreenPx.y, avatarCutoutDepth, avatarCutoutRadiusPx),
            waterParams0: SIMD4<Float>(iceCover, riverIce, seaIce, iceThicknessCm * 0.01),
            waterParams1: SIMD4<Float>(effectiveWindSpeed, swellHeightMeters, effectiveRain, effectiveClouds),
            windVecAndPad: SIMD4<Float>(windVelocityMps.x, windVelocityMps.y, metersPerWorldUnit, 0)
        )
    }

    /// Synchronizes ImmersiveMap's native `SceneSettings` (sun light direction,
    /// fog/haze colors, atmosphere/horizon, and starfield brightness) with this
    /// environment state.
    public func applying(to settings: ImmersiveMapSettings) -> ImmersiveMapSettings {
        guard synchronizeSceneSettings else { return settings }
        var updated = settings

        // Convert Endure (+X east, +Y up, +Z north) sun direction into ImmersiveMap
        // flat basis (+X east, +Y north, +Z up) with a safe minimum elevation so
        // shadow cascades stay well-conditioned.
        let sLen = simd_length(sunDirection)
        let s = sLen > 1e-5 ? sunDirection / sLen : SIMD3<Float>(0.45, 0.78, 0.43)
        let flatSun = simd_normalize(SIMD3<Float>(s.x, s.z, max(s.y, 0.22)))
        updated.scene.light.direction = flatSun

        let night = min(max(nightFactor, 0), 1)
        let dusk = min(max(duskFactor, 0), 1)

        // Sky & horizon haze colors.
        let daySky = SIMD3<Float>(0.42, 0.66, 0.94)
        let duskSky = SIMD3<Float>(0.36, 0.34, 0.56)
        let nightSky = SIMD3<Float>(0.03, 0.05, 0.11)
        let blendedDaySky = simd_mix(daySky, duskSky, SIMD3<Float>(repeating: dusk))
        let skyColor = simd_mix(blendedDaySky, nightSky, SIMD3<Float>(repeating: night))

        updated.scene.fog.horizonColor = ImmersiveMapRGBCurve(fogColor)
        updated.scene.fog.skyColor = ImmersiveMapRGBCurve(skyColor)
        updated.scene.groundFog.color = ImmersiveMapRGBCurve(fogColor)
        updated.scene.atmosphere.color = ImmersiveMapRGBCurve(skyColor)

        // Attenuate CSM shadow strength by (1 - night) so nocturnal scenes drop daytime sun shadows (D-14).
        let dayStrengthScale = 1.0 - night
        updated.scene.shadows.strength = settings.scene.shadows.strength.map { $0 * dayStrengthScale }

        // Starfield brightens smoothly at night and dims during daytime.
        let starScale = max(0.15, night)
        updated.scene.starfield.brightnessMin = 0.2 * starScale
        updated.scene.starfield.brightnessMax = 0.95 * starScale

        return updated
    }
}

// MARK: - Procedural Building Pick Spans

/// Per-building bounding volume and index range inside a procedural building tile
/// for ray-picking and highlight resolution.
public struct EndureBuildingPickSpan: Equatable, Sendable {
    public var osmId: UInt64
    public var seed: Float
    /// Tile-local AABB min in metres (+X east, +Y up, +Z north).
    public var minMeters: SIMD3<Float>
    /// Tile-local AABB max in metres (+X east, +Y up, +Z north).
    public var maxMeters: SIMD3<Float>
    /// Centroid offset from tile SW corner in metres `(east, north)`.
    public var centroidMeters: SIMD2<Float>

    public init(osmId: UInt64,
                seed: Float,
                minMeters: SIMD3<Float>,
                maxMeters: SIMD3<Float>,
                centroidMeters: SIMD2<Float>? = nil) {
        self.osmId = osmId
        self.seed = seed
        self.minMeters = minMeters
        self.maxMeters = maxMeters
        self.centroidMeters = centroidMeters ?? SIMD2<Float>(
            (minMeters.x + maxMeters.x) * 0.5,
            (minMeters.z + maxMeters.z) * 0.5
        )
    }
}

// MARK: - Instanced Props / Kits / Landmarks Input

/// Placement record for a single instanced mesh (T1 kit module, T3 Köppen tree/scatter,
/// or 3D landmark). The engine computes the camera-relative float64->float32 world
/// matrix per frame and applies distance culling.
public struct EndureInstanceInput: Equatable, Sendable {
    public var id: String
    public var latitude: Double
    public var longitude: Double
    public var elevationMeters: Double
    public var yawRadians: Float
    public var pitchRadians: Float
    public var rollRadians: Float
    public var scale: SIMD3<Float>
    /// Optional local 4x4 transform applied before geo placement (supports mirrored kit modules with det < 0).
    public var localMatrix: simd_float4x4?
    public var tint: SIMD3<Float>
    public var isNightLit: Bool
    public var isLandmark: Bool
    public var isHighlighted: Bool
    public var hasWindFlex: Bool
    /// Maximum render distance from camera in metres (450m trees/scatter, 600m kits, 4500m landmarks).
    public var maxDistanceMeters: Float
    /// Bounding sphere radius in metres for frustum culling and ray picking.
    public var boundingRadiusMeters: Float
    /// When true, `elevationMeters` is treated as altitude above the frame's
    /// active displacement terrain surface rather than absolute elevation.
    public var relativeToGround: Bool
    /// When true alongside `relativeToGround`, clamps sampled terrain elevation
    /// to `>= 0` m (sea level).
    public var clampSeaLevel: Bool

    public init(id: String = "",
                latitude: Double,
                longitude: Double,
                elevationMeters: Double = 0,
                yawRadians: Float = 0,
                pitchRadians: Float = 0,
                rollRadians: Float = 0,
                scale: SIMD3<Float> = SIMD3<Float>(1, 1, 1),
                localMatrix: simd_float4x4? = nil,
                tint: SIMD3<Float> = SIMD3<Float>(1, 1, 1),
                isNightLit: Bool = false,
                isLandmark: Bool = false,
                isHighlighted: Bool = false,
                hasWindFlex: Bool = false,
                maxDistanceMeters: Float = 600,
                boundingRadiusMeters: Float = 8,
                relativeToGround: Bool = false,
                clampSeaLevel: Bool = false) {
        self.id = id
        self.latitude = latitude
        self.longitude = longitude
        self.elevationMeters = elevationMeters
        self.yawRadians = yawRadians
        self.pitchRadians = pitchRadians
        self.rollRadians = rollRadians
        self.scale = scale
        self.localMatrix = localMatrix
        self.tint = tint
        self.isNightLit = isNightLit
        self.isLandmark = isLandmark
        self.isHighlighted = isHighlighted
        self.hasWindFlex = hasWindFlex
        self.maxDistanceMeters = maxDistanceMeters
        self.boundingRadiusMeters = boundingRadiusMeters
        self.relativeToGround = relativeToGround
        self.clampSeaLevel = clampSeaLevel
    }
}

// MARK: - Weather Settings

public enum EndurePrecipMode: UInt32, Equatable, Sendable {
    case none  = 0
    case rain  = 1
    case snow  = 2
    case sleet = 3
    case hail  = 4
    case dust  = 5
    case smoke = 6
}

public struct EndureLightningSegment: Equatable, Sendable {
    public var startMeters: SIMD3<Float>
    public var endMeters: SIMD3<Float>
    public var intensity: Float

    public init(startMeters: SIMD3<Float>, endMeters: SIMD3<Float>, intensity: Float = 1.0) {
        self.startMeters = startMeters
        self.endMeters = endMeters
        self.intensity = intensity
    }
}

public struct EndureWeatherSettings: Equatable, Sendable {
    public var precipMode: EndurePrecipMode
    public var precipIntensity: Float
    public var cloudCover: Float
    public var cloudAltitudeMeters: Float
    public var lightningFlash: Float
    public var lightningSegments: [EndureLightningSegment]
    public var windSpeedMps: Float
    public var windDirectionRadians: Float

    public init(precipMode: EndurePrecipMode = .none,
                precipIntensity: Float = 0,
                cloudCover: Float = 0,
                cloudAltitudeMeters: Float = 1200,
                lightningFlash: Float = 0,
                lightningSegments: [EndureLightningSegment] = [],
                windSpeedMps: Float = 3,
                windDirectionRadians: Float = 0) {
        self.precipMode = precipMode
        self.precipIntensity = precipIntensity
        self.cloudCover = cloudCover
        self.cloudAltitudeMeters = cloudAltitudeMeters
        self.lightningFlash = lightningFlash
        self.lightningSegments = lightningSegments
        self.windSpeedMps = windSpeedMps
        self.windDirectionRadians = windDirectionRadians
    }

    public static let clear = EndureWeatherSettings()

    /// True when any animated weather effect requires ambient frame updates;
    /// drops to false (0 FPS idle) when clear.
    public var needsContinuousRendering: Bool {
        (precipMode != .none && precipIntensity > 0.01)
            || cloudCover > 0.01
            || lightningFlash > 0.01
            || lightningSegments.isEmpty == false
    }
}

// MARK: - Draped 3D Routes

public struct EndureDrapedRoutePoint: Equatable, Sendable {
    public var latitude: Double
    public var longitude: Double
    public var elevationOffsetMeters: Double
    public var color: SIMD4<Float>

    public init(latitude: Double,
                longitude: Double,
                elevationOffsetMeters: Double = 0.45,
                color: SIMD4<Float> = SIMD4<Float>(1, 1, 1, 1)) {
        self.latitude = latitude
        self.longitude = longitude
        self.elevationOffsetMeters = elevationOffsetMeters
        self.color = color
    }
}

public struct EndureDrapedRoute: Equatable, Sendable {
    public var id: String
    public var points: [EndureDrapedRoutePoint]
    public var widthMeters: Float
    public var glowWidthFraction: Float
    public var progress: Float
    public var activeColor: SIMD4<Float>
    public var remainingColor: SIMD4<Float>

    public init(id: String,
                points: [EndureDrapedRoutePoint],
                widthMeters: Float = 8.0,
                glowWidthFraction: Float = 0.35,
                progress: Float = 1.0,
                activeColor: SIMD4<Float> = SIMD4<Float>(0.16, 0.62, 1.0, 0.95),
                remainingColor: SIMD4<Float> = SIMD4<Float>(0.55, 0.65, 0.78, 0.72)) {
        self.id = id
        self.points = points
        self.widthMeters = widthMeters
        self.glowWidthFraction = glowWidthFraction
        self.progress = progress
        self.activeColor = activeColor
        self.remainingColor = remainingColor
    }
}

// MARK: - 3D Overlay Volumes (Wildfire / AQI / Smoke Plumes)

public enum EndureOverlayVolumeKind: Equatable, Sendable {
    /// Wildfire hotspot vertical column whose height scales as `max(20, frp * 50)` metres.
    case wildfireHotspot(frp: Float, radiusMeters: Float = 28)
    /// 200m-radius (configurable) fire perimeter glowing ring wall.
    case firePerimeter(radiusMeters: Float = 200, wallHeightMeters: Float = 36)
    /// 3D AQI vertical column.
    case aqiColumn(aqi: Float, heightMeters: Float, radiusMeters: Float = 45)
    /// Rising/drifting smoke plume cone.
    case smokePlume(heightMeters: Float, radiusMeters: Float, driftMeters: SIMD2<Float> = .zero)
}

public struct EndureOverlayVolume: Equatable, Sendable {
    public var id: String
    public var latitude: Double
    public var longitude: Double
    public var baseElevationMeters: Double?
    public var kind: EndureOverlayVolumeKind
    public var color: SIMD4<Float>

    public init(id: String,
                latitude: Double,
                longitude: Double,
                baseElevationMeters: Double? = nil,
                kind: EndureOverlayVolumeKind,
                color: SIMD4<Float>) {
        self.id = id
        self.latitude = latitude
        self.longitude = longitude
        self.baseElevationMeters = baseElevationMeters
        self.kind = kind
        self.color = color
    }
}

// MARK: - Unified Ray-Picking Result

public enum EndurePickResult: Equatable, Sendable {
    case prop(batchKey: String,
              assetId: String,
              instanceId: String,
              latitude: Double,
              longitude: Double,
              distanceMeters: Float)
    case proceduralBuilding(tileKey: String,
                            osmId: UInt64,
                            seed: Float,
                            latitude: Double,
                            longitude: Double,
                            distanceMeters: Float,
                            modelId: String? = nil,
                            landmarkSlug: String? = nil)
    case water(tileKey: String,
               bodyTypes: [String],
               latitude: Double,
               longitude: Double,
               distanceMeters: Float)
    case sceneModel(id: UInt64,
                    latitude: Double,
                    longitude: Double)
    case ground(latitude: Double,
                longitude: Double,
                elevationMeters: Double)
}

// MARK: - Separate GPU Budget Telemetry

/// Separate GPU memory breakdown across procedural buildings/water/props vs
/// tree-pattern pack-building kits (shared palettes, single-buffer modules, and
/// per-tile immutable instance buffers).
public struct EndureGpuStats: Equatable, Sendable {
    public var buildingAndWaterGpuBytes: Int
    public var propsAndOverlaysGpuBytes: Int
    public var kitPaletteCount: Int
    public var kitPaletteBytes: Int
    public var kitModuleCount: Int
    public var kitModuleBytes: Int
    public var kitTileCount: Int
    public var kitInstanceCount: Int
    /// Pack-building kit instances actually scheduled to draw in the last frame
    /// (after zoom thinning and 600 m tile AABB distance culling).
    public var kitDrawnInstancesLastFrame: Int
    public var kitTileInstanceBytes: Int
    /// Monotonic count of GPU kit module buffers evicted by the refcounted LRU budget.
    public var kitModuleEvictionsTotal: UInt64
    /// CPU memory (bytes) currently retained by full `.immkit` pack binaries or pending
    /// kit chunk staging buffers (`0` under IMKT v2 zero-retained-CPU chunk streaming).
    public var kitCpuPackBytes: UInt64
    /// Live Metal buffer count across buildings, relief lifts, water, props, kits, routes, and volumes.
    public var bufferCount: Int
    /// Total bytes across live Metal buffers.
    public var bufferBytes: Int
    /// Live Metal texture count across palettes, facade atlases, prop textures, and kit palettes.
    public var textureCount: Int
    /// Total bytes across live Metal textures.
    public var textureBytes: Int
    /// Live Endure tile count (procedural building tiles + water tiles + kit tiles).
    public var tileCount: Int
    public var totalGpuBytes: Int

    public init(buildingAndWaterGpuBytes: Int = 0,
                propsAndOverlaysGpuBytes: Int = 0,
                kitPaletteCount: Int = 0,
                kitPaletteBytes: Int = 0,
                kitModuleCount: Int = 0,
                kitModuleBytes: Int = 0,
                kitTileCount: Int = 0,
                kitInstanceCount: Int = 0,
                kitDrawnInstancesLastFrame: Int = 0,
                kitTileInstanceBytes: Int = 0,
                kitModuleEvictionsTotal: UInt64 = 0,
                kitCpuPackBytes: UInt64 = 0,
                bufferCount: Int = 0,
                bufferBytes: Int = 0,
                textureCount: Int = 0,
                textureBytes: Int = 0,
                tileCount: Int = 0) {
        self.buildingAndWaterGpuBytes = buildingAndWaterGpuBytes
        self.propsAndOverlaysGpuBytes = propsAndOverlaysGpuBytes
        self.kitPaletteCount = kitPaletteCount
        self.kitPaletteBytes = kitPaletteBytes
        self.kitModuleCount = kitModuleCount
        self.kitModuleBytes = kitModuleBytes
        self.kitTileCount = kitTileCount
        self.kitInstanceCount = kitInstanceCount
        self.kitDrawnInstancesLastFrame = kitDrawnInstancesLastFrame
        self.kitTileInstanceBytes = kitTileInstanceBytes
        self.kitModuleEvictionsTotal = kitModuleEvictionsTotal
        self.kitCpuPackBytes = kitCpuPackBytes
        self.bufferCount = bufferCount
        self.bufferBytes = bufferBytes
        self.textureCount = textureCount
        self.textureBytes = textureBytes
        self.tileCount = tileCount
        self.totalGpuBytes = buildingAndWaterGpuBytes + propsAndOverlaysGpuBytes + kitPaletteBytes + kitModuleBytes + kitTileInstanceBytes
    }

    public static let zero = EndureGpuStats()
}
